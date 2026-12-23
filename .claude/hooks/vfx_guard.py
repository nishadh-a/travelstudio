#!/usr/bin/env python3
# .claude/hooks/vfx_guard.py
"""PreToolUse guard: deny writes into protected paths (vfx_root()/protected.json), ask before paid review.

Standalone on purpose: stdlib only, never imports travelstudio (it runs under whatever `python3` Claude Code finds).
Fails OPEN on internal errors (never blocks unrelated work) but logs the error to stderr.

What protects what (honestly):
- frozen_final packages and promoted approved/<n> dirs: chmod a-w + SHA256SUMS. That is the PRIMARY layer and the
  only one that holds against every process (scripts, apps, anything this hook cannot see). approved_dependency /
  approved entries are chmod-ed only if the owner runs `registry_seed.readonly_dependencies(dry_run=False)`.
- originals (the raw footage folder) are NEVER chmod-ed (owner's folder): for them this hook and the adapters'
  refusals are the only protection, and this hook is best-effort.
- This hook is a static, best-effort reading of the command text. It cannot see inside script files, compiled
  programs, aliases/functions, or paths built at run time. When it cannot be sure it ASKS instead of allowing:
  unresolvable `$VAR`/backticks/`$(...)` in a write or removal position, a relative write path after a `cd` it
  cannot resolve, interpreter code (-c/-e or stdin) that mentions a protected path or an ancestor of one, xargs
  feeding a write command near protected paths, and git work-tree commands (clean/checkout/restore/...) inside or
  above a protected dir.

Paths are compared on a normalised key `NFD(path).casefold()` (macOS volumes are case-insensitive and may store
either Unicode normal form); this over-blocks on case-sensitive volumes, which is acceptable.

Bash analysis (shlex with punctuation splitting):
- segments are split at ; & && | || ( ) and newlines, so `$(...)`, chains and multi-line scripts are each checked;
- `$VAR`/`${VAR}` are expanded from the hook's environment (HOME, ...) overlaid with assignments seen earlier in the
  command (loop/read variables are unknown); `~` uses HOME;
- `cd`/`pushd` are tracked as a SET of possible cwds (a subshell cd never hides the original cwd);
- wrappers (sudo -u U, env -i/-u/-C, nice -n N, timeout [-s S] N, nohup, xargs ..., VAR=value) are skipped with their
  option values; `sh -c` / `bash -c` / `eval` / `env -S` are recursed;
- output redirections (>, >>, 2>, &>, >|, glued `x>f`) into a protected path are denied;
- removal-type commands (rm, mv, rmdir, unlink, shred, find -delete/-exec, chmod -R, rsync --delete, tar
  --remove-files) are also denied when they target an ANCESTOR of a protected path or a glob that matches one;
- copy-type commands (cp, rsync, ditto, install, ln, scp) only check their destination (copying OUT is a read);
- extraction targets (tar -x [-C D], unzip [-d D], 7z -oD), tar -c -f outputs, in-place editors (sed -i, perl -pi),
  dd of=, -o/--output values and ffmpeg outputs (anything not after -i).
"""
import fnmatch
import json
import os
import re
import shlex
import sys
import unicodedata
from pathlib import Path

ALL_ARGS = {"rm", "unlink", "rmdir", "mv", "chmod", "chown", "chgrp", "chflags", "touch", "truncate", "tee", "shred",
            "xattr", "setfacl", "mkdir"}
REMOVAL = {"rm", "unlink", "rmdir", "mv", "shred"}
RECURSIVE_MODE = {"chmod", "chown", "chgrp", "chflags"}          # ancestor-sensitive only with -R
DEST_ONLY = {"cp", "rsync", "ditto", "install", "ln", "scp", "gcp"}
INPLACE = {"sed", "gsed", "perl", "ruby"}
WRITERS = ALL_ARGS | DEST_ONLY | INPLACE | {"dd", "tar", "gtar", "bsdtar", "unzip", "7z", "7za", "7zz", "find"}
KEYWORDS = {"then", "do", "else", "elif", "if", "while", "until", "!", "{", "}", "time", "done", "fi"}
# wrapper -> options that take a value (the value is NOT the program); POSITIONAL = leading non-option args
WRAPPERS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-r", "-t", "-U", "-T", "-R", "--user", "--group", "--host",
             "--prompt", "--chdir", "--chroot", "--role", "--type", "--other-user", "--close-from",
             "--command-timeout"},
    "doas": {"-u", "-C"},
    "env": {"-u", "-C", "-S", "-P", "--unset", "--chdir", "--split-string"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "gtimeout": {"-s", "-k", "--signal", "--kill-after"},
    "nohup": set(), "command": set(), "builtin": set(), "exec": {"-a"}, "noglob": set(), "unbuffer": set(),
    "caffeinate": {"-t", "-w"},
    "xargs": {"-I", "-J", "-L", "-n", "-P", "-R", "-S", "-s", "-d", "-E", "-a", "--arg-file", "--delimiter",
              "--max-args", "--max-procs", "--replace", "--max-lines", "--eof"},
    "stdbuf": {"-i", "-o", "-e"},
    "ionice": {"-c", "-n", "-p"},
    "taskpolicy": {"-c", "-t", "-l", "-p"},
    "arch": set(),
}
POSITIONAL = {"timeout": 1, "gtimeout": 1}
CHDIR_OPTS = {("env", "-C"), ("env", "--chdir"), ("sudo", "-D"), ("sudo", "--chdir"), ("doas", "-C")}
SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish"}
INTERP = re.compile(r"^(python[0-9.]*|pypy[0-9.]*|perl[0-9.]*|ruby[0-9.]*|node|nodejs|deno|bun|osascript|php|lua|"
                    r"Rscript|swift|tclsh|wish|jxa)$")
CODE_OPTS = {"-c", "-e", "-E", "-p", "-r", "--eval", "--print", "--command"}
GIT_WORKTREE = {"clean", "checkout", "restore", "reset", "stash", "switch", "rm", "mv", "apply", "am", "merge",
                "pull", "rebase", "cherry-pick", "revert"}
OUTPUT_OPTS = {"-o", "--output", "--out", "--output-dir", "--outdir", "-t", "--target-directory"}
PUNCT = set("();<>|&")
GLOB = re.compile(r"[*?\[]")
VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
# `travelstudio vfx review spent` (the local ledger read) is free; every other review call / compare --review asks
PAID = re.compile(r"\bvfx\s+review\b(?!\s+spent\b(?:[ \t]+-[^\s;&|()]*)*[ \t]*(?:$|[;&|()]))"
                  r"|\bvfx\s+compare\b[^\n;&|]*--review\b"
                  r"|\btravelstudio\.vfx\.review\b|\bfrom\s+travelstudio\.vfx\s+import\b[^\n;]*\breview\b"
                  r"|\btravelstudio\.vfx\.blind_review\b|\bfrom\s+travelstudio\.vfx\s+import\b[^\n;]*\bblind_review\b", re.M)
PATHLIKE = re.compile(r"""['"]([~/$][^'"\n]*)['"]|(?<![\w.])((?:~|\$\{?HOME\}?)?/[^\s'"(),;`|&<>]+)""")


def _k(p) -> str:
    """Comparison key: NFD + casefold (case-insensitive APFS; either Unicode form on disk)."""
    return unicodedata.normalize("NFD", str(p)).casefold()


def _under(p: str, b: str) -> bool:
    """Key `p` equals or lies inside key `b`."""
    return p == b or p.startswith(b if b.endswith("/") else b + "/")


class _Ctx:
    def __init__(self, reg: dict, cwd, env=None, text: str = ""):
        raw = [e["path"] for e in reg.get("paths", [])]
        self.raw = raw
        keys = []
        for p in raw:
            for form in (os.path.abspath(os.path.expanduser(p)), os.path.realpath(os.path.expanduser(p))):
                if _k(form) not in keys:
                    keys.append(_k(form))
        self.bases = keys
        self.env = dict(os.environ if env is None else env)
        self.vars: dict = {}                     # assignments seen in the command; None = unknown value
        self.cwds = {os.path.realpath(cwd) if cwd else None}
        self.text = text
        self.asks: list = []

    def ask(self, why: str):
        self.asks.append(why)

    def lookup(self, name: str):
        if name in self.vars:
            return self.vars[name]
        if name == "PWD":
            known = [c for c in self.cwds if c is not None]
            return known[0] if len(self.cwds) == 1 and known else None
        if name == "OLDPWD":
            return None
        return self.env.get(name)


def _registry() -> dict:
    root = Path(os.environ.get("TS_VFX_ROOT") or Path.home() / "TravelStudio" / "vfx")
    p = root / "protected.json"
    return json.loads(p.read_text()) if p.exists() else {"paths": []}


def _out(decision: str, reason: str):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision,
                                             "permissionDecisionReason": f"vfx_guard: {reason}"}}))
    sys.exit(0)


def _expand(tok: str, ctx: _Ctx) -> str:
    def rep(m):
        v = ctx.lookup(m.group(1) or m.group(2))
        return m.group(0) if v is None else v
    t = VAR.sub(rep, tok)
    home = ctx.lookup("HOME")
    if home and (t == "~" or t.startswith("~/")):
        t = home + t[1:]
    elif t.startswith("~") and not t.startswith("~/"):
        t = os.path.expanduser(t)               # ~user
    return t


def _unresolved(t: str) -> bool:
    return "$" in t or "`" in t or t.startswith("~")


def _realprefix(t: str) -> str:
    parts = Path(t).parts
    gi = next((i for i, c in enumerate(parts) if GLOB.search(c)), len(parts))
    head = os.path.realpath(os.path.join(*parts[:gi])) if gi else os.path.realpath(t)
    return str(Path(head, *parts[gi:]))         # realpath the literal prefix, keep glob components literal


def _hit_abs(path: str, ctx: _Ctx, removal: bool) -> bool:
    p = _realprefix(path)
    parts = [_k(c) for c in Path(p).parts]
    gi = next((i for i, c in enumerate(parts) if GLOB.search(c)), None)
    kp = _k(p)
    for b in ctx.bases:
        if gi is None:
            if _under(kp, b) or (removal and _under(b, kp)):   # removal of an ancestor removes b too
                return True
            continue
        if _under(_k(str(Path(*Path(p).parts[:gi]))), b):     # F/*.mov: literal prefix already inside
            return True
        bp = list(Path(b).parts)
        for cand in ([bp[:i] for i in range(len(bp), 0, -1)] if removal else [bp]):
            if len(cand) == len(parts) and all(fnmatch.fnmatchcase(c, q) for c, q in zip(cand, parts)):
                return True
    return False


def _hits(tok: str, ctx: _Ctx, removal: bool = False, cwds=None, literal: bool = False) -> bool:
    """True if writing (or, with removal=True, deleting/moving) `tok` would affect a protected path. Records an ASK
    (and returns False) when the target cannot be resolved: an unexpanded variable/backtick, or a relative path with
    an unknown cwd."""
    if not tok or tok.startswith("-") or not ctx.bases:
        return False
    t = os.path.expanduser(tok) if literal else _expand(tok, ctx)
    if not literal and _unresolved(t):
        ctx.ask(f"cannot resolve the target {tok!r}")
        return False
    if os.path.isabs(t):
        return _hit_abs(t, ctx, removal)
    cwds = ctx.cwds if cwds is None else cwds
    if any(_hit_abs(os.path.join(c, t), ctx, removal) for c in cwds if c is not None):
        return True
    if None in cwds:
        ctx.ask(f"relative target {tok!r} after a cd that cannot be resolved")
    return False


def _resolve_dirs(tok: str, ctx: _Ctx, cwds=None) -> set:
    """The set of directories `tok` may name (None = unknown)."""
    cwds = ctx.cwds if cwds is None else cwds
    t = _expand(tok, ctx)
    if _unresolved(t) or GLOB.search(t) or t == "-":
        return {None}
    if os.path.isabs(t):
        return {os.path.realpath(t)}
    return {os.path.realpath(os.path.join(c, t)) if c is not None else None for c in cwds}


def _related(d, ctx: _Ctx) -> bool:
    """`d` (a dir) is inside a protected path or an ancestor of one."""
    if d is None:
        return True
    k = _k(d)
    return any(_under(k, b) or _under(b, k) for b in ctx.bases)


def _risky_text(text: str, ctx: _Ctx) -> bool:
    """Code/command text that mentions a protected path, or names a path inside / an ancestor of one."""
    if not ctx.bases:
        return False
    kt = _k(text)
    home = ctx.lookup("HOME")
    for b in ctx.bases:
        forms = {b}
        if home:
            kh = _k(os.path.realpath(home)).rstrip("/")
            for hk in {kh, _k(home).rstrip("/")}:
                if _under(b, hk) and b != hk:
                    rel = b[len(hk):]
                    forms |= {"~" + rel, "$home" + rel, "${home}" + rel}
        if any(f in kt for f in forms):
            return True
    for m in PATHLIKE.finditer(text):
        cand = _expand(m.group(1) or m.group(2), ctx)
        if _unresolved(cand) or not os.path.isabs(cand) or cand.rstrip("/") == "":
            continue
        if _hit_abs(cand.rstrip("/") or "/", ctx, removal=True):
            return True
    return False


def _segments(cmd: str):
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""                   # overblock rather than skip a '#'-hidden command
    seg = []
    for t in lex:
        if t and all(c in PUNCT for c in t) and ">" not in t and "<" not in t:
            if seg:
                yield seg
            seg = []
        else:
            seg.append(t)
    if seg:
        yield seg


def _is_punct(t: str) -> bool:
    return bool(t) and all(c in PUNCT for c in t)


ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", re.S)


def _assign(word: str, ctx: _Ctx) -> None:
    m = ASSIGN.fullmatch(word)
    if m:
        v = _expand(m.group(2), ctx)
        ctx.vars[m.group(1)] = None if _unresolved(v) else v


def _check_tar(rest: list, ctx: _Ctx, cwds):
    letters, dirs, files, pos, i = set(), [], [], [], 0
    longs = {"--extract": "x", "--get": "x", "--create": "c", "--append": "r", "--update": "u", "--list": "t",
             "--diff": "d", "--compare": "d"}
    args = list(rest)
    if args and not args[0].startswith("-"):
        args[0] = "-" + args[0]                 # old-style `tar xzf a.tar`
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            name, sep, val = a.partition("=")
            if name in longs:
                letters.add(longs[name])
            elif name in ("--directory", "--file"):
                if not sep:
                    val = args[i + 1] if i + 1 < len(args) else ""
                    i += 1
                (dirs if name == "--directory" else files).append(val)
            elif name == "--remove-files":
                letters.add("REMOVE")
        elif a.startswith("-") and len(a) > 1:
            j = 1
            while j < len(a):
                c = a[j]
                letters.add(c)
                if c in "fCbTX":
                    val = a[j + 1:]
                    if not val:
                        val = args[i + 1] if i + 1 < len(args) else ""
                        i += 1
                    if c == "C":
                        dirs.append(val)
                    elif c == "f":
                        files.append(val)
                    break
                j += 1
        else:
            pos.append(a)
        i += 1
    if "x" in letters:
        for d in dirs or ["."]:
            if _hits(d, ctx, cwds=cwds):
                _out("deny", "tar extracts into a protected path")
    if letters & {"c", "r", "u"}:
        for f in files:
            if f != "-" and _hits(f, ctx, cwds=cwds):
                _out("deny", "tar writes its archive into a protected path")
    if "REMOVE" in letters and any(_hits(a, ctx, removal=True, cwds=cwds) for a in pos):
        _out("deny", "tar --remove-files deletes protected sources")


def _check_git(rest: list, ctx: _Ctx, cwds):
    dirs, i, trees = set(cwds), 0, []
    while i < len(rest) and rest[i].startswith("-"):
        a = rest[i]
        if a == "-C" and i + 1 < len(rest):
            dirs = set().union(*(_resolve_dirs(rest[i + 1], ctx, {d}) if d is not None else {None} for d in dirs))
            i += 2
        elif a in ("-c", "--git-dir", "--work-tree", "--namespace", "--exec-path") and "=" not in a:
            if a == "--work-tree" and i + 1 < len(rest):
                trees.append(rest[i + 1])
            i += 2
        else:
            if a.startswith("--work-tree="):
                trees.append(a.split("=", 1)[1])
            i += 1
    sub = rest[i] if i < len(rest) else None
    if sub not in GIT_WORKTREE:
        return
    cand = set(dirs)
    for t in trees:
        cand |= _resolve_dirs(t, ctx, dirs)
    for d in list(cand):                         # the work tree root may sit above the cwd
        q = d
        while q and q != "/":
            if os.path.exists(os.path.join(q, ".git")):
                cand.add(q)
                break
            q = os.path.dirname(q)
    if any(_related(d, ctx) for d in cand):
        ctx.ask(f"git {sub} rewrites a work tree inside or above a protected path")
    for a in rest[i + 1:]:
        if not a.startswith("-") and _hits(a, ctx, removal=True, cwds=dirs):
            ctx.ask(f"git {sub} touches a protected path")


def _check_segment(toks: list, ctx: _Ctx):
    # 1) redirections; collect the remaining words (redirect targets are not arguments)
    words, i, stdin = [], 0, False
    while i < len(toks):
        t = toks[i]
        if _is_punct(t) and ">" in t:
            if i + 1 < len(toks) and _hits(toks[i + 1], ctx):
                _out("deny", f"redirect into protected {toks[i + 1]}")
            i += 2
            continue
        if _is_punct(t) and "<" in t:
            stdin = True
            i += 2                               # input redirect / here-doc delimiter
            continue
        if words and re.fullmatch(r"\d+", t) and i + 1 < len(toks) and _is_punct(toks[i + 1]) and ">" in toks[i + 1]:
            i += 1                               # the '2' of '2>' (punctuation split it off)
            continue
        words.append(t)
        i += 1

    # 2) skip keywords, assignments and wrappers (with their option values)
    seg_cwds, via_xargs, prefixed = None, False, []
    while words:
        w = words[0].lstrip("`")
        base = os.path.basename(w)
        if ASSIGN.fullmatch(w):
            prefixed.append(w)
            words = words[1:]
        elif base in KEYWORDS:
            words = words[1:]
        elif base in WRAPPERS:
            opts, npos = WRAPPERS[base], POSITIONAL.get(base, 0)
            words = words[1:]
            while words:
                a = words[0]
                if a == "--":
                    words = words[1:]
                    break
                if base == "env" and ASSIGN.fullmatch(a):
                    prefixed.append(a)
                    words = words[1:]
                    continue
                if a.startswith("-") and len(a) > 1:
                    name = a.split("=", 1)[0]
                    if name in opts and "=" not in a:
                        val = words[1] if len(words) > 1 else None
                        words = words[2:]
                    elif not a.startswith("--") and a[:2] in opts:
                        name, val = a[:2], a[2:]
                        words = words[1:]
                    else:
                        val = a.split("=", 1)[1] if "=" in a else None
                        words = words[1:]
                    if (base, name) in CHDIR_OPTS and val is not None:
                        seg_cwds = _resolve_dirs(val, ctx, seg_cwds)
                    if base == "env" and name in ("-S", "--split-string") and val is not None:
                        _bash(" ".join([val] + [shlex.quote(x) for x in words]), ctx, top=False)
                        return
                    continue
                if npos:
                    npos -= 1
                    words = words[1:]
                    continue
                break
            via_xargs = via_xargs or base == "xargs"
        else:
            break
    for a in prefixed:
        if words:                # `V=x cmd ...`: the shell expanded cmd's words with the OLD value: unknown here
            ctx.vars[ASSIGN.fullmatch(a).group(1)] = None
        else:                    # a plain assignment statement
            _assign(a, ctx)
    if not words:
        return
    prog = os.path.basename(words[0].lstrip("`"))
    rest = words[1:]
    pos = [a for a in rest if not a.startswith("-")]
    flags = [a for a in rest if a.startswith("-")]
    cw = ctx.cwds if seg_cwds is None else seg_cwds

    def hits(tok, removal=False):
        return _hits(tok, ctx, removal=removal, cwds=cw)

    # 3) shell state: cd/pushd change the possible cwds (as a growing SET), assignments/loops change variables
    if prog in ("cd", "pushd", "chdir"):
        target = next((a for a in rest if not a.startswith("-") or a == "-"), "~")
        ctx.cwds = set(ctx.cwds) | _resolve_dirs(target, ctx, cw)
        return
    if prog == "popd":
        ctx.cwds = set(ctx.cwds) | {None}
        return
    if prog in ("export", "declare", "typeset", "local", "readonly"):
        for a in rest:
            _assign(a, ctx)
        return
    if prog in ("for", "select") and pos:
        ctx.vars[pos[0]] = None
        return
    if prog in ("read", "unset", "getopts"):
        for a in pos:
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a):
                ctx.vars[a] = None
        return

    # 4) nested shells
    if prog in SHELLS and "-c" in rest:
        j = rest.index("-c")
        if j + 1 < len(rest):
            _bash(rest[j + 1], ctx, top=False)
        return
    if prog == "eval":
        _bash(" ".join(rest), ctx, top=False)
        return

    # 5) interpreters: code we cannot parse; ask when it mentions a protected path (or runs inside one)
    if INTERP.match(prog):
        codes = []
        for j, a in enumerate(rest):
            if a in CODE_OPTS:
                if j + 1 < len(rest):
                    codes.append(rest[j + 1])
            elif not a.startswith("--") and a[:2] in CODE_OPTS and len(a) > 2:
                codes.append(a[2:])
        script_args = [a for j, a in enumerate(rest) if not a.startswith("-")
                       and not (j > 0 and rest[j - 1] in CODE_OPTS)]
        from_stdin = not codes and (stdin or not script_args or "-" in rest)
        risky = any(_risky_text(c, ctx) for c in codes) or (from_stdin and _risky_text(ctx.text, ctx))
        inside = any(c is None or any(_under(_k(c), b) for b in ctx.bases) for c in cw)
        if risky or ((codes or from_stdin) and inside and ctx.bases):
            ctx.ask(f"{prog} code mentions (or runs inside) a protected path")

    if via_xargs and prog in WRITERS and (_risky_text(ctx.text, ctx) or any(_related(c, ctx) for c in cw)):
        ctx.ask(f"xargs feeds {prog} targets from stdin near a protected path")

    # 6) output options valid for any program: -o FILE, --output=FILE, -t DIR (cp/mv/install target dir)
    for j, a in enumerate(rest):
        if a in OUTPUT_OPTS and j + 1 < len(rest) and hits(rest[j + 1]):
            _out("deny", f"{prog} {a} writes into a protected path")
        if "=" in a and a.split("=", 1)[0] in OUTPUT_OPTS and a.startswith("--") and hits(a.split("=", 1)[1]):
            _out("deny", f"{prog} {a.split('=', 1)[0]} writes into a protected path")

    if prog in ALL_ARGS:
        removal = prog in REMOVAL or (prog in RECURSIVE_MODE and any(f.startswith("-") and not f.startswith("--")
                                                                     and "R" in f for f in flags))
        if any(hits(a, removal=removal) for a in pos):
            _out("deny", f"{prog} touches a protected path")
    elif prog in DEST_ONLY:
        deleting = any(f.startswith("--delete") or f == "--remove-source-files" for f in flags)
        if pos and hits(pos[-1], removal=deleting):
            _out("deny", f"{prog} writes into a protected path")
        if "--remove-source-files" in flags and any(hits(a, removal=True) for a in pos[:-1]):
            _out("deny", f"{prog} --remove-source-files deletes protected sources")
    elif prog in INPLACE and any(f.startswith("--in-place") or re.match(r"^-[A-Za-z]*i", f) for f in flags):
        if any(hits(a) for a in pos):
            _out("deny", f"in-place edit of a protected file ({prog})")
    elif prog == "find":
        if any(f in ("-delete", "-exec", "-execdir", "-ok", "-okdir") for f in flags) and \
                any(hits(a, removal=True) for a in pos):
            _out("deny", "find -delete/-exec over a protected path")
    elif prog == "dd":
        if any(a.startswith("of=") and hits(a[3:]) for a in rest):
            _out("deny", "dd of= into a protected path")
    elif prog in ("ffmpeg", "ffmpeg8"):
        for j, a in enumerate(rest):
            if (j == 0 or rest[j - 1] != "-i") and hits(a):
                _out("deny", "ffmpeg output into a protected path")
    elif prog in ("tar", "gtar", "bsdtar"):
        _check_tar(rest, ctx, cw)
    elif prog == "unzip":
        if not any(f in ("-l", "-t", "-v", "-Z", "-p", "-z", "-c") for f in flags):
            dests = [rest[j + 1] for j, a in enumerate(rest) if a == "-d" and j + 1 < len(rest)]
            dests += [a[2:] for a in rest if a.startswith("-d") and len(a) > 2]
            if any(hits(d) for d in dests or ["."]):
                _out("deny", "unzip extracts into a protected path")
    elif prog in ("7z", "7za", "7zz"):
        if any(a.startswith("-o") and len(a) > 2 and hits(a[2:]) for a in rest):
            _out("deny", "7z extracts into a protected path")
    elif prog == "git":
        _check_git(rest, ctx, cw)


def _bash(cmd: str, ctx: _Ctx, top: bool = True):
    if top:
        ctx.text = cmd
    if PAID.search(cmd):
        ctx.ask("paid cloud review (VFX Studio budget $3): confirm")
    try:
        segs = list(_segments(cmd))
    except ValueError:
        if _risky_text(cmd, ctx) or any(_k(p) in _k(cmd) for p in ctx.raw):
            ctx.ask("unparseable command mentions a protected path")
        return
    for seg in segs:
        _check_segment(seg, ctx)


def main():
    try:
        data = json.load(sys.stdin)
        ctx = _Ctx(_registry(), data.get("cwd") or os.getcwd())
        name, inp = data.get("tool_name"), data.get("tool_input") or {}
        if name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            fp = inp.get("file_path") or inp.get("notebook_path")
            if fp and _hits(fp, ctx, literal=True):
                _out("deny", f"{fp} is protected (frozen/approved/original)")
        elif name == "Bash":
            _bash(inp.get("command", "") or "", ctx)
        if ctx.asks:
            _out("ask", ctx.asks[0])
    except SystemExit:
        raise
    except Exception as e:  # fail open, loudly
        print(f"vfx_guard error: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(0)


if __name__ == "__main__":
    main()
