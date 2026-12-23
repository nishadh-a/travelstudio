"""The PreToolUse guard is a standalone stdlib script: run it as a subprocess with `-I -S` (no site-packages, no
PYTHONPATH) so any import of travelstudio or a third-party package fails the tests."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
HOOK = REPO / ".claude/hooks/vfx_guard.py"


def run(payload, env):
    r = subprocess.run([sys.executable, "-I", "-S", str(HOOK)], input=json.dumps(payload), capture_output=True,
                       text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout) if r.stdout.strip() else {}


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "vfx"; root.mkdir()
    final = tmp_path / "FINAL"; final.mkdir()
    (root / "protected.json").write_text(json.dumps({"schema_version": 1, "resolve_projects": [],
        "paths": [{"path": str(final), "reason": "frozen_final", "added": "x"}]}))
    e = dict(os.environ, TS_VFX_ROOT=str(root))
    e.pop("PYTHONPATH", None)
    return e, final


def decision(out):
    return out.get("hookSpecificOutput", {}).get("permissionDecision")


def bash(cmd, e, cwd=None):
    payload = {"tool_name": "Bash", "tool_input": {"command": cmd}}
    if cwd:
        payload["cwd"] = str(cwd)
    return decision(run(payload, e))


def test_write_into_final_denied(env):
    e, final = env
    out = run({"tool_name": "Write", "tool_input": {"file_path": str(final / "x.md")}}, e)
    assert decision(out) == "deny"
    assert out["hookSpecificOutput"]["hookEventName"] == "PreToolUse"
    assert out["hookSpecificOutput"]["permissionDecisionReason"]


def test_write_elsewhere_allowed(env, tmp_path):
    e, _ = env
    assert decision(run({"tool_name": "Write", "tool_input": {"file_path": str(tmp_path / "ok.md")}}, e)) is None


@pytest.mark.parametrize("tool,key", [("Edit", "file_path"), ("MultiEdit", "file_path"), ("NotebookEdit", "notebook_path")])
def test_other_write_tools_denied(env, tool, key):
    e, final = env
    assert decision(run({"tool_name": tool, "tool_input": {key: str(final / "n.ipynb")}}, e)) == "deny"


def test_relative_write_resolved_against_cwd(env):
    e, final = env
    out = run({"tool_name": "Write", "cwd": str(final.parent), "tool_input": {"file_path": "FINAL/x.md"}}, e)
    assert decision(out) == "deny"


@pytest.mark.parametrize("cmd", ["rm -rf {F}", "mv {F}/a.mov /tmp/a.mov", "cp /tmp/a {F}/a", "echo x > {F}/a.txt",
                                 "ffmpeg -i in.mp4 -y {F}/out.mp4", "sed -i '' s/a/b/ {F}/n.md", "chmod u+w {F}"])
def test_bash_destructive_denied(env, cmd):
    e, final = env
    assert bash(cmd.format(F=final), e) == "deny"


@pytest.mark.parametrize("cmd", [
    "echo x 2>{F}/err.log",                      # fd-numbered redirect
    "echo x &>> {F}/log",                        # &>> redirect
    "echo x>{F}/a.txt",                          # redirect glued to the word
    "perl -pi -e 's/a/b/' {F}/n.md",             # -i inside a short-option cluster
    "sed --in-place s/a/b/ {F}/n.md",
    "sudo rm {F}/a.mov",                         # wrapper prefix
    "FOO=1 env rm {F}/a.mov",                    # assignment + env wrapper
    "ls /tmp && echo $(rm -rf {F})",             # command substitution
    "echo hi\nrm -rf {F}",                       # newline-separated commands
    "rm -rf {P}",                                # deleting an ANCESTOR of a protected dir
    "rm -rf {P}/*",                              # glob that expands to the protected dir
    "mv {P} /tmp/elsewhere",                     # moving an ancestor away
    "find {F} -name '*.mov' -delete",
    "rsync -a --delete src/ {P}/",               # --delete into an ancestor wipes the package
    "rsync -a src/ {F}/",
    "cp -t {F} /tmp/a",                          # -t target dir
    "dd if=/dev/zero of={F}/a.mov",
    "curl -o {F}/x.bin https://example.com",
    "ffmpeg -i in.mp4 {F}/o1.mp4 -map 0 /tmp/o2.mp4",   # non-final output position
    "tee -a {F}/log < /dev/null",
    "touch {F}/new",
    "ln -sf /tmp/x {F}/link",
])
def test_bash_hardening_denied(env, cmd):
    e, final = env
    assert bash(cmd.format(F=final, P=final.parent), e) == "deny"


def test_bash_relative_path_resolved_against_cwd(env):
    e, final = env
    assert bash("rm FINAL/a.mov", e, cwd=final.parent) == "deny"
    assert bash("rm other/a.mov", e, cwd=final.parent) is None


def test_symlinked_alias_of_protected_dir_denied(env, tmp_path):
    e, final = env
    alias = tmp_path / "alias"; alias.symlink_to(final)
    assert bash(f"rm {alias}/a.mov", e) == "deny"
    assert decision(run({"tool_name": "Write", "tool_input": {"file_path": str(alias / "x")}}, e)) == "deny"


def test_bash_read_allowed(env):
    e, final = env
    assert bash(f"ls -la {final} && shasum -c {final}/SHA256SUMS", e) is None


@pytest.mark.parametrize("cmd", [
    "cp {F}/a.mov /tmp/a.mov",                   # copying OUT of a frozen package is a read
    "rsync -a {F}/ /tmp/copy/",
    "ffmpeg -i {F}/a.mov -y /tmp/out.mp4",       # reading a protected input
    "ditto {F} /tmp/pkg_copy",
    "ln -s {F}/a.mov /tmp/link",
    "cat {F}/a.txt > /tmp/a.txt",
    "sed -n 1p {F}/n.md",
    "echo 'a;b > {F}/x'",                        # a quoted string is not a redirect
    "cp /tmp/a {P}/a",                           # writing next to (not into) the protected dir
    "rm -rf {P}/FINAL_sibling",                  # prefix trap
])
def test_bash_reads_and_neighbours_allowed(env, cmd):
    e, final = env
    assert bash(cmd.format(F=final, P=final.parent), e) is None


def test_paid_review_asks(env):
    e, _ = env
    assert bash("travelstudio vfx review --pair a b", e) == "ask"
    assert bash(".venv/bin/travelstudio vfx compare a b --review", e) == "ask"


def test_unparseable_mentioning_protected_asks(env):
    e, final = env
    assert bash(f"echo \"unterminated {final}", e) == "ask"
    assert bash("echo \"unterminated /tmp/zzz", e) is None


def test_no_registry_allows(tmp_path):
    e = dict(os.environ, TS_VFX_ROOT=str(tmp_path / "empty"))
    e.pop("PYTHONPATH", None)
    assert bash("rm -rf /tmp/whatever", e) is None


def test_garbage_stdin_fails_open(env):
    e, _ = env
    r = subprocess.run([sys.executable, "-I", "-S", str(HOOK)], input="not json", capture_output=True, text=True,
                       env=e, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "" and "vfx_guard error" in r.stderr


def test_settings_registers_hook():
    s = json.loads((REPO / ".claude/settings.json").read_text())
    entry = s["hooks"]["PreToolUse"][0]
    assert set(entry["matcher"].split("|")) >= {"Write", "Edit", "MultiEdit", "NotebookEdit", "Bash"}
    assert "vfx_guard.py" in entry["hooks"][0]["command"]


# --- review findings (2025-03-24): bypasses of the Bash analysis ------------------------------------------------
@pytest.fixture
def henv(env, tmp_path):
    """`env` with HOME = tmp_path, so `$HOME/FINAL` is the protected dir; `Proj` = its parent."""
    e, final = env
    return dict(e, HOME=str(tmp_path)), final


@pytest.mark.parametrize("cmd", [
    "rm -rf $HOME/FINAL",
    'rm -rf "${{HOME}}/FINAL/x"',
    "rm -rf ~/FINAL",
    "D={F}; rm -rf $D",
    "export D={F} && rm -rf $D/a.mov",
    "cd {P} && rm -rf FINAL",
    "cd {F} && rm -f *.mov",
    "cd ~ && rm -rf FINAL",
    "(cd /tmp); rm -rf FINAL",                     # a subshell cd must not hide the original cwd
    "nice -n 10 rm -rf {F}",
    "sudo -u nobody rm -rf {F}",
    "timeout 5 rm -rf {F}",
    "timeout -s KILL 5 rm {F}/a.mov",
    "env -i rm {F}/a.mov",
    "env -u X rm {F}/a.mov",
    "env -C {P} rm -rf FINAL",
    "xargs -n 1 rm -rf {F} < /dev/null",
    "tar -xf a.tar -C {F}",
    "tar xzf a.tgz --directory={F}",
    "tar -cf {F}/a.tar src",
    "unzip -o a.zip -d {F}",
    "7z x a.7z -o{F}",
    "rm -rf {P}/final",                            # case variant (APFS is case-insensitive)
    "rm -rf {P}/Final/x.mov",
    "rm -rf {P}/fin*",
])
def test_review_bypasses_denied(henv, cmd, tmp_path):
    e, final = henv
    work = tmp_path / "work"; work.mkdir()
    cwd = final.parent if cmd.startswith("(cd /tmp)") else work      # cd cases start from an unrelated dir
    assert bash(cmd.format(F=final, P=final.parent), e, cwd=cwd) == "deny", cmd


@pytest.mark.parametrize("cmd", [
    "rm -rf $UNSET_VFX_VAR/FINAL",
    "rm -rf `echo {F}`",
    "rm -rf $(echo {F})",
    "for d in {F}; do rm -rf $d; done",
    "cd $UNSET_VFX_VAR && rm -rf x",
    "cd - && rm -rf x",
    "python3 -c \"open('{F}/a','w')\"",
    "python3 -c \"open('{F_lower}/a','w')\"",
    "perl -e 'unlink \"{F}/a.mov\"'",
    "ruby -e 'File.delete(\"{F}/a\")'",
    "node -e \"require('fs').rmSync('{F}', {{recursive: true}})\"",
    "osascript -e 'do shell script \"rm -rf {F}\"'",
    "python3 -c \"import shutil; shutil.rmtree('{P}')\"",         # an ANCESTOR of the protected dir
    "python3 - <<EOF\nimport shutil\nshutil.rmtree('{F}')\nEOF",
    "echo \"open('{F}/a','w')\" | python3",
    "git -C {P} clean -fdx",
    "git -C {P} checkout -- .",
    "git restore {F}/a.mov",
    "find {P} -name '*.mov' | xargs rm",
])
def test_review_uncertain_asks(henv, cmd):
    e, final = henv
    c = cmd.format(F=final, P=final.parent, F_lower=str(final).lower())
    assert bash(c, e, cwd=final.parent / "elsewhere") == "ask", c


def test_git_inside_protected_cwd_asks(henv):
    e, final = henv
    assert bash("git clean -fdx", e, cwd=final) == "ask"
    assert bash("git checkout .", e, cwd=final) == "ask"


@pytest.mark.parametrize("cmd", [
    "cd /tmp && rm -rf build",
    "rm -rf $HOME/other/x",
    "python3 -c 'print(1)'",
    "tar -cf /tmp/a.tar {F}",                       # archiving a protected dir is a read
    "tar -tf {F}/a.tar",
    "unzip -l {F}/a.zip",
    "git status",
    "git -C /tmp/somerepo clean -fdx",
    "nice -n 10 ls {F}",
    "sudo -u nobody cat {F}/a.txt",
    "timeout 5 shasum -c {F}/SHA256SUMS",
    "travelstudio vfx review spent",               # the ledger read is free
    ".venv/bin/travelstudio vfx review spent && echo ok",
])
def test_review_benign_allowed(henv, cmd, tmp_path):
    e, final = henv
    (tmp_path / "work").mkdir(exist_ok=True)
    assert bash(cmd.format(F=final, P=final.parent), e, cwd=tmp_path / "work") is None, cmd


@pytest.mark.parametrize("cmd", [
    "travelstudio vfx review pair a b",
    "travelstudio vfx review spent; travelstudio vfx review pair a b",
    "travelstudio vfx review spentx",
    ".venv/bin/travelstudio vfx compare a b --window 1,2 --out o --review",
    "python -c 'from travelstudio.vfx import review; review.call()'",
])
def test_paid_review_still_asks(env, cmd):
    e, _ = env
    assert bash(cmd, e) == "ask", cmd


def test_unicode_nfc_vs_nfd_protected_path(tmp_path):
    import unicodedata
    root = tmp_path / "vfx"; root.mkdir()
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    prot = tmp_path / nfc / "FINAL"
    (root / "protected.json").write_text(json.dumps({"schema_version": 1, "resolve_projects": [],
        "paths": [{"path": str(prot), "reason": "frozen_final", "added": "x"}]}))
    e = dict(os.environ, TS_VFX_ROOT=str(root)); e.pop("PYTHONPATH", None)
    assert bash(f"rm -rf {tmp_path / nfd / 'FINAL'}", e) == "deny"
    assert bash(f"rm -rf {tmp_path / nfd.upper() / 'final' / 'a'}", e) == "deny"
    out = run({"tool_name": "Write", "tool_input": {"file_path": str(tmp_path / nfd / "final" / "x.md")}}, e)
    assert decision(out) == "deny"


@pytest.mark.parametrize("cmd", ["HOME=/x rm -rf ~/FINAL", "env HOME=/x rm -rf $HOME/FINAL"])
def test_prefix_assignment_does_not_shadow_the_expansion(henv, cmd):
    e, _ = henv
    assert bash(cmd, e) in ("deny", "ask")
