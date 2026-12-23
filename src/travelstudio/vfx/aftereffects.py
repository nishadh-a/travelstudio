"""After Effects adapter (E1 T10): ExtendScript through `osascript ... DoScriptFile ... with override`.

Protocol: the body is wrapped in an ES3 function that fills `__r` and ALWAYS writes it as JSON to a result file (a
temp dir under the VFX workspace). ExtendScript is ES3: no JSON object, no let/const/arrow functions, so the wrapper
embeds a minimal `__json()` serializer (ASCII-only output, so the file encoding never matters).

Lessons encoded:
- A modal dialog blocks scripting: `with override` + an AppleScript timeout + a Python timeout; a non-zero exit, a
  timeout or a missing result file raise `AEBlocked` ("modal dialog or busy: dismiss it and retry"). Script dialogs
  are suppressed (`app.beginSuppressDialogs`). AE is never launched by us: if it is not running, `AENotRunning`.
- Re-rendering over an existing file opens a modal overwrite prompt: `safe_output(out)` moves it aside FIRST, and the
  JSX refuses (throws) if the file still exists.
- The Best Settings template resets the time span: the span is set AFTER applying the template.
- A user's project is NEVER saved by us. Before opening another project, the current one is closed with
  `DO_NOT_SAVE_CHANGES` only when it has no unsaved changes (`app.project.dirty` is false); when it is dirty, or
  dirtiness cannot be read, or it is untitled and non-empty, the run is REFUSED (save/close it yourself). The one
  exception is the DELIVERED copy itself being open (normalised path compare): it is closed without saving. The
  delivered copy is never saved: closed with `DO_NOT_SAVE_CHANGES`, then the previous project is reopened.
- `reopen_check` opens an exact writable TEMP COPY of the delivered .aep (removed afterwards): a read-only FINAL folder
  makes AE's auto-save raise a hidden modal that hangs scripting (2025-03-24, 1 h 48 min).
  `render_comp` refuses a target project with unsaved user edits; after its own render it saves the target (whose
  only changes are its render queue). Output names are unique per comp (sanitised name + hash of the exact name).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from travelstudio.vfx import mediaqa, protect
from travelstudio.vfx.doctor import AE_NAME, as_str  # noqa: F401  (as_str re-exported)
from travelstudio.vfx.manifest import AppInfo, FileRef, RenderManifest
from travelstudio.vfx.paths import vfx_root
from travelstudio.vfx.workspace import safe_output

TEMPLATE_RE = "High Quality$|Apple ProRes 422 HQ"
RENDER_TIMEOUT_S = 3600
GRACE_S = 60


class AEError(RuntimeError):
    pass


class AEBlocked(AEError):
    pass


class AENotRunning(AEError):
    pass


# --- string literals ---------------------------------------------------------------------------------------------
def js_str(s) -> str:
    """An ES3 string literal (ASCII only; quotes, backslashes, controls and non-ASCII escaped)."""
    return json.dumps(str(s), ensure_ascii=True)


WRAPPER = r"""(function () {
  var __r = {};
  var __out = @@OUT@@;
  function __json(v) {
    var t = typeof v, i, a, s, c, n, h;
    if (v === null || v === undefined || t == "function") return "null";
    if (t == "number") return isFinite(v) ? String(v) : "null";
    if (t == "boolean") return v ? "true" : "false";
    if (t == "string") {
      s = "";
      for (i = 0; i < v.length; i++) {
        c = v.charAt(i); n = v.charCodeAt(i);
        if (c == "\"") s += "\\\"";
        else if (c == "\\") s += "\\\\";
        else if (n < 32 || n > 126) { h = n.toString(16); while (h.length < 4) h = "0" + h; s += "\\u" + h; }
        else s += c;
      }
      return "\"" + s + "\"";
    }
    if (v instanceof Array) {
      a = [];
      for (i = 0; i < v.length; i++) a.push(__json(v[i]));
      return "[" + a.join(",") + "]";
    }
    a = [];
    for (i in v) if (v.hasOwnProperty(i)) a.push(__json(String(i)) + ":" + __json(v[i]));
    return "{" + a.join(",") + "}";
  }
  try { app.beginSuppressDialogs(); } catch (__e0) {}
  try {
    (function () {
@@BODY@@
    })();
  } catch (e) {
    var __m = "error";
    try { __m = e.toString() + " line " + e.line; } catch (__x) {}
    __r.error = __m;
  }
  try { app.endSuppressDialogs(false); } catch (__e1) {}
  var __f = new File(__out);
  __f.encoding = "UTF-8";
  __f.open("w");
  __f.write(__json(__r));
  __f.close();
})();
"""


def wrap_jsx(body: str, result_path: Path) -> str:
    return WRAPPER.replace("@@OUT@@", js_str(Path(result_path))).replace("@@BODY@@", body)


def _ae_running(run: Callable) -> bool:
    p = run(["pgrep", "-f", f"{AE_NAME}.app/Contents/MacOS/"], capture_output=True, text=True, timeout=10)
    if p.returncode == 1:
        return False
    if p.returncode != 0:
        raise AEError(f"cannot tell whether After Effects is running (pgrep rc {p.returncode})")
    return True


def run_jsx(body: str, *, timeout: float = 600, run: Callable = subprocess.run, workdir: Optional[Path] = None,
            check_running: bool = True) -> dict:
    if check_running and not _ae_running(run):
        raise AENotRunning("After Effects is not running: open it (no modal dialogs up) and retry")
    base = Path(workdir) if workdir is not None else vfx_root() / "tmp" / "ae"
    base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="jsx_", dir=base))
    result, script = d / "result.json", d / "script.jsx"
    script.write_text(wrap_jsx(body, result), encoding="utf-8")
    t = int(timeout)
    cmd = ["osascript", "-e", f"with timeout of {t} seconds",
           "-e", f'tell application "{AE_NAME}" to DoScriptFile {as_str(script)} with override',
           "-e", "end timeout"]
    blocked = "modal dialog or busy: dismiss it and retry"
    try:
        p = run(cmd, capture_output=True, text=True, timeout=t + GRACE_S)
    except subprocess.TimeoutExpired as exc:
        raise AEBlocked(f"{blocked} (timed out after {t} s)") from exc
    if p.returncode != 0:
        raise AEBlocked(f"{blocked} (osascript exit {p.returncode}: {(p.stderr or '').strip()[-300:]})")
    if not result.is_file():
        raise AEBlocked(f"{blocked} (no result file)")
    try:
        res = json.loads(result.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise AEError(f"unparseable result file {result}") from exc
    if res.get("error"):
        raise AEError(f"ExtendScript error: {res['error']}")
    shutil.rmtree(d, ignore_errors=True)
    return res


def version(*, run: Callable = subprocess.run, workdir: Optional[Path] = None) -> str:
    return str(run_jsx("__r.version = app.version;", run=run, workdir=workdir, timeout=60)["version"])


def current_project(*, run: Callable = subprocess.run, workdir: Optional[Path] = None) -> Optional[str]:
    res = run_jsx("__r.current = (app.project && app.project.file) ? app.project.file.fsName : null;",
                  run=run, workdir=workdir, timeout=60)
    return res.get("current")


# --- JSX bodies ----------------------------------------------------------------------------------------------------
HELPERS = r"""
  function __findComp(n) {
    for (var i = 1; i <= app.project.numItems; i++) {
      var it = app.project.item(i);
      if (it instanceof CompItem && it.name == n) return it;
    }
    return null;
  }
  function __queue(C, outPath, s0, n, tplRe) {
    var rq = app.project.renderQueue;
    for (var j = rq.numItems; j >= 1; j--) rq.item(j).remove();
    var item = rq.items.add(C), rs = item.templates, best = null, t;
    for (t = 0; t < rs.length; t++) if (rs[t] == "Best Settings") best = rs[t];
    if (!best) for (t = 0; t < rs.length; t++) if (/Best/i.test(rs[t])) { best = rs[t]; break; }
    if (!best) throw new Error("no Best Settings render template");
    item.applyTemplate(best);
    var fd = C.frameDuration, nn = (n === null) ? Math.round(C.duration / fd) : n;
    item.timeSpanStart = s0 * fd;            // AFTER the template: Best Settings resets the span
    item.timeSpanDuration = nn * fd;
    var om = item.outputModule(1), ts = om.templates, applied = null, re = new RegExp(tplRe, "i");
    for (t = 0; t < ts.length; t++) if (re.test(ts[t])) { om.applyTemplate(ts[t]); applied = ts[t]; break; }
    if (!applied) throw new Error("no output module template matches " + tplRe);
    var f = new File(outPath);
    if (f.exists) throw new Error("output exists (AE would open an overwrite dialog): " + outPath);
    om.file = f;
    return {frames: nn, fps: C.frameRate, render_template: best, output_template: applied};
  }
  function __dirty(P) {
    var d;
    try { d = P.dirty; } catch (__d) { d = undefined; }
    if (d !== true && d !== false)
      throw new Error("cannot tell whether the open project has unsaved changes: save or close it first");
    return d;
  }
  function __leaveCurrent(expect, discard) {
    var cur = app.project, curPath = (cur && cur.file) ? cur.file.fsName : null;
    if (expect !== null && curPath !== expect) throw new Error("the open project changed: " + curPath);
    if (curPath !== null) {
      if (!discard && __dirty(cur))
        throw new Error("the open project has unsaved changes: save or close it yourself, then retry: " + curPath);
      cur.close(CloseOptions.DO_NOT_SAVE_CHANGES);     // never saved: clean, or the delivered copy itself
    } else if (cur && cur.numItems > 0) {
      throw new Error("the open project is untitled and not empty (unsaved changes): save or close it first");
    }
    return curPath;
  }
"""


def _span_js(span) -> tuple[str, str]:
    if span is None:
        return "0", "null"
    s0, n = int(span[0]), int(span[1])
    if s0 < 0 or n <= 0:
        raise ValueError(f"bad span {span}")
    return str(s0), str(n)


def _js_or_null(p) -> str:
    return "null" if p is None else js_str(p)


def render_jsx(project: Path, comp: str, out: Path, template_re: str, span, expect_current: Optional[str]) -> str:
    s0, n = _span_js(span)
    return HELPERS + f"""
  var __project = {js_str(Path(project))};
  var __target = {js_str(Path(out))};
  var __expect = {_js_or_null(expect_current)};
  var P = new File(__project);
  var curPath = (app.project && app.project.file) ? app.project.file.fsName : null;
  if (curPath !== P.fsName) {{
    __leaveCurrent(__expect, false);
    app.open(P);
  }} else if (__dirty(app.project)) {{
    throw new Error("the project to render has unsaved changes: save it yourself first: " + __project);
  }}
  if (!app.project.file || app.project.file.fsName !== P.fsName) throw new Error("could not open " + __project);
  var C = __findComp({js_str(comp)});
  if (!C) throw new Error("comp not found: " + {js_str(comp)});
  var q = __queue(C, __target, {s0}, {n}, {js_str(template_re)});
  var rq = app.project.renderQueue;
  rq.render();
  app.project.save();
  __r.frames = q.frames; __r.fps = q.fps; __r.render_template = q.render_template;
  __r.output_template = q.output_template; __r.version = app.version; __r.project = app.project.file.fsName;
  __r.exists = new File(__target).exists;
"""


def reopen_jsx(delivered: Path, comps: list[str], outs: dict, template_re: str, expect_current: Optional[str],
               discard_current: bool) -> str:
    names = json.dumps([str(c) for c in comps], ensure_ascii=True)
    paths = json.dumps([str(outs[c]) for c in comps], ensure_ascii=True)
    return HELPERS + f"""
  var __delivered = {js_str(Path(delivered))};
  var __names = {names};
  var __outs = {paths};
  var __expect = {_js_or_null(expect_current)};
  var __discardCurrent = {"true" if discard_current else "false"};
  var prevPath = __leaveCurrent(__expect, __discardCurrent);
  __r.previous = prevPath;
  __r.version = app.version;
  try {{
    app.open(new File(__delivered));
    if (!app.project.file || app.project.file.fsName !== new File(__delivered).fsName)
      throw new Error("could not open the delivered copy " + __delivered);
    var miss = [];
    for (var i = 1; i <= app.project.numItems; i++) {{
      var it = app.project.item(i);
      if (it instanceof FootageItem && it.footageMissing) miss.push(it.name);
    }}
    __r.missing = miss;
    __r.renders = {{}};
    for (var k = 0; k < __names.length; k++) {{
      var C = __findComp(__names[k]);
      if (!C) throw new Error("comp not found in the delivered copy: " + __names[k]);
      var q = __queue(C, __outs[k], 0, null, {js_str(template_re)});
      app.project.renderQueue.render();
      __r.renders[__names[k]] = {{frames: q.frames, exists: new File(__outs[k]).exists}};
    }}
  }} finally {{
    try {{ app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES); }} catch (__c) {{ __r.close_error = __c.toString(); }}
    if (prevPath !== null) {{
      try {{ app.open(new File(prevPath)); __r.reopened = app.project.file.fsName; }}
      catch (__o) {{ __r.reopen_error = __o.toString(); }}
    }}
  }}
"""


# --- public API ----------------------------------------------------------------------------------------------------
def _current_state(run: Callable, workdir: Optional[Path], delivered: Optional[Path] = None) -> tuple[Optional[str], bool]:
    """(current project path as AE reports it, whether it IS the delivered copy: closed without saving)."""
    cur = current_project(run=run, workdir=workdir)
    is_delivered = cur is not None and delivered is not None and \
        protect.key(Path(cur).resolve()) == protect.key(Path(delivered).resolve())
    return cur, is_delivered


def _fresh(p: Path, start: float) -> bool:
    return p.is_file() and p.stat().st_mtime >= int(start)


def render_comp(project: Path, comp: str, out: Path, *, template_re: str = TEMPLATE_RE, span=None,
                run: Callable = subprocess.run, probe: Callable = mediaqa.probe, timeout: float = RENDER_TIMEOUT_S,
                workdir: Optional[Path] = None) -> RenderManifest:
    """Render `comp` of `project` to `out` (ProRes via the output template). `span` = (first_frame, n_frames)."""
    project, out = Path(project), Path(out)
    if protect.is_protected(project):
        raise PermissionError(f"{project} is protected: render_comp saves the project after rendering; "
                              f"use reopen_check")
    out = safe_output(out)                                # FIRST: AE must never see an existing file (modal prompt)
    out.parent.mkdir(parents=True, exist_ok=True)
    expect, _ = _current_state(run, workdir)
    start = time.time()
    res = run_jsx(render_jsx(project.resolve(), comp, out.resolve(), template_re, span, expect),
                  run=run, workdir=workdir, timeout=timeout)
    if not _fresh(out, start):
        raise AEError(f"{out} was not written by this render")
    got = probe(out).get("frames")
    if got != res.get("frames"):
        raise AEError(f"{out}: {got} frames decoded, comp span has {res.get('frames')} frames")
    return RenderManifest(
        app=AppInfo(name="aftereffects", version=str(res.get("version")),
                    settings={"comp": comp, "span": list(span) if span else None, "fps": res.get("fps"),
                              "render_template": res.get("render_template"),
                              "output_template": res.get("output_template")}),
        project=FileRef.of(project, role="project"), outputs=[FileRef.of(out, role="render")],
        frames=list(range(int(span[0]) if span else 0, (int(span[0]) if span else 0) + int(got))),
        complete=True)


def _rgb48_frames(path: Path):
    """Lazy frame stream (uint16); never the whole clip in memory."""
    return mediaqa.iter_rgb48(path)


def _safe_file_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s) or "comp"


def _out_name(comp: str) -> str:
    """Unique per comp even on a case-insensitive FS: sanitised name + short hash of the EXACT comp name."""
    return f"ae_{_safe_file_name(comp)}_{hashlib.sha256(comp.encode('utf-8')).hexdigest()[:8]}.mov"


def compare_frames(a, b, max_mse: float) -> dict:
    """Frame-exact comparison of two frame sequences (arrays or generators), streamed pair by pair."""
    from itertools import zip_longest
    na = nb = ident = 0
    mse, same_shape = [], True
    for fa, fb in zip_longest(a, b):
        na += fa is not None
        nb += fb is not None
        if fa is None or fb is None:
            continue
        if fa.shape != fb.shape:
            same_shape = False
            continue
        m = float(np.mean(((fa.astype(np.float64) - fb.astype(np.float64)) / 65535.0) ** 2))
        mse.append(m)
        ident += m == 0.0
    return {"frames": [na, nb], "identical_frames": ident, "max_mse": max(mse, default=None),
            "ok": same_shape and na == nb and na > 0 and all(m <= max_mse for m in mse)}


def reopen_check(delivered_aep: Path, comps: list[str], references: dict, out_dir: Path, *,
                 template_re: str = TEMPLATE_RE, run: Callable = subprocess.run,
                 read_frames: Callable = _rgb48_frames, max_mse: float = 1e-6,
                 timeout: float = RENDER_TIMEOUT_S, workdir: Optional[Path] = None) -> dict:
    """Open the DELIVERED copy, list missing footage, re-render each comp to `out_dir`, close it without saving and
    reopen the previous project; then compare each re-render frame-exactly (rgb48) with its reference."""
    delivered_aep, out_dir = Path(delivered_aep), Path(out_dir)
    if not delivered_aep.is_file():
        raise FileNotFoundError(delivered_aep)
    if not comps:
        raise ValueError("no comps")
    if protect.is_protected(out_dir):
        raise PermissionError(f"{out_dir} is protected")
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(set(comps)) != len(comps):
        raise ValueError(f"duplicate comp names in {comps}")
    outs = {c: safe_output(out_dir / _out_name(c)).resolve() for c in comps}
    expect, discard = _current_state(run, workdir, delivered=delivered_aep)
    # Open an exact, WRITABLE temp copy, never the delivery in place: a read-only (frozen) folder makes AE fail to
    # create its Auto-Save folder next to the project and raise a hidden modal that hangs scripting (2025-03-24).
    # Footage paths in a delivered .aep are absolute, so links resolve exactly as from the original.
    base = Path(workdir) if workdir is not None else vfx_root() / "tmp" / "ae"
    base.mkdir(parents=True, exist_ok=True)
    copy_dir = Path(tempfile.mkdtemp(prefix="reopen_", dir=base))
    copy = copy_dir / delivered_aep.name
    shutil.copyfile(delivered_aep, copy)
    start = time.time()
    try:
        res = run_jsx(reopen_jsx(copy.resolve(), comps, outs, template_re, expect, discard),
                      run=run, workdir=workdir, timeout=timeout * len(comps))
    finally:
        shutil.rmtree(copy_dir, ignore_errors=True)
    per, ident, total = {}, 0, 0
    for c in comps:
        o = outs[c]
        if not _fresh(o, start):
            per[c] = {"ok": False, "error": "re-render not written by this run"}
            continue
        r = compare_frames(read_frames(o), read_frames(Path(references[c])), max_mse)
        r["path"] = str(o)
        per[c] = r
        ident += r["identical_frames"]
        total += r["frames"][1]
    missing = list(res.get("missing") or [])
    reopened_ok = res.get("previous") is None or res.get("reopened") == res.get("previous")
    return {"ok": not missing and reopened_ok and all(r.get("ok") for r in per.values()),
            "missing": missing, "identical_frames": ident, "frames": total, "comps": per,
            "previous": res.get("previous"), "reopened": res.get("reopened"),
            "reopen_error": res.get("reopen_error"), "version": res.get("version"),
            "delivered": str(delivered_aep), "opened_copy": str(copy.resolve())}
