"""After Effects adapter (E1 T10) with a fake runner (never drives AE).

Lessons encoded: a modal dialog blocks scripting (`with override` + timeout + result-file protocol, missing result =
blocked); re-rendering over an existing file opens a modal prompt (move it aside FIRST); the Best Settings template
resets the time span (set the span AFTER applying it); the delivered copy is closed DO_NOT_SAVE_CHANGES."""
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from travelstudio.vfx import aftereffects as AE
from travelstudio.vfx import protect
from travelstudio.vfx import workspace as W

ES3_FORBIDDEN = re.compile(r"\blet\s|\bconst\s|=>|\bJSON\.|`|\bclass\s")


class FakeAE:
    """`subprocess.run` stand-in: pgrep says AE is running; osascript 'runs' the JSX by calling `handler(jsx, out)`,
    which returns the result dict to write (or None to write nothing)."""

    def __init__(self, handler=None, *, rc=0, timeout=False, running=True, current=None):
        self.handler = handler or (lambda jsx, out: {})
        self.rc, self.timeout, self.running, self.current = rc, timeout, running, current
        self.calls, self.scripts = [], []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        if cmd[0] == "pgrep":
            return SimpleNamespace(returncode=0 if self.running else 1, stdout="4242\n" if self.running else "",
                                   stderr="")
        assert cmd[0] == "osascript"
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        script = " ".join(cmd)
        path = json.loads(re.search(r'DoScriptFile ("(?:[^"\\]|\\.)*")', script).group(1))
        jsx = Path(path).read_text()
        self.scripts.append(jsx)
        out = json.loads(re.search(r"var __out = (\"(?:[^\"\\]|\\.)*\");", jsx).group(1))
        if "__r.current = " in jsx:                       # the current-project query
            res = {"current": self.current}
        else:
            res = self.handler(jsx, out)
        if self.rc == 0 and res is not None:
            Path(out).write_text(json.dumps(res))
        return SimpleNamespace(returncode=self.rc, stdout="", stderr="execution error: -1712" if self.rc else "")


# --- run_jsx ---------------------------------------------------------------------------------------------------
def test_script_uses_override_timeout_and_result_path(tmp_path):
    fake = FakeAE(lambda jsx, out: {"version": "25.1"})
    assert AE.run_jsx("__r.version = app.version;", run=fake, workdir=tmp_path, timeout=77) == {"version": "25.1"}
    osa = fake.calls[-1]
    joined = " ".join(osa)
    assert "with override" in joined and "with timeout of 77 seconds" in joined and "end timeout" in joined
    assert f'tell application "{AE.AE_NAME}"' in joined
    jsx = fake.scripts[0]
    assert "var __out = " in jsx and str(tmp_path) in jsx and "__r.version = app.version;" in jsx


def test_nonzero_exit_without_result_is_blocked(tmp_path):
    with pytest.raises(AE.AEBlocked, match="modal dialog or busy"):
        AE.run_jsx("__r.a = 1;", run=FakeAE(rc=1), workdir=tmp_path)


def test_missing_result_is_blocked(tmp_path):
    with pytest.raises(AE.AEBlocked):
        AE.run_jsx("__r.a = 1;", run=FakeAE(lambda jsx, out: None), workdir=tmp_path)


def test_timeout_is_blocked(tmp_path):
    with pytest.raises(AE.AEBlocked):
        AE.run_jsx("__r.a = 1;", run=FakeAE(timeout=True), workdir=tmp_path)


def test_result_error_raises_aeerror(tmp_path):
    with pytest.raises(AE.AEError, match="x"):
        AE.run_jsx("__r.a = 1;", run=FakeAE(lambda jsx, out: {"error": "x"}), workdir=tmp_path)


def test_not_running_refuses_without_launching(tmp_path):
    fake = FakeAE(running=False)
    with pytest.raises(AE.AENotRunning):
        AE.run_jsx("__r.a = 1;", run=fake, workdir=tmp_path)
    assert all(c[0] != "osascript" for c in fake.calls)       # `tell application` would launch AE


def test_version(tmp_path):
    assert AE.version(run=FakeAE(lambda jsx, out: {"version": "25.1.0x12"}), workdir=tmp_path) == "25.1.0x12"


def test_string_escaping_for_applescript_and_js():
    p = 'a "quoted" \\ path/ü'
    assert AE.as_str(p) == '"a \\"quoted\\" \\\\ path/ü"'
    assert json.loads(AE.js_str(p)) == p and "ü" not in AE.js_str(p)          # ASCII-only JS literal
    with pytest.raises(ValueError):
        AE.as_str("bad\npath")


def test_generated_jsx_is_es3_safe(tmp_path):
    texts = [AE.wrap_jsx("__r.a = 1;", tmp_path / "r.json"),
             AE.render_jsx(tmp_path / "p.aep", "comp", tmp_path / "o.mov", AE.TEMPLATE_RE, None, None),
             AE.reopen_jsx(tmp_path / "d.aep", ["c1"], {"c1": tmp_path / "c1.mov"}, AE.TEMPLATE_RE, None, False)]
    for t in texts:
        assert not ES3_FORBIDDEN.search(t), ES3_FORBIDDEN.search(t)


NODE_SHIM = """
var fs = require('fs');
var app = {beginSuppressDialogs: function () {}, endSuppressDialogs: function () {}};
function File(p) { this.p = p; }
File.prototype.open = function () { return true; };
File.prototype.write = function (s) { fs.writeFileSync(this.p, s); };
File.prototype.close = function () {};
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("body,expected", [
    ('__r.s = "q\\"uote \\\\ nl\\n tab\\t \\u00fc"; __r.n = 1.5; __r.b = true; __r.z = null; '
     '__r.a = [1, "x", [false]]; __r.o = {k: {j: 2}};',
     {"s": 'q"uote \\ nl\n tab\t ü', "n": 1.5, "b": True, "z": None, "a": [1, "x", [False]], "o": {"k": {"j": 2}}}),
    ('throw new Error("boom");', None),
])
def test_wrapper_serialises_and_catches_in_a_js_engine(tmp_path, body, expected):
    res = tmp_path / "r.json"
    js = tmp_path / "s.js"
    js.write_text(NODE_SHIM + AE.wrap_jsx(body, res))
    subprocess.run(["node", str(js)], check=True, timeout=30)
    got = json.loads(res.read_text())
    if expected is None:
        assert "boom" in got["error"]
    else:
        assert got == expected


# --- render_comp -----------------------------------------------------------------------------------------------
@pytest.fixture
def version_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "root"))
    exp = W.new_experiment("r", "e")
    return W.new_version(exp)


def _renderer(order, frames=10):
    def handler(jsx, out):
        target = json.loads(re.search(r"var __target = (\"(?:[^\"\\]|\\.)*\");", jsx).group(1))
        order.append(("run", Path(target).exists()))
        Path(target).write_bytes(b"MOV")
        return {"frames": frames, "fps": 29.97, "version": "25.1", "render_template": "Best Settings",
                "output_template": "High Quality", "project": "/p.aep"}
    return handler


def test_render_comp_moves_existing_output_aside_before_run(tmp_path, version_dir):
    out = version_dir / "renders" / "comp.mov"
    out.write_bytes(b"OLD")
    order = []
    proj = tmp_path / "p.aep"
    proj.write_bytes(b"AEP")
    m = AE.render_comp(proj, "comp", out, run=FakeAE(_renderer(order)), workdir=tmp_path / "w",
                       probe=lambda p: {"frames": 10})
    assert order == [("run", False)]                     # the old file was gone before AE ran
    sup = list((version_dir.parent / "superseded").iterdir())
    assert len(sup) == 1 and sup[0].read_bytes() == b"OLD"
    assert m.complete and m.app.name == "aftereffects" and m.outputs[0].path == str(out.resolve())
    assert m.app.settings["output_template"] == "High Quality" and m.project.role == "project"


def test_render_comp_frame_count_mismatch_raises(tmp_path, version_dir):
    proj = tmp_path / "p.aep"
    proj.write_bytes(b"AEP")
    with pytest.raises(AE.AEError, match="frames"):
        AE.render_comp(proj, "comp", version_dir / "renders" / "c.mov", run=FakeAE(_renderer([])),
                       workdir=tmp_path / "w", probe=lambda p: {"frames": 9})


def test_render_comp_missing_output_raises(tmp_path, version_dir):
    proj = tmp_path / "p.aep"
    proj.write_bytes(b"AEP")
    fake = FakeAE(lambda jsx, out: {"frames": 10, "version": "25.1"})
    with pytest.raises(AE.AEError, match="not written"):
        AE.render_comp(proj, "comp", version_dir / "renders" / "c.mov", run=fake, workdir=tmp_path / "w",
                       probe=lambda p: {"frames": 10})


def test_render_comp_refuses_protected_project(tmp_path, version_dir):
    d = tmp_path / "frozen"
    d.mkdir()
    (d / "p.aep").write_bytes(b"AEP")
    protect.add_path(d, "frozen_final")
    with pytest.raises(PermissionError):
        AE.render_comp(d / "p.aep", "comp", version_dir / "renders" / "c.mov", run=FakeAE(), workdir=tmp_path)


def test_render_jsx_applies_template_before_time_span(tmp_path):
    jsx = AE.render_jsx(tmp_path / "p.aep", "comp", tmp_path / "o.mov", AE.TEMPLATE_RE, (5, 10), None)
    assert jsx.index("item.applyTemplate(") < jsx.index("item.timeSpanStart")
    assert jsx.index("item.applyTemplate(") < jsx.index("item.timeSpanDuration")
    assert "Best Settings" in jsx and "app.project.save()" in jsx and "rq.render()" in jsx


def test_protected_current_project_is_never_saved(tmp_path, version_dir):
    d = tmp_path / "frozen"
    d.mkdir()
    protect.add_path(d, "frozen_final")
    proj = tmp_path / "p.aep"
    proj.write_bytes(b"AEP")
    fake = FakeAE(_renderer([]), current=str(d / "open.aep"))
    AE.render_comp(proj, "comp", version_dir / "renders" / "c.mov", run=fake, workdir=tmp_path / "w",
                   probe=lambda p: {"frames": 10})
    jsx = fake.scripts[-1]
    assert jsx.count("app.project.save()") == 1 and jsx.index("rq.render()") < jsx.index("app.project.save()")


# --- reopen_check ----------------------------------------------------------------------------------------------
def _reopen_handler(missing=(), frames=10):
    def handler(jsx, out):
        outs = json.loads(re.search(r"var __outs = (\[.*?\]);", jsx).group(1))
        for o in outs:
            Path(o).write_bytes(b"MOV")
        assert "CloseOptions.DO_NOT_SAVE_CHANGES" in jsx
        return {"missing": list(missing), "renders": {"c1": {"frames": frames, "exists": True}},
                "previous": "/work.aep", "reopened": "/work.aep", "version": "25.1"}
    return handler


def _frames(n, offset=0):
    a = np.zeros((n, 4, 4, 3), np.uint16)
    a[:, 0, 0, 0] = np.arange(n)
    if offset:
        a[-1, 1, 1, 1] += offset
    return a


def test_reopen_check_identical(tmp_path, version_dir):
    ref = tmp_path / "ref.mov"
    ref.write_bytes(b"REF")
    out_dir = version_dir / "review"
    (tmp_path / "d.aep").write_bytes(b"AEP")
    r = AE.reopen_check(tmp_path / "d.aep", ["c1"], {"c1": ref}, out_dir, run=FakeAE(_reopen_handler()),
                        workdir=tmp_path / "w", read_frames=lambda p: _frames(10))
    assert r["ok"] and r["missing"] == [] and r["identical_frames"] == 10 and r["frames"] == 10


def test_reopen_check_reports_missing_and_differences(tmp_path, version_dir):
    ref = tmp_path / "ref.mov"
    ref.write_bytes(b"REF")
    reads = {"ref.mov": _frames(10)}
    (tmp_path / "d.aep").write_bytes(b"AEP")
    r = AE.reopen_check(tmp_path / "d.aep", ["c1"], {"c1": ref}, version_dir / "review",
                        run=FakeAE(_reopen_handler(missing=["plate.png"])), workdir=tmp_path / "w",
                        read_frames=lambda p: reads.get(Path(p).name, _frames(10, offset=4000)))
    assert r["ok"] is False and r["missing"] == ["plate.png"] and r["identical_frames"] == 9


def test_reopen_jsx_never_saves_and_closes_without_saving(tmp_path):
    jsx = AE.reopen_jsx(tmp_path / "d.aep", ["c1"], {"c1": tmp_path / "c1.mov"}, AE.TEMPLATE_RE, None, False)
    assert "app.project.save()" not in jsx and ".save()" not in jsx.replace("Project.prototype", "")
    assert jsx.index("app.open(new File(__delivered))") < jsx.rindex("CloseOptions.DO_NOT_SAVE_CHANGES")
    assert jsx.index("finally") < jsx.rindex("CloseOptions.DO_NOT_SAVE_CHANGES")   # closed even when a render fails


# --- review findings 4 and 11: never save a user's project; unique output names ---------------------------------
AE_SHIM = r"""
var fs = require('fs');
var LOG = [];
function File(p) { this.p = p; this.fsName = p; this.exists = fs.existsSync(p); }
File.prototype.open = function () { return true; };
File.prototype.write = function (s) { fs.writeFileSync(this.p, s); };
File.prototype.close = function () {};
var CloseOptions = {DO_NOT_SAVE_CHANGES: "DNS", SAVE_CHANGES: "SAVE", PROMPT_TO_SAVE_CHANGES: "PROMPT"};
function CompItem(n) { this.name = n; this.frameDuration = 0.1; this.duration = 1; this.frameRate = 10; }
function FootageItem() {}
function Project(path, dirty, n) {
  this.file = path ? new File(path) : null; this.dirty = dirty; this.numItems = n;
  this.comps = [new CompItem("c1"), new CompItem("comp")];
  var om = {templates: ["High Quality"], applyTemplate: function () {}, file: null};
  var item = {templates: ["Best Settings"], applyTemplate: function () {}, outputModule: function () { return om; }};
  this.renderQueue = {numItems: 0, items: {add: function () { return item; }},
    render: function () { LOG.push("render"); fs.writeFileSync(om.file.p, "MOV"); }};
}
Project.prototype.item = function (i) { return this.comps[i - 1]; };
Project.prototype.save = function () { LOG.push("save:" + (this.file ? this.file.fsName : null)); };
Project.prototype.close = function (o) {
  LOG.push("close:" + (this.file ? this.file.fsName : null) + ":" + o);
  app.project = new Project(null, false, 0);
};
var app = {version: "25.1", beginSuppressDialogs: function () {}, endSuppressDialogs: function () {},
  open: function (f) { LOG.push("open:" + f.fsName); app.project = new Project(f.fsName, false, 2); }};
app.project = new Project(@@CUR@@, @@DIRTY@@, @@N@@);
"""


def _run_shim(tmp_path, jsx, cur, dirty, n=2):
    import shutil as _sh
    if _sh.which("node") is None:
        pytest.skip("node not installed")
    res, js, log = tmp_path / "r.json", tmp_path / "s.js", tmp_path / "log.json"
    shim = AE_SHIM.replace("@@CUR@@", json.dumps(cur)).replace("@@DIRTY@@", dirty).replace("@@N@@", str(n))
    js.write_text(shim + AE.wrap_jsx(jsx, res) + f"\nfs.writeFileSync({json.dumps(str(log))}, JSON.stringify(LOG));\n")
    subprocess.run(["node", str(js)], check=True, timeout=30)
    return json.loads(res.read_text()), json.loads(log.read_text())


def _reopen(tmp_path, cur, discard):
    return AE.reopen_jsx(tmp_path / "d.aep", ["c1"], {"c1": tmp_path / "c1.mov"}, AE.TEMPLATE_RE, cur, discard)


def test_reopen_clean_current_is_closed_unsaved_and_reopened(tmp_path):
    r, log = _run_shim(tmp_path, _reopen(tmp_path, "/work.aep", False), "/work.aep", "false")
    assert "error" not in r, r
    assert not any(x.startswith("save") for x in log)
    assert log[0] == "close:/work.aep:DNS" and log[-1] == "open:/work.aep" and "render" in log


@pytest.mark.parametrize("dirty", ["true", "undefined"])
def test_reopen_refuses_when_current_has_or_may_have_unsaved_changes(tmp_path, dirty):
    r, log = _run_shim(tmp_path, _reopen(tmp_path, "/work.aep", False), "/work.aep", dirty)
    assert "unsaved" in r["error"]
    assert log == []                                     # nothing saved, closed or opened


def test_reopen_current_is_the_delivered_copy_closed_without_saving(tmp_path):
    d = str(tmp_path / "d.aep")
    r, log = _run_shim(tmp_path, _reopen(tmp_path, d, True), d, "true")
    assert "error" not in r, r
    assert not any(x.startswith("save") for x in log) and log[0] == f"close:{d}:DNS"


def test_reopen_check_flags_current_delivered_copy_by_normalised_path(tmp_path, version_dir):
    ref = tmp_path / "ref.mov"; ref.write_bytes(b"REF")
    d = tmp_path / "Delivered.aep"; d.write_bytes(b"AEP")
    fake = FakeAE(_reopen_handler(), current=str(tmp_path / "delivered.AEP"))      # same file, other case
    AE.reopen_check(d, ["c1"], {"c1": ref}, version_dir / "review", run=fake, workdir=tmp_path / "w",
                    read_frames=lambda p: _frames(10))
    assert "var __discardCurrent = true;" in fake.scripts[-1]
    fake2 = FakeAE(_reopen_handler(), current=str(tmp_path / "other.aep"))
    AE.reopen_check(d, ["c1"], {"c1": ref}, version_dir / "review", run=fake2, workdir=tmp_path / "w",
                    read_frames=lambda p: _frames(10))
    assert "var __discardCurrent = false;" in fake2.scripts[-1]


def _render(tmp_path, cur, out="o.mov"):
    return AE.render_jsx(tmp_path / "p.aep", "comp", tmp_path / out, AE.TEMPLATE_RE, None, cur)


@pytest.mark.parametrize("which,dirty", [("other", "true"), ("other", "undefined"), ("target", "true"),
                                         ("target", "undefined")])
def test_render_refuses_unsaved_user_edits(tmp_path, which, dirty):
    cur = str(tmp_path / "p.aep") if which == "target" else "/work.aep"
    r, log = _run_shim(tmp_path, _render(tmp_path, cur), cur, dirty)
    assert "unsaved" in r["error"] and not any(x.startswith("save") for x in log) and "render" not in log


def test_render_saves_only_the_target_after_its_own_render(tmp_path):
    r, log = _run_shim(tmp_path, _render(tmp_path, "/work.aep"), "/work.aep", "false")
    assert "error" not in r, r
    p = str(tmp_path / "p.aep")
    assert log == ["close:/work.aep:DNS", f"open:{p}", "render", f"save:{p}"]
    second = tmp_path / "second"; second.mkdir()
    r, log = _run_shim(second, _render(tmp_path, p, "o2.mov"), p, "false")   # the target is already open, clean
    assert "error" not in r, r
    assert log == ["render", f"save:{p}"]


def test_reopen_output_names_unique_per_comp_on_a_case_insensitive_fs(tmp_path, version_dir):
    ref = tmp_path / "ref.mov"; ref.write_bytes(b"REF")
    d = tmp_path / "d.aep"; d.write_bytes(b"AEP")
    comps = ["Comp A", "comp_a", "comp/a"]
    seen = {}

    def handler(jsx, out):
        outs = json.loads(re.search(r"var __outs = (\[.*?\]);", jsx).group(1))
        seen["outs"] = outs
        for o in outs:
            Path(o).write_bytes(b"MOV")
        return {"missing": [], "renders": {}, "previous": None, "version": "25.1"}
    AE.reopen_check(d, comps, {c: ref for c in comps}, version_dir / "review", run=FakeAE(handler),
                    workdir=tmp_path / "w", read_frames=lambda p: _frames(3))
    names = [Path(o).name.casefold() for o in seen["outs"]]
    assert len(set(names)) == 3


# --- 2025-03-24: a read-only delivered .aep hangs AE (auto-save folder cannot be created -> hidden modal) ----------
def test_reopen_check_opens_a_writable_temp_copy_of_a_read_only_delivery(tmp_path, version_dir):
    import os
    import stat
    ref = tmp_path / "ref.mov"; ref.write_bytes(b"REF")
    final = tmp_path / "FINAL"; final.mkdir()
    d = final / "d.aep"; d.write_bytes(b"AEP-BYTES")
    seen = {}

    def handler(jsx, out):
        opened = json.loads(re.search(r"var __delivered = (\".*?\");", jsx).group(1))
        seen["opened"] = opened
        seen["bytes"] = Path(opened).read_bytes()
        seen["writable_dir"] = os.access(Path(opened).parent, os.W_OK)
        return _reopen_handler()(jsx, out)

    os.chmod(d, stat.S_IRUSR); os.chmod(final, stat.S_IRUSR | stat.S_IXUSR)
    try:
        r = AE.reopen_check(d, ["c1"], {"c1": ref}, version_dir / "review", run=FakeAE(handler),
                            workdir=tmp_path / "w", read_frames=lambda p: _frames(10))
    finally:
        os.chmod(final, 0o755); os.chmod(d, 0o644)
    assert Path(seen["opened"]).resolve() != d.resolve()          # never opened in place
    assert seen["bytes"] == b"AEP-BYTES" and seen["writable_dir"]   # an exact, writable copy
    assert not Path(seen["opened"]).exists()                        # removed afterwards
    assert r["ok"] and r["opened_copy"] == seen["opened"] and r["delivered"] == str(d)


def test_compare_frames_streams_generators():
    def gen(n, bump=None):
        for i in range(n):
            f = np.zeros((4, 4, 3), np.uint16); f[0, 0, 0] = i
            if bump is not None and i == bump:
                f[1, 1, 1] = 9000
            yield f
    r = AE.compare_frames(gen(5), gen(5, bump=4), 1e-6)
    assert r["frames"] == [5, 5] and r["identical_frames"] == 4 and r["ok"] is False
    r2 = AE.compare_frames(gen(5), gen(4), 1e-6)
    assert r2["frames"] == [5, 4] and r2["ok"] is False
    assert AE.compare_frames(gen(3), gen(3), 1e-6)["ok"] is True
