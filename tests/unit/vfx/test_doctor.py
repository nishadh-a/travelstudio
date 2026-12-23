import json
import subprocess
from types import SimpleNamespace

from travelstudio.vfx import doctor as D

METAL_JSON = {"compute_device_type": "METAL", "devices": [{"name": "Apple M4 Max (GPU - 40 cores)", "type": "METAL"},
                                                           {"name": "Apple M4 Max", "type": "CPU"}]}


class FakeRunner:
    """Canned outputs keyed by a substring of the command; records every call."""

    def __init__(self, workdir, ae="ok", ae_running=True, metal=METAL_JSON, blender_traceback=False):
        self.workdir, self.ae, self.ae_running, self.metal, self.tb = workdir, ae, ae_running, metal, blender_traceback
        self.calls = []

    def __call__(self, cmd, timeout):
        self.calls.append((list(cmd), timeout))
        j = " ".join(cmd)
        ok = lambda out, rc=0: SimpleNamespace(returncode=rc, stdout=out, stderr="")
        if "--version" in cmd and "Blender" in cmd[0]:
            return ok("Blender 5.2.3 LTS\n\tbuild date: 2026-10-01\n")
        if "--python-expr" in cmd:
            out = "Blender 5.2.3 LTS\nRead prefs...\n"
            if self.tb:
                return ok(out + "Traceback (most recent call last):\n  ...\nAttributeError: x\n", 1)
            return ok(out + D.PROBE_MARK + json.dumps(self.metal) + "\nBlender quit\n")
        if cmd[0] == "pgrep":
            return ok("4242\n" if self.ae_running else "", 0 if self.ae_running else 1)
        if cmd[0] == "osascript":
            if self.ae == "timeout":
                raise subprocess.TimeoutExpired(cmd, timeout)
            if self.ae == "ok":
                (self.workdir / D.AE_RESULT).write_text(json.dumps({"version": "25.1.0x12"}))
            return ok("")
        if "ffmpeg" in cmd[0]:
            return ok("ffmpeg version 8.0.1 Copyright (c) 2000-2025\nbuilt with clang\n")
        if j == "sysctl -n machdep.cpu.brand_string":
            return ok("Apple M4 Max\n")
        if j == "sysctl -n hw.memsize":
            return ok(str(64 * 1024 ** 3) + "\n")
        if j == "sysctl -n hw.ncpu":
            return ok("16\n")
        raise AssertionError(f"unexpected command {cmd}")


class FakeResolve:
    def GetProductName(self): return "DaVinci Resolve Studio"
    def GetVersionString(self): return "21.1.1.6"
    def GetProjectManager(self):
        return SimpleNamespace(GetCurrentProject=lambda: SimpleNamespace(GetName=lambda: "Untitled Project 3"))


def _doc(tmp_path, runner, connect=lambda: FakeResolve()):
    return D.doctor(run=runner, resolve_connect=connect, workdir=tmp_path, ae_plist_version=lambda: "25.1",
                    disk_path=tmp_path)


def test_doctor_structure(tmp_path):
    r = _doc(tmp_path, FakeRunner(tmp_path))
    assert set(r) == {"blender", "aftereffects", "resolve", "ffmpeg", "hardware"}
    assert r["blender"] == {"ok": True, "version": "Blender 5.2.3 LTS", "metal": True,
                            "devices": METAL_JSON["devices"], "compute_device_type": "METAL"}
    assert r["aftereffects"]["ok"] and r["aftereffects"]["reachable"] is True
    assert r["aftereffects"]["version"] == "25.1" and r["aftereffects"]["scripting_version"] == "25.1.0x12"
    assert r["resolve"] == {"ok": True, "reachable": True, "product": "DaVinci Resolve Studio",
                            "version": "21.1.1.6", "current_project": "Untitled Project 3"}
    assert r["ffmpeg"] == {"ok": True, "version": "ffmpeg version 8.0.1 Copyright (c) 2000-2025"}
    hw = r["hardware"]
    assert hw["ok"] and hw["cpu"] == "Apple M4 Max" and hw["memory_gb"] == 64.0 and hw["free_disk_gb"] > 0
    json.dumps(r)                                                # the report is JSON-serialisable


def test_blender_probe_is_factory_startup_metal_and_fails_on_exception(tmp_path):
    fr = FakeRunner(tmp_path)
    _doc(tmp_path, fr)
    probe = next(c for c, _ in fr.calls if "--python-expr" in c)
    assert probe.index("-b") < probe.index("--python-expr") and "--factory-startup" in probe
    assert "--python-exit-code" in probe                          # a raising script must not exit 0
    expr = probe[probe.index("--python-expr") + 1]
    assert "METAL" in expr and D.PROBE_MARK.strip() in expr
    compile(expr, "<blender-probe>", "exec")                       # the inline script is valid Python
    r = _doc(tmp_path, FakeRunner(tmp_path, blender_traceback=True))["blender"]
    assert r["ok"] is False and r["metal"] is False and "Traceback" in r["error"]


def test_blender_cpu_only_is_not_metal(tmp_path):
    cpu = {"compute_device_type": "METAL", "devices": [{"name": "Apple M4 Max", "type": "CPU"}]}
    r = _doc(tmp_path, FakeRunner(tmp_path, metal=cpu))["blender"]
    assert r["metal"] is False and r["ok"] is False               # CPU-only is recorded, never accepted as ok


def test_ae_timeout_is_blocked(tmp_path):
    r = _doc(tmp_path, FakeRunner(tmp_path, ae="timeout"))["aftereffects"]
    assert r["reachable"] is False and r["state"] == "blocked"
    assert r["version"] == "25.1"                                 # plist version still reported


def test_ae_no_result_file_is_not_reachable(tmp_path):
    r = _doc(tmp_path, FakeRunner(tmp_path, ae="silent"))["aftereffects"]
    assert r["reachable"] is False and r["state"] == "no_result"


def test_ae_not_running_is_never_launched(tmp_path):
    fr = FakeRunner(tmp_path, ae_running=False)
    r = _doc(tmp_path, fr)["aftereffects"]
    assert r["reachable"] is False and r["state"] == "not_running"
    assert not any(c[0] == "osascript" for c, _ in fr.calls)    # `tell application` would launch AE


def test_ae_uses_override_and_timeout(tmp_path):
    fr = FakeRunner(tmp_path)
    _doc(tmp_path, fr)
    cmd, timeout = next((c, t) for c, t in fr.calls if c[0] == "osascript")
    assert "DoScriptFile" in " ".join(cmd) and "with override" in " ".join(cmd) and timeout == D.AE_TIMEOUT_S == 30


def test_resolve_unreachable_never_raises(tmp_path):
    def boom():
        raise RuntimeError("Resolve not reachable: timed out")
    r = _doc(tmp_path, FakeRunner(tmp_path), connect=boom)["resolve"]
    assert r["ok"] is False and r["reachable"] is False and "timed out" in r["error"]


def test_runner_errors_never_raise(tmp_path):
    def dead(cmd, timeout):
        raise OSError("no such file")
    r = D.doctor(run=dead, resolve_connect=lambda: FakeResolve(), workdir=tmp_path, ae_plist_version=lambda: None,
                 disk_path=tmp_path)
    assert r["blender"]["ok"] is False and r["ffmpeg"]["ok"] is False
    assert r["aftereffects"]["ok"] is False and r["aftereffects"]["version"] is None
    assert r["hardware"]["ok"] is False


def test_default_runner_raises_timeout_so_probes_can_tell_blocked():
    import pytest
    with pytest.raises(subprocess.TimeoutExpired):
        D.default_run(["sleep", "5"], 0.2)
    assert D.default_run(["echo", "hi"], 5).stdout == "hi\n"


# --- review finding 12: AppleScript literal + osascript return code -------------------------------------------
def test_ae_probe_uses_applescript_escaping_for_the_script_path(tmp_path):
    from travelstudio.vfx.aftereffects import as_str
    wd = tmp_path / 'ü "q" \\ dir'
    wd.mkdir()
    fr = FakeRunner(wd)
    _doc(wd, fr)
    cmd = next(c for c, _ in fr.calls if c[0] == "osascript")
    assert f"DoScriptFile {as_str(wd / 'vfx_doctor_ae_probe.jsx')} with override" in " ".join(cmd)
    assert "\\u00fc" not in " ".join(cmd)                       # JSON escapes are not AppleScript


def test_ae_probe_nonzero_osascript_exit_is_not_ok(tmp_path):
    class Failing(FakeRunner):
        def __call__(self, cmd, timeout):
            r = super().__call__(cmd, timeout)
            if cmd[0] == "osascript":
                return SimpleNamespace(returncode=1, stdout="", stderr="execution error: -1712")
            return r
    r = _doc(tmp_path, Failing(tmp_path))["aftereffects"]      # a result file exists, but osascript failed
    assert r["ok"] is False and r["reachable"] is False and r["state"] == "error" and "-1712" in r["error"]
