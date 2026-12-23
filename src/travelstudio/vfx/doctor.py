"""VFX capability doctor: the E0 capability matrix (app versions, Metal device, AE/Resolve reachability).

Every external call goes through an injected `run(cmd, timeout)` (returns an object with returncode/stdout/stderr;
may raise `subprocess.TimeoutExpired` or `OSError`) so unit tests are deterministic. `doctor()` never raises: each
probe returns `{"ok": bool, ...}`. Probes are read-only: After Effects is only scripted when it is ALREADY running
(`tell application` would launch it), and Resolve is only asked for its version and current project name.
"""
from __future__ import annotations

import json
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
AE_APP = "/Applications/Adobe After Effects 2025/Adobe After Effects 2025.app"
AE_NAME = "Adobe After Effects 2025"
AE_TIMEOUT_S = 30
AE_RESULT = "vfx_doctor_ae_result.json"
PROBE_MARK = "VFXPROBE "

# Runs inside Blender (factory startup): select Metal, list the devices Cycles sees, print one JSON line.
BLENDER_PROBE_EXPR = (
    "import bpy, json\n"
    "p = bpy.context.preferences.addons['cycles'].preferences\n"
    "p.compute_device_type = 'METAL'\n"
    "p.refresh_devices()\n"
    "print('" + PROBE_MARK + "' + json.dumps({'compute_device_type': p.compute_device_type, "
    "'devices': [{'name': d.name, 'type': d.type} for d in p.devices]}))\n"
)

Run = Callable[[list, float], object]


def as_str(s) -> str:
    """An AppleScript string literal. Control characters are refused (a path never needs them)."""
    s = str(s)
    if any(ord(c) < 32 for c in s):
        raise ValueError(f"control character in {s!r}")
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def default_run(cmd: list, timeout: float):
    """subprocess.run with captured text output; `TimeoutExpired` propagates (the AE probe maps it to `blocked`)."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _first_line(text: str) -> str:
    return next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")


def _safe(fn: Callable[[], dict], **fallback) -> dict:
    try:
        return fn()
    except Exception as exc:  # a probe must never take the doctor down
        return {"ok": False, **fallback, "error": f"{type(exc).__name__}: {exc}"}


def probe_blender(run: Run) -> dict:
    def go() -> dict:
        v = run([BLENDER, "--version"], 60)
        version = _first_line(v.stdout)
        p = run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", BLENDER_PROBE_EXPR], 180)
        log = (p.stdout or "") + (p.stderr or "")
        if "Traceback" in log or p.returncode != 0:  # blender -b can exit 0 after a raising script: check the log too
            return {"ok": False, "version": version, "metal": False, "error": log[-800:]}
        line = next((ln for ln in log.splitlines() if ln.startswith(PROBE_MARK)), None)
        if line is None:
            return {"ok": False, "version": version, "metal": False, "error": "no probe line in Blender output"}
        info = json.loads(line[len(PROBE_MARK):])
        devices = info.get("devices", [])
        metal = info.get("compute_device_type") == "METAL" and any(d.get("type") == "METAL" for d in devices)
        return {"ok": bool(version) and metal, "version": version, "metal": metal, "devices": devices,
                "compute_device_type": info.get("compute_device_type")}
    return _safe(go, version=None, metal=False)


def _ae_plist_version() -> Optional[str]:
    plist = Path(AE_APP) / "Contents" / "Info.plist"
    if not plist.exists():
        return None
    with open(plist, "rb") as fh:
        return plistlib.load(fh).get("CFBundleShortVersionString")


def probe_aftereffects(run: Run, workdir: Path, plist_version: Callable[[], Optional[str]]) -> dict:
    try:
        version = plist_version()
    except Exception:
        version = None
    base = {"version": version}

    def go() -> dict:
        pg = run(["pgrep", "-f", f"{AE_NAME}.app/Contents/MacOS/"], 10)
        if pg.returncode == 1:
            return {"ok": False, **base, "reachable": False, "state": "not_running"}
        if pg.returncode != 0:
            return {"ok": False, **base, "reachable": False, "state": "unknown", "error": f"pgrep rc {pg.returncode}"}
        result = Path(workdir) / AE_RESULT
        result.unlink(missing_ok=True)
        jsx = Path(workdir) / "vfx_doctor_ae_probe.jsx"
        jsx.write_text(
            f"var f = new File({json.dumps(str(result))}); f.encoding = 'UTF-8'; f.open('w');\n"
            "f.write('{\"version\": \"' + app.version + '\"}'); f.close();\n")
        script = f'tell application "{AE_NAME}" to DoScriptFile {as_str(jsx)} with override'
        try:
            osa = run(["osascript", "-e", script], AE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, **base, "reachable": False, "state": "blocked"}  # a modal dialog is up
        if osa.returncode != 0:
            return {"ok": False, **base, "reachable": False, "state": "error",
                    "error": f"osascript exit {osa.returncode}: {(osa.stderr or '').strip()[-300:]}"}
        if not result.exists():
            return {"ok": False, **base, "reachable": False, "state": "no_result"}
        sv = json.loads(result.read_text()).get("version")
        return {"ok": True, **base, "reachable": True, "state": "ok", "scripting_version": sv}
    return _safe(go, **base, reachable=False, state="error")


def probe_resolve(connect: Callable[[], object]) -> dict:
    def go() -> dict:
        r = connect()
        pm = r.GetProjectManager()
        cur = pm.GetCurrentProject() if pm else None
        return {"ok": True, "reachable": True, "product": r.GetProductName(), "version": r.GetVersionString(),
                "current_project": cur.GetName() if cur else None}
    return _safe(go, reachable=False)


def probe_ffmpeg(run: Run) -> dict:
    def go() -> dict:
        p = run(["ffmpeg", "-hide_banner", "-version"], 30)
        line = _first_line(p.stdout)
        return {"ok": p.returncode == 0 and line.startswith("ffmpeg version"), "version": line}
    return _safe(go, version=None)


def probe_hardware(run: Run, disk_path: Path) -> dict:
    def go() -> dict:
        cpu = _first_line(run(["sysctl", "-n", "machdep.cpu.brand_string"], 10).stdout)
        mem = int(_first_line(run(["sysctl", "-n", "hw.memsize"], 10).stdout))
        ncpu = int(_first_line(run(["sysctl", "-n", "hw.ncpu"], 10).stdout))
        free = shutil.disk_usage(disk_path).free
        return {"ok": True, "cpu": cpu, "cores": ncpu, "memory_gb": round(mem / 1024 ** 3, 1),
                "free_disk_gb": round(free / 1024 ** 3, 1), "disk_path": str(disk_path)}
    return _safe(go)


def _resolve_connect():
    from travelstudio.interchange.resolve import connect   # lazy: heavy import, and only when the probe runs
    return connect()


def doctor(run: Run = default_run, resolve_connect: Callable[[], object] = _resolve_connect,
           workdir: Optional[Path] = None, ae_plist_version: Callable[[], Optional[str]] = _ae_plist_version,
           disk_path: Optional[Path] = None) -> dict:
    """The E0 capability matrix. Never raises."""
    if disk_path is None:
        disk_path = Path.home()
    if workdir is None:
        with tempfile.TemporaryDirectory(prefix="vfx_doctor_") as td:
            return doctor(run, resolve_connect, Path(td), ae_plist_version, disk_path)
    return {
        "blender": probe_blender(run),
        "aftereffects": probe_aftereffects(run, workdir, ae_plist_version),
        "resolve": probe_resolve(resolve_connect),
        "ffmpeg": probe_ffmpeg(run),
        "hardware": probe_hardware(run, disk_path),
    }
