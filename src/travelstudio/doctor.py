"""Non-destructive environment audit -> capability matrix."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from travelstudio.core.project import default_tools, projects_root

REQUIRED_FILTERS = ["scale", "setparams", "lut3d", "signalstats", "scdet", "loudnorm", "ebur128", "blackdetect",
                    "silencedetect", "colorspace", "tonemap"]
KNOWN_MISSING = ["zscale", "libplacebo", "drawtext"]
APPS = {
    "DaVinci Resolve": "/Applications/DaVinci Resolve/DaVinci Resolve.app",
    "Blender": "/Applications/Blender.app",
    "After Effects": "/Applications/Adobe After Effects 2025/Adobe After Effects 2025.app",
    "Photoshop": "/Applications/Adobe Photoshop 2026/Adobe Photoshop 2026.app",
    "Lightroom": "/Applications/Adobe Lightroom CC/Adobe Lightroom.app",
}
RESOLVE_API = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
RESOLVE_LIB = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"


@dataclass
class Check:
    area: str
    name: str
    status: str   # ok | warn | missing | info
    detail: str


def _out(cmd: list[str], timeout=30) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)


def parse_swap(text: str) -> tuple[float, float]:
    total = float(re.search(r"total = ([\d.]+)M", text).group(1))
    used = float(re.search(r"used = ([\d.]+)M", text).group(1))
    return total, used


def parse_filters(text: str) -> set[str]:
    names = set()
    for line in text.splitlines():
        parts = line.split()
        for i, p in enumerate(parts):
            if "->" in p and i > 0:
                names.add(parts[i - 1])
                break
    return names


def _app_version(app: str) -> str | None:
    plist = Path(app) / "Contents" / "Info.plist"
    if not plist.exists():
        return None
    try:
        with open(plist, "rb") as fh:
            return plistlib.load(fh).get("CFBundleShortVersionString", "?")
    except Exception:  # OSError, InvalidFileException, ValueError, expat errors, non-dict plist
        return "?"


def parse_resolve_output(stdout: str) -> dict | None:
    for line in reversed(stdout.strip().splitlines()):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def resolve_live() -> Check:
    env = {**os.environ, "RESOLVE_SCRIPT_API": RESOLVE_API, "RESOLVE_SCRIPT_LIB": RESOLVE_LIB,
           "PYTHONPATH": f"{RESOLVE_API}/Modules"}
    code = ("import json, DaVinciResolveScript as d; r = d.scriptapp('Resolve'); "
            "print(json.dumps({'product': r.GetProductName(), 'version': r.GetVersionString()}) if r else 'null')")
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
        info = parse_resolve_output(p.stdout or "")
        if p.returncode != 0 or info is None:
            return Check("integrations", "Resolve API (live)", "warn",
                         "no connection — open Resolve (close AE/Photoshop first) and enable external scripting: Local")
        product = str(info.get("product") or "unknown")
        studio = "Studio" in product
        return Check("integrations", "Resolve API (live)", "ok" if studio else "warn",
                     f"{product} {info.get('version')}" + ("" if studio else " — not Studio"))
    except subprocess.TimeoutExpired:
        return Check("integrations", "Resolve API (live)", "warn", "timed out; is Resolve open?")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return Check("integrations", "Resolve API (live)", "warn", f"probe failed: {exc}")


def run_doctor(live_resolve: bool = False, exiftool: str | None = None) -> list[Check]:
    c: list[Check] = []
    c.append(Check("runtime", "python", "ok" if platform.machine() == "arm64" else "warn",
                   f"{sys.version.split()[0]} {platform.machine()}"))
    ff = shutil.which("ffmpeg")
    if ff:
        _, ver = _out(["ffmpeg", "-hide_banner", "-version"])
        _, arch = _out(["file", "-L", ff])
        c.append(Check("tools", "ffmpeg", "ok", (ver.splitlines() or ["unknown"])[0] + (" (x86_64/Rosetta)" if "x86_64" in arch else "")))
        _, ftext = _out(["ffmpeg", "-hide_banner", "-filters"])
        have = parse_filters(ftext)
        missing = [f for f in REQUIRED_FILTERS if f not in have]
        c.append(Check("tools", "ffmpeg filters", "missing" if missing else "ok",
                       f"missing: {missing}" if missing else f"all {len(REQUIRED_FILTERS)} required present"))
        c.append(Check("tools", "ffmpeg absent filters", "info",
                       f"not in this build (expected): {[f for f in KNOWN_MISSING if f not in have]}"))
        _, enc = _out(["ffmpeg", "-hide_banner", "-encoders"])
        c.append(Check("tools", "encoders", "ok" if re.search(r"\blibx264\b", enc) else "missing",
                       ", ".join(e for e in ["libx264", "libx265", "hevc_videotoolbox", "prores_ks"] if re.search(rf"\b{e}\b", enc))))
    else:
        c.append(Check("tools", "ffmpeg", "missing", "not on PATH"))
    c.append(Check("tools", "ffprobe", "ok" if shutil.which("ffprobe") else "missing", shutil.which("ffprobe") or ""))
    et = exiftool or default_tools().exiftool
    rc, ver = _out([et, "-ver"])
    c.append(Check("tools", "exiftool", "ok" if rc == 0 else "missing", f"{et} {ver.strip()}" if rc == 0 else et))
    c.append(Check("tools", "sips", "ok" if shutil.which("sips") else "missing", "macOS image conversion"))
    _, mem = _out(["sysctl", "-n", "hw.memsize"])
    try:
        mem_detail = f"{int(mem.strip()) / 2**30:.0f} GB"
    except ValueError:
        mem_detail = "unknown"
    c.append(Check("hardware", "memory", "info", mem_detail))
    _, swap = _out(["sysctl", "-n", "vm.swapusage"])
    try:
        total, used = parse_swap(swap)
        c.append(Check("hardware", "swap", "warn" if total and used / total > 0.5 else "ok",
                       f"{used / 1024:.1f}/{total / 1024:.1f} GB used — close heavy apps before ML/encode stages"
                       if total and used / total > 0.5 else f"{used / 1024:.1f}/{total / 1024:.1f} GB used"))
    except AttributeError:
        c.append(Check("hardware", "swap", "info", swap.strip()))
    try:
        root = projects_root()
        probe_dir = root if root.exists() else Path.home()
        free = shutil.disk_usage(probe_dir).free / 2**30
        c.append(Check("hardware", "disk free", "ok" if free > 50 else "warn", f"{free:.0f} GB free at {probe_dir}"))
    except OSError as exc:
        c.append(Check("hardware", "disk free", "warn", f"unknown: {exc}"))
    for name, app in APPS.items():
        v = _app_version(app)
        c.append(Check("apps", name, "ok" if v else "missing", v or "not installed"))
    c.append(Check("integrations", "Resolve scripting module", "ok" if Path(RESOLVE_API, "Modules").is_dir()
                   else "missing", RESOLVE_API))
    if live_resolve:
        c.append(resolve_live())
    rc, _ = _out(["security", "find-generic-password", "-s", "gemini"])   # presence only; never print the secret
    c.append(Check("integrations", "Gemini key (Keychain 'gemini')", "ok" if rc == 0 else "missing",
                   "present" if rc == 0 else "not found"))
    c += m2_checks()
    return c


def m2_checks() -> list[Check]:
    c = []
    for mod, label in (("cv2", "opencv"), ("faster_whisper", "faster-whisper"), ("scenedetect", "pyscenedetect")):
        try:
            m = importlib.import_module(mod)
            c.append(Check("analysis", label, "ok", str(getattr(m, "__version__", "?"))))
        except Exception as exc:
            c.append(Check("analysis", label, "missing", type(exc).__name__))
    from travelstudio.core.project import YUNET_MODEL, YUNET_SHA256
    if YUNET_MODEL.exists():
        ok = hashlib.sha256(YUNET_MODEL.read_bytes()).hexdigest() == YUNET_SHA256
        c.append(Check("analysis", "yunet model", "ok" if ok else "warn", "sha256 verified" if ok else "sha256 MISMATCH"))
    else:
        c.append(Check("analysis", "yunet model", "missing", str(YUNET_MODEL)))
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Systran--faster-whisper-small"
    c.append(Check("analysis", "whisper small", "ok" if hub.exists() else "missing", str(hub)))
    return c


def format_table(checks: list[Check]) -> str:
    icon = {"ok": "✓", "warn": "!", "missing": "✗", "info": "·"}
    return "\n".join(f"{icon[k.status]} {k.area:<12} {k.name:<34} {k.detail}" for k in checks)


def to_json(checks: list[Check]) -> str:
    return json.dumps([asdict(k) for k in checks], indent=2)
