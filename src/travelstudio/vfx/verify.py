"""Package verification on the DELIVERED copy (E1 T15).

`verify_package(pkg_dir, spec)`; the spec is `pkg_dir/package.json` unless given:
    originals:    [{path, sha256}]                       source files, hashed read-only (sha256 may be "sha256:<hex>",
                                                         i.e. the catalog asset_id)
    required:     [relpath]                              must exist in the package
    blender:      [{blend, frames, reference_dir, tolerance_db}]
    aftereffects: [{aep, comps, references: {comp: path}, allowed_missing: [footage names],
                   template_re: output-module template regex (default ProRes 422 HQ; match the reference)}]
    resolve:      [{drp, timeline, reference, section: [in, out], allowed_offline: [clip names],
                    audio_unchecked: reason (sound not compared; recorded)}]
    outputs:      [{path, w, h, fps, frames, audio: true, allow_black: false, allow_frozen: false}]
Project files (blend/aep/drp) must resolve INSIDE the package: a working copy elsewhere is not the delivered copy.
References may live outside (approved dependencies). Relative paths resolve against the package.

Each reproduction is classified `bit_identical`, `within_tolerance` or `failed`. An app that is not available is
`skipped: <app> not running`, and a skipped check is NEVER ok. Nothing is written into the package: VERIFY.json and
VERIFY.md go to `out_dir` (default `vfx_root()/verify/<pkg>_<stamp>`). An empty spec verifies nothing: not ok.
"""
from __future__ import annotations

import json
import subprocess
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

from travelstudio.vfx import mediaqa, protect
from travelstudio.vfx.manifest import sha256_file
from travelstudio.vfx.paths import vfx_root

APPS = ("blender", "aftereffects", "resolve")
PROJECT_KEY = {"blender": "blend", "aftereffects": "aep", "resolve": "drp"}
STATUSES = ("bit_identical", "within_tolerance", "failed", "skipped")
DECODE_W = 64


# --- availability and default runners (real apps; unit tests inject fakes) -------------------------------------
def default_available(app: str) -> Optional[str]:
    """None when the app can be used, else the reason (`<app> not running` / `not installed`)."""
    try:
        if app == "blender":
            from travelstudio.vfx.blender import BLENDER
            return None if Path(BLENDER).exists() else "blender not installed"
        if app == "aftereffects":
            from travelstudio.vfx.doctor import AE_NAME
            pg = subprocess.run(["pgrep", "-f", f"{AE_NAME}.app/Contents/MacOS/"], capture_output=True, timeout=10)
            return None if pg.returncode == 0 else "aftereffects not running"
        if app == "resolve":
            pg = subprocess.run(["pgrep", "-x", "Resolve"], capture_output=True, timeout=10)
            return None if pg.returncode == 0 else "resolve not running"
    except Exception as exc:
        return f"{app} availability unknown ({type(exc).__name__})"
    return f"unknown app {app}"


def _run_blender(entry: dict, pkg: Path, work: Path) -> dict:
    from travelstudio.vfx import blender
    return blender.reproduce(entry["_project"], entry["frames"], _ref(pkg, entry["reference_dir"]),
                             tolerance_db=float(entry.get("tolerance_db", 60.0)), workdir=work)


def _run_ae(entry: dict, pkg: Path, work: Path) -> dict:
    from travelstudio.vfx import aftereffects
    refs = {c: _ref(pkg, p) for c, p in entry["references"].items()}
    kw = {"template_re": entry["template_re"]} if entry.get("template_re") else {}   # match the reference's codec
    return aftereffects.reopen_check(entry["_project"], list(entry["comps"]), refs, work / "ae", **kw)


def _run_resolve(entry: dict, pkg: Path, work: Path) -> dict:
    from travelstudio.interchange.resolve import connect
    from travelstudio.vfx import resolve_vfx
    pm = connect().GetProjectManager()
    sec = tuple(entry["section"]) if entry.get("section") else None
    return resolve_vfx.verify_drp(pm, entry["_project"], entry["timeline"], _ref(pkg, entry["reference"]), sec,
                                  out_dir=work / "resolve", allowed_offline=entry.get("allowed_offline") or (),
                                  audio_unchecked=entry.get("audio_unchecked"))


DEFAULT_RUNNERS = {"blender": _run_blender, "aftereffects": _run_ae, "resolve": _run_resolve}


# --- classification -------------------------------------------------------------------------------------------
def classify_blender(r: dict) -> str:
    if not r.get("ok") or r.get("failed"):
        return "failed"
    if not r.get("bit_identical") and not r.get("within_tolerance"):
        return "failed"
    return "within_tolerance" if r.get("within_tolerance") else "bit_identical"


def classify_ae(r: dict, allowed_missing=()) -> str:
    comps = r.get("comps") or {}
    if not comps or not all(c.get("ok") for c in comps.values()):
        return "failed"
    if not set(r.get("missing") or []) <= set(allowed_missing or []):
        return "failed"
    if r.get("previous") is not None and r.get("reopened") != r.get("previous"):
        return "failed"
    total = sum((c.get("frames") or [0, 0])[1] for c in comps.values())
    ident = sum(c.get("identical_frames", 0) for c in comps.values())
    return "bit_identical" if total and ident == total else "within_tolerance"


def classify_resolve(r: dict) -> str:
    if not r.get("ok"):
        return "failed"
    if (r.get("min_psnr") or 0) >= mediaqa.PSNR_CAP and r.get("max_abs_diff") == 0:
        return "bit_identical"
    return "within_tolerance"


CLASSIFY = {"blender": lambda r, e: classify_blender(r),
            "aftereffects": lambda r, e: classify_ae(r, e.get("allowed_missing", [])),
            "resolve": lambda r, e: classify_resolve(r)}


# --- helpers --------------------------------------------------------------------------------------------------
def _ref(pkg: Path, p) -> Path:
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else (pkg / p)


def _inside(pkg: Path, p) -> Optional[Path]:
    q = _ref(pkg, p).resolve()
    return q if q == pkg or pkg in q.parents else None


def _hex(h: str) -> str:
    return h.split(":", 1)[1] if h.startswith("sha256:") else h


def _check_originals(entries: list) -> dict:
    mism, missing = [], []
    for e in entries:
        p = Path(e["path"]).expanduser()
        if not p.is_file():
            missing.append(str(p))
        elif sha256_file(p) != _hex(e["sha256"]):            # opened read-only ("rb"); never touched otherwise
            mism.append(str(p))
    return {"ok": not mism and not missing, "checked": len(entries), "mismatched": mism, "missing": missing}


def _decode(path: Path, p: dict):
    w = DECODE_W
    h = max(2, int(round(w * p["height"] / p["width"] / 2)) * 2)
    return mediaqa.frames_rgb(path, w, h)


def _check_output(pkg: Path, e: dict, probe: Callable, decode: Callable) -> dict:
    path = _ref(pkg, e["path"])
    problems = []
    if not path.is_file():
        return {"path": str(path), "ok": False, "problems": ["missing"]}
    try:
        p = probe(path)
    except Exception as exc:
        return {"path": str(path), "ok": False, "problems": [f"probe failed: {exc}"]}
    if "w" in e and "h" in e and (p["width"], p["height"]) != (e["w"], e["h"]):
        problems.append(f"size {p['width']}x{p['height']} != {e['w']}x{e['h']}")
    fps = None
    if p.get("fps"):
        fps = Fraction(str(p["fps"]))
    if "fps" in e and fps != Fraction(str(e["fps"])):
        problems.append(f"fps {p.get('fps')} != {e['fps']}")
    if "frames" in e and p.get("frames") != e["frames"]:
        problems.append(f"frames {p.get('frames')} != {e['frames']}")
    if e.get("audio", True):
        if p.get("audio_s") is None:
            problems.append("audio missing")
        elif p.get("video_s") is None or abs(p["audio_s"] - p["video_s"]) > (1 / float(fps or 30)) + 1e-6:
            problems.append(f"audio {p['audio_s']} s vs video {p.get('video_s')} s (> 1 frame)")
    if mediaqa.location_tags(p):
        problems.append("location tags present")
    try:
        arr = decode(path, p)
        black = mediaqa.black_frames(arr)
        frozen = mediaqa.frozen_frames(arr) if len(arr) > 1 else []
        if black and not e.get("allow_black"):
            problems.append(f"black frames {black[:20]}")
        if frozen and not e.get("allow_frozen"):
            problems.append(f"frozen frames {frozen[:20]}")
    except Exception as exc:
        problems.append(f"decode failed: {exc}")
        black = frozen = None
    return {"path": str(path), "ok": not problems, "problems": problems, "probe": {k: p.get(k) for k in (
        "width", "height", "fps", "frames", "video_s", "audio_s")}}


def _run_app(app: str, i: int, e: dict, pkg: Path, work: Path, runners: dict, available: Callable) -> dict:
    ident = f"{app}[{i}]"
    proj = e.get(PROJECT_KEY[app])
    inside = _inside(pkg, proj) if proj else None
    if inside is None:
        return {"id": ident, "status": "failed", "error": f"{proj!r} is not inside the delivered copy {pkg}"}
    if not inside.is_file():
        return {"id": ident, "status": "failed", "error": f"{inside} missing from the delivered copy"}
    why = available(app)
    if why:
        return {"id": ident, "status": "skipped", "reason": f"skipped: {why}"}
    try:
        r = runners[app]({**e, "_project": inside}, pkg, work / ident.replace("[", "_").replace("]", ""))
    except Exception as exc:
        return {"id": ident, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=3)}
    return {"id": ident, "status": CLASSIFY[app](r, e), "result": r}


def _md(res: dict) -> str:
    L = [f"# VERIFY: {res['package']}", "", f"**ok: {res['ok']}**", ""]
    if res["sums"] is not None:
        s = res["sums"]
        L.append(f"- SHA256SUMS: {'ok' if s['ok'] else 'FAILED'} (mismatched {s['mismatched']}, missing "
                 f"{s['missing']}, extra {s['extra']})")
    if res["originals"] is not None:
        o = res["originals"]
        L.append(f"- originals: {o['checked']} checked; mismatched {o['mismatched']}; missing {o['missing']}")
    if res["required"] is not None:
        L.append(f"- required files: missing {res['required']['missing'] or 'none'}")
    L += ["", "| check | status | detail |", "|---|---|---|"]
    for app in APPS:
        for e in res["apps"].get(app, []):
            detail = e.get("reason") or e.get("error") or ""
            r = e.get("result") or {}
            if app == "blender" and r:
                detail = f"per-frame dB {r.get('per_frame_db')}, tolerance {r.get('tolerance_db')}"
            elif app == "aftereffects" and r:
                detail = f"missing {r.get('missing')}; identical {r.get('identical_frames')}/{r.get('frames')}"
            elif app == "resolve" and r:
                detail = (f"offline {r.get('offline')} (allowed {r.get('offline_allowed') or []}); "
                          f"min PSNR {r.get('min_psnr')}; max abs diff {r.get('max_abs_diff')}"
                          + (f"; SOUND NOT COMPARED: {r['audio_unchecked']}" if r.get("audio_unchecked") else ""))
            L.append(f"| {e['id']} | {e['status']} | {detail} |")
    for o in res["outputs"]:
        L.append(f"| output {Path(o['path']).name} | {'ok' if o['ok'] else 'failed'} | {'; '.join(o['problems'])} |")
    if res["skipped"]:
        L += ["", "Skipped checks are NOT ok: " + "; ".join(res["skipped"])]
    return "\n".join(L) + "\n"


def verify_package(pkg_dir: Path, spec: Optional[dict] = None, *, runners: Optional[dict] = None,
                   available: Callable[[str], Optional[str]] = default_available, probe: Callable = mediaqa.probe,
                   decode: Callable = _decode, out_dir: Optional[Path] = None) -> dict:
    pkg = Path(pkg_dir).expanduser().resolve()
    if not pkg.is_dir():
        raise FileNotFoundError(pkg)
    if spec is None:
        spec = json.loads((pkg / "package.json").read_text())
    runners = {**DEFAULT_RUNNERS, **(runners if runners is not None else {})}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(out_dir) if out_dir is not None else vfx_root() / "verify" / f"{pkg.name}_{stamp}"
    outr = out.expanduser().resolve()
    if outr == pkg or pkg in outr.parents:
        raise PermissionError(f"{out} is inside the delivered package: verification never writes into it")
    if protect.is_protected(outr):
        raise PermissionError(f"{out} is protected")
    if (outr / "VERIFY.json").exists():
        raise FileExistsError(f"{out} already holds a verification: use a fresh directory")
    work = outr / "work"
    res: dict = {"package": str(pkg), "created": datetime.now(timezone.utc).isoformat(), "spec": spec,
                 "sums": protect.check_frozen(pkg) if (pkg / protect.SUMS).is_file() else None,
                 "originals": _check_originals(spec["originals"]) if spec.get("originals") else None,
                 "required": None, "apps": {}, "outputs": []}
    if spec.get("required"):
        res["required"] = {"missing": [r for r in spec["required"] if not _ref(pkg, r).exists()]}
    for app in APPS:
        for i, e in enumerate(spec.get(app) or []):
            res["apps"].setdefault(app, []).append(_run_app(app, i, e, pkg, work, runners, available))
    res["outputs"] = [_check_output(pkg, e, probe, decode) for e in spec.get("outputs") or []]
    entries = [e for v in res["apps"].values() for e in v]
    res["classification"] = {s: [e["id"] for e in entries if e["status"] == s] for s in STATUSES}
    res["skipped"] = [f"{e['id']}: {e['reason']}" for e in entries if e["status"] == "skipped"]
    checks = [res["sums"], res["originals"], res["required"], *entries, *res["outputs"]]
    res["ok"] = bool(any(c is not None for c in checks)) and all([
        res["sums"] is None or res["sums"]["ok"],
        res["originals"] is None or res["originals"]["ok"],
        res["required"] is None or not res["required"]["missing"],
        all(e["status"] in ("bit_identical", "within_tolerance") for e in entries),
        all(o["ok"] for o in res["outputs"]),
    ])
    outr.mkdir(parents=True, exist_ok=True)
    (outr / "VERIFY.json").write_text(json.dumps(res, indent=1, default=str))
    (outr / "VERIFY.md").write_text(_md(res))
    res["out_dir"] = str(outr)
    return res
