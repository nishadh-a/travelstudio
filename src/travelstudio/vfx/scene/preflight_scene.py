"""E2-C: measured camera evidence for /vfx-preflight, from VALIDATED scene artifacts only.

For a candidate range the camera is analysed (camera_cv through the content-addressed cache, so a repeat preflight is
a cache hit) on the windows a transition actually uses: the whole range when it is short, otherwise a HEAD window
(where the shot is entered, side B) and a TAIL window (where it is left, side A). Every number reported comes from an
artifact that passed cache validation; anything that could not be measured is reported as such, never guessed.

Output per window: motion characteristics (from trajectory rows with valid status only), tracking confidence,
trajectory validity (failed frames / segments), independent scene motion, untrackable (flat) area, camera model and
3D-solve feasibility, CURRENT calibration status (re-resolved, never the artifact snapshot) and geometric warnings.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import producers as P
from travelstudio.vfx.scene import trajectory as TRAJ
from travelstudio.vfx.scene.artifacts import SceneCache
from travelstudio.vfx.scene.source import SourceError, probe

WHOLE_MAX_FRAMES = 360          # analyse the whole range up to 12 s at 29.97
WINDOW_FRAMES = 150             # otherwise head + tail windows of 5 s
EDGE_FRAMES = 15                # speed at the join: mean over the last/first 15 valid frames
MISMATCH_PX = 2.0               # px/frame at full resolution


def _valid(rows):
    return [r for r in rows if r.status in ("measured", "measured_near_zero")]


def motion_summary(rows: list, rotation_only: bool = True) -> dict:
    """Content motion from valid rows. The "camera pans/tilts" reading is only given when the camera model is
    rotation-only; with parallax / unknown, the camera may translate and the 2D numbers describe the dominant plane."""
    v = _valid(rows)
    if not v:
        return {"measured_frames": 0, "dominant": "unknown (no valid frames)"}
    sx = sum(r.dx_px for r in v); sy = sum(r.dy_px for r in v); sr = sum(r.rot_deg for r in v)
    ss = math.prod(r.scale for r in v); n = len(v)
    speed = sum(math.hypot(r.dx_px, r.dy_px) for r in v) / n
    parts = []
    cam = (lambda a, b: f" (camera {a if sx < 0 else b})") if rotation_only else (lambda a, b: "")
    camy = (lambda a, b: f" (camera {a if sy < 0 else b})") if rotation_only else (lambda a, b: "")
    if abs(sx) / n > 0.3: parts.append("content moves " + ("left" if sx < 0 else "right") + cam("pans right", "pans left"))
    if abs(sy) / n > 0.3: parts.append("content moves " + ("up" if sy < 0 else "down") + camy("tilts down", "tilts up"))
    if abs(math.log(ss)) / n > 5e-4: parts.append("zoom/push " + ("in" if ss > 1 else "out"))
    if abs(sr) / n > 0.02: parts.append(f"roll {sr:+.1f} deg")
    return {"measured_frames": n, "sum_dx_px": round(sx, 1), "sum_dy_px": round(sy, 1), "sum_rot_deg": round(sr, 3),
            "scale_total": round(ss, 4), "mean_speed_px_per_frame": round(speed, 2),
            "dominant": ("; ".join(parts) or "near-static (< 0.3 px/frame)") + (
                "" if rotation_only else " [camera model is NOT rotation-only: it may translate; 2D numbers describe the dominant plane]"),
            "note": "sums over valid frames only; failed frames are excluded, not counted as zero"}


def edge_speed(rows: list, end: str) -> Optional[dict]:
    """Mean velocity over the EDGE_FRAMES frames AT the cut: they must be contiguous, valid, in one segment and end
    at the range's last frame (tail) / start right after its first (head); otherwise None (not measurable at the join)."""
    w = rows[-EDGE_FRAMES:] if end == "tail" else rows[1:EDGE_FRAMES + 1]
    if len(w) < EDGE_FRAMES or any(r.status not in ("measured", "measured_near_zero") for r in w) or len({r.segment for r in w}) > 1:
        return None
    n = len(w)
    return {"frames": [w[0].source_frame, w[-1].source_frame], "vx": round(sum(r.dx_px for r in w) / n, 2),
            "vy": round(sum(r.dy_px for r in w) / n, 2)}


def warnings(art, rows, cal: dict, src) -> list[str]:
    a = art.uncertainty.get("assessment", {}); out = []
    sf = a.get("solve_feasibility", "")
    if "NOT supported" in sf:
        out.append("no measurable parallax: a 3D camera solve is not supported - use 2D/nodal tracking; CG cannot be "
                   "placed with depth-correct parallax")
    elif sf.startswith("unknown"):
        out.append("3D solve feasibility inconclusive (non-rigid/flat regions dominate)")
    elif "POSSIBLE" in sf:
        out.append("parallax present: a 3D solve is possible but needs a solver run and validation (not metric)")
    if cal.get("status") != "calibrated":
        extra = " (an UNVALIDATED_SINGLE_CLIP estimate exists for diagnostics only)" if cal.get("unvalidated_single_clip") else ""
        out.append(f"lens calibration {cal.get('status', 'unknown')}{extra}: field of view, angles and metric moves are "
                   "unavailable; motion is in pixels")
    im = art.uncertainty.get("independent_motion_frac_median")
    if im is not None and im > 0.08:
        out.append(f"independent scene motion on {im:.0%} of textured pixels: mask movers before tracking or projecting")
    fl = art.uncertainty.get("flat_frac_median")
    if fl is not None and fl > 0.5:
        out.append(f"{fl:.0%} of the frame is untrackable (flat sky/water/haze): tracks concentrate on the remainder")
    ts = TRAJ.summary(rows)
    if ts["by_status"].get("failed"):
        out.append(f"{ts['by_status']['failed']} frame(s) failed tracking ({ts['segments']} segments): no keyframes "
                   f"across them without explicit interpolation (first: {ts['failed_frames'][:5]})")
    mf = art.uncertainty.get("model_fit") or {}
    if mf and not mf.get("similarity_adequate", True) and mf.get("similarity_pin_err_px_median") is not None:
        out.append(f"perspective/keystone motion: a 2D similarity track has pin error {mf.get('similarity_pin_err_px_median')} px vs "
                   f"{mf.get('homography_pin_err_px_median')} px (homography) over {mf.get('span_frames')} frames; "
                   "pin elements with the anchored homography (corner pin)")
    rec = (mf or {}).get("recommended_pin_model") or {}
    if rec.get("model") == "none":
        out.append(f"NO reliable pin model for this shot - {rec.get('reason')}")
    cm = (mf or {}).get("continuity") or {}
    pick = cm.get(rec.get("model")) if rec.get("model") in ("similarity", "homography") else None
    if pick and pick.get("jump_frames"):
        out.append(f"{len(pick['jump_frames'])} tracking jump(s) > 2 px in the recommended {rec['model']} path (frames "
                   f"{pick['jump_frames'][:6]}); worst {pick['step_vs_perstep_px_max']} px; {pick['anchor_switches']} reference switches")
    if mf.get("support_hull_frame_frac") is not None and mf["support_hull_frame_frac"] < 0.5:
        out.append(f"tracked support covers only {mf['support_hull_frame_frac']:.0%} of the frame: pins outside it are extrapolated")
    d = (art.uncertainty.get("drift_px_per_30f") or {}).get("median")
    if d is not None and d > 3.0:
        out.append(f"2D model drifts {d:.1f} px / 30 frames: a single homography does not describe the whole frame")
    if src.vfr:
        out.append("variable frame rate source: conform before compositing")
    if src.transfer and src.transfer not in ("bt709", "unknown", None):
        out.append(f"transfer {src.transfer}: tone-map before analysis-matched compositing")
    return out


def analyse_window(path: Path, first: int, count: int, *, cache: SceneCache, params: CAM.Params) -> dict:
    art, hit = P.produce_camera(path, first, count, params=params, cache=cache)
    d = cache.entry_dir("camera", art.key)
    ver = cache.verify(d, full=False)                  # read-only re-check of what we are about to cite
    if not ver["ok"]:
        return {"range": [first, count], "status": "not_assessed", "reason": f"artifact failed verification: {ver['error']}"}
    rows = TRAJ.read(d / "trajectory.csv")
    cur = P.current_camera_meta(art)
    cal = cur["current"]["calibration"]
    src = art.source
    a = art.uncertainty.get("assessment", {})
    return {"range": [first, count, src.timebase], "status": "assessed", "artifact": art.key, "cache_hit": hit,
            "verified": True, "analyzer": f"{art.analyzer.name}@{art.analyzer.version}",
            "motion": motion_summary(rows, rotation_only="NOT supported" in (a.get("solve_feasibility") or "")),
            "edge": {"head": edge_speed(rows, "head"), "tail": edge_speed(rows, "tail")},
            "tracking_confidence": art.confidence, "trackable": a.get("trackable"),
            "model_fit": art.uncertainty.get("model_fit"),
            "pin_model": ((art.uncertainty.get("model_fit") or {}).get("recommended_pin_model") or {}).get("model"),
            "continuity": {k: {x: v.get(x) for x in ("anchor_switches", "step_vs_perstep_px_max", "jump_frames")}
                           for k, v in ((art.uncertainty.get("model_fit") or {}).get("continuity") or {}).items()},
            "trajectory": TRAJ.summary(rows),
            "independent_motion": {"median": art.uncertainty.get("independent_motion_frac_median")},
            "untrackable": {"flat_frac_median": art.uncertainty.get("flat_frac_median")},
            "camera_model": a.get("camera_model"), "solve_feasibility": a.get("solve_feasibility"),
            "calibration": cal, "recording_mode": cur["current"]["recording_mode"],
            "metadata_drift_since_analysis": cur["drifted"], "flags": a.get("flags", []),
            "geometric_warnings": warnings(art, rows, cal, src)}


def camera_evidence(path: str, first: int, out_excl: int, *, cache: Optional[SceneCache] = None,
                    params: CAM.Params = CAM.Params()) -> dict:
    cache = cache or SceneCache()
    try:
        src = probe(Path(path))
    except SourceError as exc:
        return {"status": "not_assessed", "reason": f"source unavailable: {exc}"}
    count = min(out_excl, src.frames_total) - first
    if count < 10:
        return {"status": "not_assessed", "reason": f"range too short to analyse ({count} frames)"}
    try:
        if count <= WHOLE_MAX_FRAMES:
            w = analyse_window(Path(path), first, count, cache=cache, params=params)
            return {"status": w["status"], "windows": {"whole": w}, "head": "whole", "tail": "whole"}
        head = analyse_window(Path(path), first, WINDOW_FRAMES, cache=cache, params=params)
        tail = analyse_window(Path(path), first + count - WINDOW_FRAMES, WINDOW_FRAMES, cache=cache, params=params)
        return {"status": "assessed" if "assessed" in (head["status"], tail["status"]) else "not_assessed",
                "windows": {"head": head, "tail": tail}, "head": "head", "tail": "tail",
                "note": f"range of {count} frames: only the first and last {WINDOW_FRAMES} frames were analysed"}
    except Exception as exc:                            # an analysis failure is reported, never papered over
        return {"status": "not_assessed", "reason": f"{type(exc).__name__}: {exc}"}


def pair_camera_risk(a_ev: dict, b_ev: dict) -> Optional[dict]:
    """Camera-motion match at the join (A's tail -> B's head) from measured trajectories; None if not measurable."""
    if a_ev.get("status") != "assessed" or b_ev.get("status") != "assessed":
        return None
    ta = a_ev["windows"][a_ev["tail"]]; hb = b_ev["windows"][b_ev["head"]]
    ea, eb = (ta.get("edge") or {}).get("tail"), (hb.get("edge") or {}).get("head")
    if not ea or not eb:
        return {"risk": "camera_motion", "status": "unknown", "basis": "E2 camera_cv",
                "detail": "too few valid trajectory frames at the join"}
    dv = math.hypot(ea["vx"] - eb["vx"], ea["vy"] - eb["vy"])
    mag = max(math.hypot(ea["vx"], ea["vy"]), math.hypot(eb["vx"], eb["vy"]))
    detail = (f"A tail v=({ea['vx']:+.1f},{ea['vy']:+.1f}) px/f (frames {ea['frames']}), B head v=({eb['vx']:+.1f},"
              f"{eb['vy']:+.1f}) px/f (frames {eb['frames']}); difference {dv:.1f} px/f")
    if dv > max(MISMATCH_PX, 0.5 * mag):
        return {"risk": "camera_motion_mismatch", "status": "risk", "basis": "measured (E2 camera_cv, 2D, full-res px)", "detail": detail}
    return {"risk": "camera_motion", "status": "ok", "basis": "measured (E2 camera_cv, 2D, full-res px)", "detail": detail}
