"""E2-D: pin planning for /vfx-prototype - per-SHOT model selection (camera artifact evidence) + per-ELEMENT checks.

plan_pin() takes an element (its quad in the frame where it is placed) and a placement range inside an analysed
camera range. It tries the shot's passing pin models in the shot's preferred order and keeps the first one that ALSO
passes the element's own gate (one segment, area support inside the visible-track hull every frame, no flip / extreme
stretch, temporal smoothness vs the nearby plate). If no model passes for this element, the plan is model "none" with
every model's reasons - nothing is placed. A shot whose evidence is insufficient is already "none" at shot level.
The camera artifact key is returned as a scene dependency, to be recorded in the version (record_scene_deps) so that
promotion can pin and protect it (scene/pins.py).

Model C ("homography_complementary") uses the artifact's COMP_ALPHA (0.1: an owner-accepted setting); any other placement is accepted only on its own evidence through the gate."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import pinning as PN
from travelstudio.vfx.scene import producers as P
from travelstudio.vfx.scene import trajectory as TRAJ
from travelstudio.vfx.scene.artifacts import SceneCache

OUTPUT_OF = {"homography": "anchored_homographies.npy", "homography_complementary": "complementary_homographies.npy"}


def _similarity_series(rows, centre):
    """3x3 similarity segment-reference -> t (full res) from trajectory rows (exact composition stored as cum_*)."""
    out = []
    for r in rows:
        if r.cum_x_px is None:
            out.append(np.full((3, 3), np.nan)); continue
        th = math.radians(r.cum_rot_deg); sc = r.cum_scale; cx, cy = centre
        R = sc * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        tvec = np.array([cx + r.cum_x_px, cy + r.cum_y_px]) - R @ np.array([cx, cy])
        out.append(np.array([[R[0, 0], R[0, 1], tvec[0]], [R[1, 0], R[1, 1], tvec[1]], [0, 0, 1.0]]))
    return out


def plan_pin(path: Path, first: int, count: int, quad0, place_first: int, place_count: int, *,
             cache: Optional[SceneCache] = None, params: CAM.Params = CAM.Params()) -> dict:
    cache = cache or SceneCache()
    if not (first <= place_first and place_first + place_count <= first + count):
        raise ValueError(f"placement {place_first}+{place_count} is outside the analysed range {first}+{count}")
    art, _ = P.produce_camera(Path(path), first, count, params=params, cache=cache)
    d = cache.entry_dir("camera", art.key)
    mf = art.uncertainty["model_fit"]; rec = mf["recommended_pin_model"]
    deps = [{"kind": "camera", "key": art.key, "purpose": "pin camera motion"}]
    base = {"camera_artifact": art.key, "shot_model": rec["model"], "shot_reason": rec["reason"], "alpha": mf.get("complementary_alpha"),
            "placement": [place_first, place_count], "scene_deps": deps}
    if rec["model"] == "none":
        return {**base, "model": "none", "reasons": [rec["reason"]], "transforms": None}
    fits = json.loads((d / "anchored_fits.json").read_text())
    T = np.load(d / "tracks.npz")
    k0 = place_first - first
    by = {}
    for tid, f, x, y in zip(T["track_id"], T["frame"], T["x"], T["y"]):
        by.setdefault(int(f), {})[int(tid)] = (float(x), float(y))
    tracks_by_frame = [by.get(place_first + k, {}) for k in range(place_count)]
    tracks_at = [np.array(list(by.get(place_first + k, {}).values())) for k in range(place_count)]
    quad0 = np.float64(quad0)
    tried = {}
    for model in rec["candidates"]:
        if model == "similarity":
            rows = TRAJ.read(d / "trajectory.csv"); M = _similarity_series(rows, TRAJ.read_centre(d / "trajectory.csv"))
            refs = [f["reference"] for f in fits["similarity"]]
        else:
            M = list(np.load(d / OUTPUT_OF[model])); refs = [f["reference"] for f in fits["homography"]]
        base_T = M[k0]
        if np.isnan(base_T).any():
            tried[model] = {"passed": False, "failures": [(0, "no estimate at the placement's first frame")]}; continue
        Tl = [M[k0 + k] @ np.linalg.inv(base_T) for k in range(place_count)]
        Tl = [t / t[2, 2] if not np.isnan(t).any() else t for t in Tl]
        g = PN.element_gate(quad0, Tl, refs[k0:k0 + place_count], tracks_at, tracks_by_frame=tracks_by_frame)
        tried[model] = {k_: g[k_] for k_ in ("passed", "support_min", "support_median", "jitter_vs_plate_px", "n_failures", "failures")}
        if g["passed"]:
            return {**base, "model": model, "transforms": [t.tolist() for t in Tl], "element_gate": tried[model], "tried": tried}
    return {**base, "model": "none", "transforms": None, "tried": tried,
            "reasons": [f"{m}: {v['failures'][:3]}" for m, v in tried.items()] or ["no shot-level candidate"]}


def corner_pin_keys(plan: dict, quad0, layer_offset) -> list:
    """AE Corner Pin values (layer space: comp px minus the layer offset), UL, UR, LL, LR per frame; refuses 'none'."""
    if plan.get("model") in (None, "none") or plan.get("transforms") is None:
        raise ValueError(f"no pin to export: {plan.get('reasons')}")
    q = np.float64(quad0); off = np.float64(layer_offset); out = []
    for T in plan["transforms"]:
        c = cv2.perspectiveTransform(q.reshape(-1, 1, 2), np.array(T)).reshape(-1, 2)
        out.append((c[[0, 1, 3, 2]] - off).round(4).tolist())      # quad order UL, UR, LR, LL -> AE UL, UR, LL, LR
    return out


def record_scene_deps(version_dir: Path, deps: list) -> Path:
    """Append scene-cache dependencies to <version>/manifest/scene_deps.json (promotion pins + protects them)."""
    p = Path(version_dir) / "manifest" / "scene_deps.json"; p.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(p.read_text()) if p.exists() else []
    seen = {(d["kind"], d["key"]) for d in cur}
    for d in deps:
        if (d["kind"], d["key"]) not in seen:
            cur.append(dict(d)); seen.add((d["kind"], d["key"]))
    p.write_text(json.dumps(cur, indent=1))
    return p


MIN_CROP_GAIN = 1.3       # refine with a SAM crop run only if the crop raises model resolution by >= 30 %


def plan_matte(path: Path, first: int, count: int, *, positive: list, negative: list, model: str = "sam-small",
               object_label: str = "object", refine: bool = True, cache: Optional[SceneCache] = None) -> dict:
    """E2-D matte for a prototype: the full-frame SAM mask (formal initialisation), then - when it pays - edge refinement
    WITH THE SAME MODEL on a crop around the subject (producers.produce_mask_crop). The guided-filter refinement
    (scene/matte_refine.py) is NOT used here: its metrics improved but it visibly bled background into low-contrast
    edges (E2-D visual check). Returns the mask artifact to composite with and its scene dependencies."""
    cache = cache or SceneCache()
    m, _ = P.produce_mask(Path(path), first, count, positive=positive, negative=negative, model=model, object_label=object_label, cache=cache)
    deps = [{"kind": "mask", "key": m.key, "purpose": f"matte ({object_label}), full frame"}]
    out = {"mask_key": m.key, "refined": False, "scene_deps": deps, "coarse_failures": m.failures}
    if not refine:
        return {**out, "reason": "refinement not requested"}
    d = cache.entry_dir("mask", m.key)
    ms = [cv2.imread(str(d / "masks" / f"f_{first + i:04d}.png"), 0) > 127 for i in range(count)]
    ys, xs = np.nonzero(np.max(np.stack(ms), axis=0))
    if len(xs) == 0:
        return {**out, "reason": "empty mask: nothing to refine"}
    h, w = ms[0].shape; m_ = P.CROP_MARGIN
    side = max(min(int(xs.max()) + m_, w) - max(int(xs.min()) - m_, 0), min(int(ys.max()) + m_, h) - max(int(ys.min()) - m_, 0))
    gain = max(w, h) / max(side, 1)
    if gain < MIN_CROP_GAIN:
        return {**out, "reason": f"subject fills the frame: a crop would raise model resolution only {gain:.2f}x (< {MIN_CROP_GAIN})", "crop_gain": round(gain, 2)}
    c, _ = P.produce_mask_crop(Path(path), first, count, coarse_key=m.key, model=model, cache=cache)
    if c.failures:
        return {**out, "reason": f"crop run rejected: {c.failures}", "crop_key": c.key, "crop_gain": round(gain, 2)}
    return {"mask_key": c.key, "refined": True, "crop_gain": round(gain, 2), "coarse_key": m.key,
            "scene_deps": deps + [{"kind": "mask", "key": c.key, "purpose": f"matte ({object_label}), SAM crop refinement"}],
            "metrics": {k_: c.uncertainty[k_] for k_ in ("coarse", "crop_refined", "iou_vs_coarse_median")}}
