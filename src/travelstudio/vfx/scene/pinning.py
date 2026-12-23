"""Per-ELEMENT pin gate (E2-C): the shot-level `recommended_pin_model` is a review aid;
placing a specific element needs evidence AT THAT ELEMENT for EVERY frame of the placement:
  - one valid segment (no failed frame / reset inside the placement),
  - footprint support: the AREA fraction of the element's quad inside the convex hull of the tracks visible at that
    frame (true polygon intersection, not sampled points). Outside the hull the pin is an extrapolation - valid only
    as far as the camera model (e.g. rotation-only) holds, and not measurable,
  - geometry: no flip (orientation change) and no extreme stretch of the projected quad.
The gate REPORTS everything and passes only if every frame meets the thresholds."""
from __future__ import annotations

import numpy as np
import cv2

MIN_SUPPORT = 0.5          # area fraction inside the track hull, every frame
STRETCH = (0.5, 2.0)       # projected area ratio vs the first frame
# temporal smoothness AT THE ELEMENT (E2-C closeout: the anchored fit jittered 2.1 px median / 10.9 px max at the disc
# while the plate moved smoothly; candidate C: 0.13 / 0.74 px relative to the plate)
JITTER_RADIUS = 450        # px: plate tracks within this distance of the element centre
JITTER_MEDIAN_MAX = 0.5    # px: median |element 2nd difference - nearby plate 2nd difference|
JITTER_MAX = 2.0           # px: worst frame
JITTER_MIN_EVALUATED = 0.5 # fraction of frames with >= 5 nearby tracks; below this the smoothness is NOT measurable
CORNER_JITTER_MAX = 3.0    # px: worst frame at any corner of the element (wobble the centre does not show)


def footprint_support(quad: np.ndarray, pts: np.ndarray) -> float:
    """area fraction of the convex quad (4x2, any winding) inside the convex hull of pts (Nx2)."""
    q = cv2.convexHull(np.float32(quad)).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(np.float32(pts)).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(q, hull)
    a = cv2.contourArea(q)
    return float(inter / a) if a > 0 else 0.0


def element_jitter(centres: np.ndarray, tracks_by_frame: list) -> dict:
    """|2nd difference of the element centre - median 2nd difference of plate tracks within JITTER_RADIUS| per frame.
    tracks_by_frame[k]: {track_id: (x, y)} at placement frame k."""
    vals, frames = [], []
    for k in range(1, len(centres) - 1):
        a, b, c = tracks_by_frame[k - 1], tracks_by_frame[k], tracks_by_frame[k + 1]
        ids = [i for i in b if i in a and i in c and np.hypot(b[i][0] - centres[k][0], b[i][1] - centres[k][1]) < JITTER_RADIUS]
        if len(ids) < 5:
            continue
        plate = np.median([[c[i][0] - 2 * b[i][0] + a[i][0], c[i][1] - 2 * b[i][1] + a[i][1]] for i in ids], axis=0)
        el = centres[k + 1] - 2 * centres[k] + centres[k - 1]
        vals.append(float(np.linalg.norm(el - plate))); frames.append(k)
    n = max(len(centres) - 2, 1)
    return {"evaluated_fraction": round(len(vals) / n, 3), "median": round(float(np.median(vals)), 3) if vals else None,
            "max": round(float(np.max(vals)), 3) if vals else None, "worst_k": [frames[i] for i in np.argsort(vals)[-3:][::-1]] if vals else []}


def element_gate(quad0: np.ndarray, transforms: list, references: list, tracks_at: list, *,
                 min_support: float = MIN_SUPPORT, stretch=STRETCH, tracks_by_frame: list | None = None) -> dict:
    """quad0: element corners (UL, UR, LR, LL order) in the first frame. transforms[k]: 3x3 first->frame k (or None).
    references[k]: segment reference of frame k. tracks_at[k]: Nx2 track positions visible at frame k."""
    n = len(transforms); rows = []; fails = []
    a0 = cv2.contourArea(np.float32(quad0), oriented=True)
    for k in range(n):
        T = transforms[k]
        if T is None or np.isnan(T).any() or references[k] != references[0]:
            rows.append({"k": k, "valid": False}); fails.append((k, "not in the placement's segment")); continue
        q = cv2.perspectiveTransform(np.float64(quad0).reshape(-1, 1, 2), T).reshape(-1, 2)
        a = cv2.contourArea(np.float32(q), oriented=True); ratio = a / a0 if a0 else 0.0
        sup = footprint_support(q, tracks_at[k])
        r = {"k": k, "valid": True, "support": round(sup, 3), "area_ratio": round(float(ratio), 3), "flip": bool(np.sign(a) != np.sign(a0))}
        rows.append(r)
        if r["flip"]: fails.append((k, "flip"))
        if not (stretch[0] < ratio < stretch[1]): fails.append((k, f"stretch {ratio:.2f}"))
        if sup < min_support: fails.append((k, f"support {sup:.2f} < {min_support}"))
    sups = [r["support"] for r in rows if r.get("valid")]
    jit = None
    if tracks_by_frame is not None:
        if all(r.get("valid") for r in rows):
            ctr = np.float64(quad0).mean(axis=0)
            centres = np.array([cv2.perspectiveTransform(ctr.reshape(1, 1, 2), T).reshape(2) for T in transforms])
            jit = element_jitter(centres, tracks_by_frame)
            # corners too: wobble / area-preserving distortion that leaves the centre smooth
            cj = [element_jitter(np.array([cv2.perspectiveTransform(np.float64(c).reshape(1, 1, 2), T).reshape(2) for T in transforms]),
                                 tracks_by_frame) for c in np.float64(quad0)]
            cmax = max((c["max"] for c in cj if c["max"] is not None), default=None)
            jit["corner_max"] = cmax
            if cmax is not None and cmax > CORNER_JITTER_MAX:
                fails.append((-1, f"corner jitter vs plate {cmax} px > {CORNER_JITTER_MAX}"))
            if jit["evaluated_fraction"] < JITTER_MIN_EVALUATED:
                fails.append((-1, f"smoothness not measurable: only {jit['evaluated_fraction']:.0%} of frames have >= 5 plate tracks near the element"))
            else:
                if jit["median"] > JITTER_MEDIAN_MAX:
                    fails.append((-1, f"jitter vs plate median {jit['median']} px > {JITTER_MEDIAN_MAX}"))
                if jit["max"] > JITTER_MAX:
                    fails.append((jit["worst_k"][0], f"jitter vs plate {jit['max']} px > {JITTER_MAX}"))
    return {"passed": not fails, "frames": n, "support_min": min(sups) if sups else 0.0, "jitter_vs_plate_px": jit,
            "support_median": float(np.median(sups)) if sups else 0.0, "failures": fails[:20], "n_failures": len(fails),
            "thresholds": {"min_support": min_support, "stretch": list(stretch), "jitter_median_max": JITTER_MEDIAN_MAX,
                           "jitter_max": JITTER_MAX, "jitter_min_evaluated": JITTER_MIN_EVALUATED,
                           "corner_jitter_max": CORNER_JITTER_MAX}, "per_frame": rows}
