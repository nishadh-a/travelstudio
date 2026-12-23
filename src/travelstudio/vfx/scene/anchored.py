"""Anchored (long-baseline) camera fits: limits accumulated drift.

E2-C measurement (reel 4 tower, 60-frame windows, independent full-res LK reference): composing per-frame
homographies drifted 15-17 px (median) after 60 frames, while fitting frame s0 -> t DIRECTLY from the same long
tracks was 0.7-1.9 px. A tiny per-step bias (~0.3 px) is invisible frame to frame but accumulates when chained.

Method: within a segment, every frame t is fitted DIRECTLY to the CURRENT anchor frame while it still shares
>= MIN_COMMON rigid tracks with t AND passes the model's inlier-ratio gate (RANSAC); only when it fails does the fit
move FORWARD to the earliest newer anchor that passes (hysteresis - never back). E2-C: choosing the earliest passing
anchor per frame flipped anchors back and forth on reel 5 (inlier ratio near the gate) and injected 1-3 px jumps;
anchor switches are now monotone and flagged per frame (`anchor_switch`). The segment reference is the
first anchor; every ANCHOR_EVERY-th fitted frame (and any frame whose fit is weakening: few shared tracks or a low
inlier ratio) becomes an anchor, so later frames always have a fresher fallback and composition happens only across
a few anchor hops (recorded per frame). Per-model tolerances: a similarity cannot represent keystone (a tilting
camera), so it gets a wider RANSAC band and a lower inlier gate; its confidence still reports the inlier ratio. A frame with no acceptable fit is FAILED and starts a new segment (its own reference).
Fits use only tracks in rigid cells (independent-motion map) when a filter is given.
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

MIN_COMMON = 40
ANCHOR_EVERY = 10
MIN_INLIER_RATIO = {"homography": 0.5, "similarity": 0.3}
RANSAC_PX = {"homography": 1.0, "similarity": 2.0}      # analysis-scale pixels
WEAK_RATIO = 0.7


def _by_frame(tracks: dict, rigid: Optional[Callable] = None) -> dict:
    by: dict = {}
    for tid, tl in tracks.items():
        if rigid is not None and tl and not rigid(tid, tl[0][1], tl[0][2]):
            continue
        for t, x, y in tl:
            by.setdefault(t, {})[tid] = (x, y)
    return by


def _fit(a: np.ndarray, b: np.ndarray, model: str):
    if model == "homography":
        H, m = cv2.findHomography(a, b, cv2.RANSAC, RANSAC_PX[model])
        if H is None:
            return None, None
        return H, m.ravel().astype(bool)
    M, m = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX[model])
    if M is None:
        return None, None
    return np.vstack([M, [0, 0, 1]]), m.ravel().astype(bool)


def anchored_fits(tracks: dict, count: int, model: str = "homography", rigid: Optional[Callable] = None) -> list[dict]:
    """Per frame t in 0..count-1: {"T": 3x3 segment-reference -> t (analysis px) or None, "segment", "reference",
    "anchor", "hops", "common", "inliers", "inlier_ratio", "rms"}."""
    by = _by_frame(tracks, rigid)
    out: list[dict] = []
    seg, ref = 0, 0
    anchors: dict[int, tuple[np.ndarray, int]] = {0: (np.eye(3), 0)}       # anchor frame -> (T ref->anchor, hops)
    current = 0
    out.append({"T": np.eye(3), "segment": 0, "reference": 0, "anchor": 0, "hops": 0, "common": len(by.get(0, {})),
                "inliers": None, "inlier_ratio": None, "rms": 0.0, "anchor_switch": False})
    for t in range(1, count):
        cur = by.get(t, {}); best = None
        for a in sorted(x for x in anchors if x >= current):              # current anchor first, then forward only
            ids = [k for k in by.get(a, {}) if k in cur]
            if len(ids) < MIN_COMMON:
                continue
            A = np.float32([by[a][k] for k in ids]); B = np.float32([cur[k] for k in ids])
            T, m = _fit(A, B, model)
            if T is None or m.mean() < MIN_INLIER_RATIO[model]:
                continue
            pr = cv2.perspectiveTransform(A[m].reshape(-1, 1, 2), T).reshape(-1, 2)
            rms = float(np.sqrt(((pr - B[m]) ** 2).sum(1).mean()))
            Ta, hops = anchors[a]
            best = {"T": T @ Ta, "segment": seg, "reference": ref, "anchor": a, "hops": hops + (a != ref), "common": len(ids),
                    "inliers": int(m.sum()), "inlier_ratio": round(float(m.mean()), 3), "rms": round(rms, 3),
                    "anchor_switch": a != current}
            current = a
            break
        if best is None:                                                  # FAILED: new segment, this frame is its reference
            seg += 1; ref = t; anchors = {t: (np.eye(3), 0)}; current = t
            out.append({"T": None, "segment": seg, "reference": t, "anchor": None, "hops": None, "common": len(cur),
                        "inliers": None, "inlier_ratio": None, "rms": None, "anchor_switch": False})
            continue
        out.append(best)
        fitted = sum(1 for o in out if o["segment"] == seg and o["T"] is not None)
        if t not in anchors and (fitted % ANCHOR_EVERY == 0 or best["common"] < 2 * MIN_COMMON or best["inlier_ratio"] < WEAK_RATIO):
            anchors[t] = (best["T"], best["hops"])
    return out


def to_full(T: np.ndarray, s: float) -> np.ndarray:
    S = np.diag([s, s, 1.0])
    return S @ T @ np.linalg.inv(S)


def similarity_params(M: np.ndarray, centre: tuple) -> tuple:
    """(dx, dy, rot_deg, scale) of a 3x3 similarity, measured at `centre` (image of the centre minus the centre)."""
    c = np.array([centre[0], centre[1], 1.0]); q = M @ c
    return float(q[0] - c[0]), float(q[1] - c[1]), float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), float(np.hypot(M[0, 0], M[1, 0]))


def complementary(steps_full: list, anchored_full: list, references: list, alpha: float) -> list:
    """E2-D pin model C (accepted by the owner for the tower shot at alpha = 0.1): per frame, apply the CHAINED
    per-frame step (smooth, but drifts) and then move a fraction `alpha` of the way toward the ANCHORED (drift-free,
    but noisier) fit:  H_C(t) = Hstep(t) @ H_C(t-1);  H_C(t) += alpha * (H_A(t) - H_C(t))  (both h33-normalised).
    Inputs are full-resolution; steps_full[t] maps t-1 -> t (None/NaN = no step), anchored_full[t] maps the segment
    reference -> t (None/NaN = failed). Output: segment reference -> t, NaN where undefined. A segment reset (new
    reference) restarts C at identity; a missing step or anchored fit makes C undefined until the next reset."""
    nrm = lambda H: H / H[2, 2]
    out = []; Hc = None; ref = None
    for t, (Ha, ref_t) in enumerate(zip(anchored_full, references)):
        bad = lambda M: M is None or np.isnan(M).any()
        if t == 0 or ref_t != ref:
            ref = ref_t; Hc = np.eye(3) if not bad(Ha) else None
            out.append(Hc if Hc is not None else np.full((3, 3), np.nan)); continue
        if Hc is None or bad(Ha) or t >= len(steps_full) + 1 or bad(steps_full[t]):
            Hc = None; out.append(np.full((3, 3), np.nan)); continue
        Hc = nrm(steps_full[t] @ Hc)
        Hc = nrm(Hc + alpha * (nrm(Ha) - Hc))
        out.append(Hc)
    return out
