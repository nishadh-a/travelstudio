"""E2-B lens calibration by rotation self-calibration (per device AND recording mode), with explicit failure.

Model: a camera that only ROTATES between two frames maps viewing rays by a 3x3 rotation:  v_j = R_ij v_i, with
v = normalise([(x_u - cx)/f, (y_u - cy)/f, 1]), x_u = undistort(x, k1) (one-parameter radial model about the image
centre, normalised by the half-diagonal: q_u = q_d (1 + k1 |q_d|^2)). Square pixels, principal point at the centre.

For a candidate (f, k1) the best rotation of every frame pair is closed-form (Kabsch / Wahba via SVD), so the
calibration is a 2-D search over (f, k1) of the robust reprojection residual (pixels) - a global grid, then a refined
grid around the minimum. Only the correct (f, k1) makes all pairs consistent with pure rotations.

Validation and honesty:
  - held-out frame pairs (alternate windows) are scored with the training (f, k1) -> test residual;
  - uncertainty: the f interval whose profile cost stays within max(0.05 px, 10%) of the minimum;
  - status "calibrated" only if: the rotation is large enough (>= MIN_ROT_DEG), the minimum is not at the grid edge,
    the relative f interval is <= MAX_REL_INTERVAL, and the held-out residual is <= MAX_TEST_RESID_PX.
    Otherwise status is "inconclusive" with the reasons; values are then NOT used downstream.
  - what it cannot see: translation (a non-nodal camera) and electronic stabilisation / rolling shutter break the model
    and show up as a residual floor; they are reported, never fitted away.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

VERSION = "rotcal@2"
MIN_ROT_DEG = 8.0
MAX_REL_INTERVAL = 0.20
MAX_TEST_RESID_PX = 1.0                # at the analysis scale (long edge ANALYSIS_LONG_EDGE)
F_RANGE = (0.25, 3.0)                  # f / image height
K1_RANGE = (-0.45, 0.45)


@dataclass
class Pair:
    a: np.ndarray                      # (n, 2) points in frame i (analysis pixels)
    b: np.ndarray                      # (n, 2) the same points in frame j


@dataclass
class CalResult:
    version: str
    status: str                        # calibrated | inconclusive
    reasons: list = field(default_factory=list)
    size: list = field(default_factory=list)           # analysis (w, h)
    f_px: Optional[float] = None                       # at the analysis scale
    f_over_h: Optional[float] = None                   # scale-free: f / image height
    k1: Optional[float] = None
    f_interval_over_h: Optional[list] = None
    rel_interval: Optional[float] = None
    train_resid_px: Optional[float] = None
    test_resid_px: Optional[float] = None
    test_resid_at_metadata_px: Optional[float] = None
    max_rotation_deg: Optional[float] = None
    pairs_train: int = 0
    pairs_test: int = 0
    points_median: Optional[float] = None
    fov_v_deg: Optional[float] = None
    fov_h_deg: Optional[float] = None
    f35_equiv_diag_mm: Optional[float] = None
    profile: dict = field(default_factory=dict)        # {"f_over_h": [...], "cost": [...]}


def undistort(p: np.ndarray, k1: float, size) -> np.ndarray:
    c = np.array([size[0] / 2.0, size[1] / 2.0]); r0 = math.hypot(*c)
    q = (p - c) / r0
    return c + q * (1.0 + k1 * (q ** 2).sum(1, keepdims=True)) * r0


def rays(pu: np.ndarray, f: float, size) -> np.ndarray:
    c = np.array([size[0] / 2.0, size[1] / 2.0])
    v = np.c_[(pu - c) / f, np.ones(len(pu))]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def kabsch(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
    """rotation R minimising sum |R va - vb|^2"""
    Hm = va.T @ vb
    U, _, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def project(v: np.ndarray, f: float, size) -> np.ndarray:
    c = np.array([size[0] / 2.0, size[1] / 2.0])
    return c + f * v[:, :2] / np.maximum(v[:, 2:3], 1e-9)


def pair_residuals(pr: Pair, f: float, k1: float, size, robust: bool = True) -> tuple[np.ndarray, float]:
    ua, ub = undistort(pr.a, k1, size), undistort(pr.b, k1, size)
    va, vb = rays(ua, f, size), rays(ub, f, size)
    R = kabsch(va, vb)
    if robust:                                          # one trimmed refit: drop the worst 20 %
        e = np.linalg.norm(project(va @ R.T, f, size) - ub, axis=1)
        keep = e <= np.percentile(e, 80)
        if keep.sum() >= 8:
            R = kabsch(va[keep], vb[keep])
    e = np.linalg.norm(project(va @ R.T, f, size) - ub, axis=1)
    ang = math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return e, ang


def cost(pairs: list[Pair], f: float, k1: float, size) -> float:
    es = [pair_residuals(p, f, k1, size)[0] for p in pairs]
    return float(np.median(np.concatenate(es))) if es else float("inf")


def _grid_search(pairs, size, fs, ks):
    C = np.array([[cost(pairs, f, k, size) for k in ks] for f in fs])
    i, j = np.unravel_index(np.argmin(C), C.shape)
    return C, i, j


def calibrate_pairs(pairs: list[Pair], size, *, metadata_f_over_h: Optional[float] = None, test_every: int = 2) -> CalResult:
    W, H = size
    res = CalResult(version=VERSION, status="inconclusive", size=[W, H])
    if len(pairs) < 4:
        res.reasons.append(f"only {len(pairs)} usable frame pairs (need >= 4)"); return res
    train = [p for i, p in enumerate(pairs) if i % test_every != test_every - 1]
    test = [p for i, p in enumerate(pairs) if i % test_every == test_every - 1]
    res.pairs_train, res.pairs_test = len(train), len(test)
    res.points_median = float(np.median([len(p.a) for p in pairs]))
    fs = H * np.geomspace(*F_RANGE, 48); ks = np.linspace(*K1_RANGE, 19)
    C, i, j = _grid_search(train, size, fs, ks)
    # refine around the coarse minimum
    fi = H * np.geomspace(max(fs[max(i - 1, 0)] / H, F_RANGE[0]), min(fs[min(i + 1, len(fs) - 1)] / H, F_RANGE[1]), 25)
    ki = np.linspace(ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)], 13)
    C2, i2, j2 = _grid_search(train, size, fi, ki)
    f, k1 = float(fi[i2]), float(ki[j2])
    res.f_px, res.f_over_h, res.k1 = f, f / H, k1
    res.train_resid_px = float(C2[i2, j2])
    res.test_resid_px = cost(test, f, k1, size) if test else None
    if metadata_f_over_h:
        res.test_resid_at_metadata_px = cost(test or train, metadata_f_over_h * H, 0.0, size)
    angs = [pair_residuals(p, f, k1, size)[1] for p in pairs]
    res.max_rotation_deg = float(max(angs))
    # uncertainty: ONE fine profile over f (each point minimised over k1), which also contains the refined estimate
    # (rotcal@1 took the interval from the coarse grid and the estimate from the refined grid: one clip's estimate fell
    # outside its own interval)
    ff = np.unique(np.r_[H * np.geomspace(*F_RANGE, 96), f])
    kk = np.linspace(*K1_RANGE, 19)
    prof = np.array([min(cost(train, x, k, size) for k in np.r_[kk, k1]) for x in ff])
    cmin = min(prof.min(), res.train_resid_px); tol = max(0.05, 0.10 * cmin)
    ok = ff[prof <= cmin + tol]
    res.f_interval_over_h = [float(ok.min() / H), float(ok.max() / H)]
    res.rel_interval = float((ok.max() - ok.min()) / f)
    res.profile = {"f_over_h": [float(x / H) for x in ff], "cost": [float(x) for x in prof]}
    if not (ok.min() <= f <= ok.max()):
        res.reasons.append("internal inconsistency: estimate outside its own interval")
    res.fov_v_deg = float(2 * math.degrees(math.atan(H / 2 / f))); res.fov_h_deg = float(2 * math.degrees(math.atan(W / 2 / f)))
    res.f35_equiv_diag_mm = float(f * 43.2666 / math.hypot(W, H))
    # gates
    if res.max_rotation_deg < MIN_ROT_DEG:
        res.reasons.append(f"rotation too small ({res.max_rotation_deg:.1f} deg < {MIN_ROT_DEG}): focal length weakly constrained")
    if i in (0, len(fs) - 1) or ok.min() <= ff[0] * 1.0001 or ok.max() >= ff[-1] * 0.9999:
        res.reasons.append("cost minimum at the edge of the focal-length search range")
    if res.rel_interval is not None and res.rel_interval > MAX_REL_INTERVAL:
        res.reasons.append(f"focal length poorly determined: +-{res.rel_interval / 2:.0%} (interval {res.f_interval_over_h[0]:.2f}-{res.f_interval_over_h[1]:.2f} x height)")
    if res.test_resid_px is not None and res.test_resid_px > MAX_TEST_RESID_PX:
        res.reasons.append(f"held-out residual {res.test_resid_px:.2f} px > {MAX_TEST_RESID_PX}: translation, stabilisation or rolling shutter violate the rotation model")
    res.status = "calibrated" if not res.reasons else "inconclusive"
    return res


def pairs_from_tracks(tracks: dict, rigid=None, gaps=(10, 20, 40), min_pts: int = 40, max_pairs: int = 40) -> list[Pair]:
    """Frame pairs (i, i+gap) built from LK tracks (id -> [(t, x, y)]); rigid(tid, x, y) filters non-rigid tracks."""
    by_t: dict[int, dict] = {}
    for tid, tl in tracks.items():
        for t, x, y in tl:
            by_t.setdefault(t, {})[tid] = (x, y)
    T = sorted(by_t); out = []
    for g in gaps:
        for t in T[:: max(g // 2, 1)]:
            if t + g not in by_t: continue
            ids = [k for k in by_t[t] if k in by_t[t + g] and (rigid is None or rigid(k, *by_t[t][k]))]
            if len(ids) < min_pts: continue
            out.append(Pair(np.float64([by_t[t][k] for k in ids]), np.float64([by_t[t + g][k] for k in ids])))
    if len(out) > max_pairs:                       # keep a spread, not just the first windows
        idx = np.linspace(0, len(out) - 1, max_pairs).round().astype(int); out = [out[i] for i in idx]
    return out


def to_dict(r: CalResult) -> dict:
    return asdict(r)
