"""E2-B rotation self-calibration: recovers a known lens; refuses degenerate or non-rotational evidence."""
import math

import numpy as np
import pytest

from travelstudio.vfx.scene import calibration as C

W, H = 540, 960
SIZE = (W, H)


def _distort(pu, k1):
    c = np.array([W / 2, H / 2]); r0 = math.hypot(*c); qu = (pu - c) / r0; qd = qu.copy()
    for _ in range(40):
        qd = qu / (1 + k1 * (qd ** 2).sum(1, keepdims=True))
    return c + qd * r0


def _rot(ax, deg):
    ax = np.array(ax, float); ax /= np.linalg.norm(ax); a = math.radians(deg)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _pairs(f, k1, axes, degs, noise=0.2, n=120, translate=None, seed=0):
    rng = np.random.default_rng(seed); out = []
    for ax, dg in zip(axes, degs):
        px = np.c_[rng.uniform(40, W - 40, n), rng.uniform(40, H - 40, n)]
        v = C.rays(px, f, SIZE)
        if translate is not None:                        # points at varied depth + camera translation -> parallax
            depth = rng.uniform(2, 20, (len(v), 1)); X = v * depth - np.array(translate)
            v2 = (X / np.linalg.norm(X, axis=1, keepdims=True)) @ _rot(ax, dg).T
        else:
            v2 = v @ _rot(ax, dg).T
        keep = v2[:, 2] > 0.2; p2 = C.project(v2[keep], f, SIZE); p1 = px[keep]
        ok = (p2[:, 0] > 0) & (p2[:, 0] < W) & (p2[:, 1] > 0) & (p2[:, 1] < H)
        out.append(C.Pair(_distort(p1[ok], k1) + rng.normal(0, noise, (ok.sum(), 2)),
                          _distort(p2[ok], k1) + rng.normal(0, noise, (ok.sum(), 2))))
    return out


GOOD_AXES = [(0, 1, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0.1)] * 4
GOOD_DEGS = [6, 9, 12, 15] * 4


@pytest.mark.parametrize("f_over_h,k1", [(0.9, 0.12), (0.47, -0.05), (1.4, 0.0)])
def test_recovers_known_lens(f_over_h, k1):
    r = C.calibrate_pairs(_pairs(f_over_h * H, k1, GOOD_AXES, GOOD_DEGS), SIZE)
    assert r.status == "calibrated", r.reasons
    assert abs(r.f_over_h - f_over_h) / f_over_h < 0.05
    assert abs(r.k1 - k1) < 0.05
    assert r.f_interval_over_h[0] <= r.f_over_h <= r.f_interval_over_h[1]     # estimate inside its own interval
    assert r.test_resid_px < 0.6


def test_roll_only_is_inconclusive():
    r = C.calibrate_pairs(_pairs(0.9 * H, 0.1, [(0, 0, 1)] * 12, [5, 8, 10] * 4), SIZE)
    assert r.status == "inconclusive" and r.reasons


def test_tiny_rotation_is_inconclusive():
    r = C.calibrate_pairs(_pairs(0.9 * H, 0.1, [(0, 1, 0)] * 12, [1, 1.5, 2] * 4), SIZE)
    assert r.status == "inconclusive" and any("rotation too small" in x for x in r.reasons)


def test_translating_camera_is_inconclusive():
    r = C.calibrate_pairs(_pairs(0.9 * H, 0.0, GOOD_AXES, GOOD_DEGS, translate=(0.8, 0.2, 0.3)), SIZE)
    assert r.status == "inconclusive"
    assert any("held-out residual" in x or "poorly determined" in x for x in r.reasons)


def test_too_few_pairs():
    r = C.calibrate_pairs(_pairs(0.9 * H, 0.0, GOOD_AXES[:3], GOOD_DEGS[:3]), SIZE)
    assert r.status == "inconclusive" and "need >= 4" in r.reasons[0]


def test_metadata_focal_residual_is_reported():
    r = C.calibrate_pairs(_pairs(0.9 * H, 0.0, GOOD_AXES, GOOD_DEGS), SIZE, metadata_f_over_h=0.6)
    assert r.test_resid_at_metadata_px > r.test_resid_px          # a wrong metadata focal fits worse


def test_pairs_from_tracks_filters_non_rigid():
    tracks = {i: [(t, 10.0 + i, 20.0 + t) for t in range(60)] for i in range(80)}
    assert len(C.pairs_from_tracks(tracks, gaps=(10,))) > 0
    assert C.pairs_from_tracks(tracks, rigid=lambda tid, x, y: tid < 10, gaps=(10,)) == []
