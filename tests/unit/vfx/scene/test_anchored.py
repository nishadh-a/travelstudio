"""Anchored long-baseline fits: error does not accumulate like a per-frame chain; hops when tracks die; failures split."""
import numpy as np

from travelstudio.vfx.scene import anchored as AN


def _tracks(n_frames=120, n_pts=300, life=None, vx=1.5, noise=0.25, seed=0, gap=None):
    """points of a rigid plane translating vx px/frame; each track observed with independent noise per frame."""
    rng = np.random.default_rng(seed); base = rng.uniform(50, 900, (n_pts, 2)); tr = {}
    for i, p in enumerate(base):
        s0 = 0 if life is None else int(rng.integers(-life + 1, n_frames)); L = n_frames if life is None else life
        tl = []
        for t in range(max(s0, 0), min(n_frames, s0 + L)):
            if gap and gap[0] <= t <= gap[1]:
                continue
            tl.append((t, float(p[0] + vx * t + rng.normal(0, noise)), float(p[1] + rng.normal(0, noise))))
        if tl:
            tr[i] = tl
    return tr


def _chain(tr, n):
    by = AN._by_frame(tr); T = np.eye(3); out = [T]
    for t in range(1, n):
        ids = [k for k in by[t - 1] if k in by[t]]
        H, _ = AN._fit(np.float32([by[t - 1][k] for k in ids]), np.float32([by[t][k] for k in ids]), "similarity")
        T = H @ T; out.append(T)
    return out


def test_anchored_error_does_not_accumulate():
    n = 120; tr = _tracks(n)
    fits = AN.anchored_fits(tr, n, "similarity")
    truth = 1.5 * (n - 1)
    anch = fits[-1]["T"][0, 2]; chain = _chain(tr, n)[-1][0, 2]
    assert abs(anch - truth) < 0.1                                   # direct fit to frame 0
    assert fits[-1]["anchor"] == 0 and fits[-1]["hops"] == 0
    assert abs(anch - truth) <= abs(chain - truth) + 1e-6


def test_hops_when_tracks_die():
    n = 150; tr = _tracks(n, n_pts=1500, life=40, noise=0.1)
    fits = AN.anchored_fits(tr, n, "similarity")
    assert all(f["T"] is not None for f in fits)
    assert max(f["hops"] for f in fits) >= 1                         # had to re-anchor
    assert abs(fits[-1]["T"][0, 2] - 1.5 * (n - 1)) < 1.0


def test_failure_starts_new_segment():
    n = 60; tr = _tracks(n, gap=(30, 32))
    fits = AN.anchored_fits(tr, n, "similarity")
    # frames 30-32 have no observations; 33 shares no track with the (empty) reference 32 -> it fails too and
    # becomes the new segment reference; 34 is measured against 33. Nothing bridges the gap.
    assert [fits[t]["T"] is None for t in (30, 31, 32, 33)] == [True] * 4
    assert fits[34]["T"] is not None and fits[34]["reference"] == 33 and fits[34]["segment"] == fits[33]["segment"]
    assert fits[29]["segment"] == 0 and fits[34]["segment"] > 0


def test_rigid_filter_excludes_tracks():
    tr = _tracks(20)
    fits = AN.anchored_fits(tr, 20, "similarity", rigid=lambda tid, x, y: False)
    assert all(f["T"] is None for f in fits[1:])


def test_anchor_choice_is_monotone():
    """hysteresis: once a newer anchor is used, an older one is never used again (no back-and-forth jumps)"""
    n = 150; tr = _tracks(n, n_pts=1500, life=40, noise=0.1, seed=3)
    fits = AN.anchored_fits(tr, n, "similarity")
    anchors = [f["anchor"] for f in fits if f["T"] is not None]
    assert anchors == sorted(anchors)
    assert sum(f["anchor_switch"] for f in fits) == len(set(anchors)) - 1


def test_complementary_is_smooth_unbiased_and_respects_failures():
    rng = np.random.default_rng(1); n = 120
    truth = [np.array([[1, 0, 1.5 * t], [0, 1, 0], [0, 0, 1.0]]) for t in range(n)]
    anch = [T.copy() for T in truth]
    for T in anch[1:]: T[0, 2] += rng.normal(0, 2.0)                     # noisy absolute fit (jitter)
    steps = [None] + [np.array([[1, 0, 1.5 + 0.02], [0, 1, 0], [0, 0, 1.0]]) for _ in range(1, n)]   # biased steps (drift)
    C = AN.complementary(steps, anch, [0] * n, 0.1)
    x = np.array([T[0, 2] for T in C]); xa = np.array([T[0, 2] for T in anch]); xt = np.array([T[0, 2] for T in truth])
    jit = lambda v: np.median(np.abs(np.diff(v, 2)))
    assert jit(x) < 0.3 * jit(xa)                                         # much smoother than the anchored fit
    assert abs(x[-1] - xt[-1]) < 3.0                                       # no accumulated drift (chained alone: +2.4)
    bad = list(anch); bad[60] = np.full((3, 3), np.nan)
    C2 = AN.complementary(steps, bad, [0] * n, 0.1)
    assert np.isnan(C2[60]).all() and np.isnan(C2[61]).all()               # undefined until a segment reset
    C3 = AN.complementary(steps, anch, [0] * 60 + [60] * 60, 0.1)
    assert np.allclose(C3[60], np.eye(3))                                  # a new segment restarts at identity
