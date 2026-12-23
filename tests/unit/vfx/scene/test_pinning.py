"""Per-element pin gate: area-based support, segment, flip and stretch."""
import numpy as np

from travelstudio.vfx.scene import pinning as PN

Q = np.float64([[100, 100], [200, 100], [200, 200], [100, 200]])


def test_support_is_an_area_fraction():
    pts = np.float64([[0, 0], [150, 0], [150, 300], [0, 300]])            # hull covers the left half of the quad
    assert abs(PN.footprint_support(Q, pts) - 0.5) < 0.01
    assert PN.footprint_support(Q, np.float64([[0, 0], [400, 0], [400, 400]])) > 0.49
    assert PN.footprint_support(Q, np.float64([[0, 0], [1, 1]])) == 0.0


def test_gate_fails_on_segment_flip_stretch_support():
    full = np.float64([[0, 0], [400, 0], [400, 400], [0, 400]])
    I = np.eye(3); S = np.diag([3.0, 3.0, 1.0]); F = np.diag([-1.0, 1.0, 1.0]); F[0, 2] = 300
    g = PN.element_gate(Q, [I, I, I], [0, 0, 0], [full] * 3)
    assert g["passed"] and g["support_min"] == 1.0
    assert not PN.element_gate(Q, [I, None, I], [0, 0, 0], [full] * 3)["passed"]                  # failed frame
    assert not PN.element_gate(Q, [I, I, I], [0, 0, 5], [full] * 3)["passed"]                     # segment reset
    assert any("stretch" in w for _, w in PN.element_gate(Q, [I, S], [0, 0], [full] * 2)["failures"])
    assert any(w == "flip" for _, w in PN.element_gate(Q, [I, F], [0, 0], [full] * 2)["failures"])
    left = np.float64([[0, 0], [120, 0], [120, 400], [0, 400]])
    assert any("support" in w for _, w in PN.element_gate(Q, [I, I], [0, 0], [full, left])["failures"])


def test_jitter_gate_against_plate_motion():
    n = 30; Ts = []
    rng = np.random.default_rng(0)
    pts = {i: (100.0 + 10 * i, 100.0) for i in range(10)}
    tracks = [{i: (x + 2 * k, y) for i, (x, y) in pts.items()} for k in range(n)]          # plate moves 2 px/frame
    smooth = [np.array([[1, 0, 2.0 * k], [0, 1, 0], [0, 0, 1]]) for k in range(n)]
    jittery = [np.array([[1, 0, 2.0 * k + rng.normal(0, 2)], [0, 1, 0], [0, 0, 1]]) for k in range(n)]
    hull = np.float64([[0, 0], [600, 0], [600, 600], [0, 600]])
    g = PN.element_gate(Q, smooth, [0] * n, [hull] * n, tracks_by_frame=tracks)
    assert g["passed"] and g["jitter_vs_plate_px"]["max"] < 1e-6
    g2 = PN.element_gate(Q, jittery, [0] * n, [hull] * n, tracks_by_frame=tracks)
    assert not g2["passed"] and any("jitter" in w for _, w in g2["failures"])
    g3 = PN.element_gate(Q, smooth, [0] * n, [hull] * n, tracks_by_frame=[{} for _ in range(n)])
    assert not g3["passed"] and any("not measurable" in w for _, w in g3["failures"])


def test_corner_wobble_is_caught_even_when_the_centre_is_smooth():
    n = 30; rng = np.random.default_rng(2)
    pts = {i: (100.0 + 10 * i, 100.0) for i in range(10)}
    tracks = [{i: (x, y) for i, (x, y) in pts.items()} for _ in range(n)]
    c = Q.mean(axis=0); hull = np.float64([[0, 0], [600, 0], [600, 600], [0, 600]])
    def rot_about(deg):
        a = np.radians(deg); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); t = c - R @ c
        return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0, 0, 1.0]])
    wob = [rot_about(rng.normal(0, 3.0)) for _ in range(n)]                  # spins about the centre: centre is still
    g = PN.element_gate(Q, wob, [0] * n, [hull] * n, tracks_by_frame=tracks)
    assert g["jitter_vs_plate_px"]["max"] < 1e-6 and not g["passed"]
    assert any("corner jitter" in w for _, w in g["failures"])
