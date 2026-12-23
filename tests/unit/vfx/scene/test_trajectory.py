"""E2-B correction D: trajectory validity - failed is never zero, holds are measured, interpolation is explicit,
and invalid frames can never become application keyframes."""
import pytest

from travelstudio.vfx.scene import trajectory as T


def _frames(spec):
    """spec: list of (dx, dy) at analysis scale or None for a failed estimate, for t = 1..len"""
    out = []
    for t, v in enumerate(spec, start=1):
        if v is None:
            out.append({"t": t, "dx": None, "dy": None, "rot_deg": None, "scale": None, "h_inlier_ratio": None, "tracks": 3})
        else:
            out.append({"t": t, "dx": v[0], "dy": v[1], "rot_deg": 0.0, "scale": 1.0, "h_inlier_ratio": 0.9, "tracks": 300})
    return out


def test_statuses_and_segments(tmp_path):
    rows = T.rows_from_report(_frames([(1, 0), (0.001, 0), None, (2, 0), (2, 0)]), first=100, count=6, scale_to_full=2.0, min_tracks=120)
    assert [r.status for r in rows] == ["reference", "measured", "measured_near_zero", "failed", "measured", "measured"]
    assert rows[1].dx_px == 2.0 and rows[2].dx_px == pytest.approx(0.002)        # near-zero is a real measured value
    f = rows[3]
    assert f.dx_px is None and f.cum_x_px is None and f.confidence is None and f.segment == 1
    assert rows[4].segment == 1 and rows[4].cum_x_px == 4.0                       # cumulative restarts after the gap
    T.write(tmp_path / "t.csv", rows, (0.0, 0.0))
    back = T.read(tmp_path / "t.csv")
    assert [r.status for r in back] == [r.status for r in rows] and back[3].dx_px is None
    assert "failed,,,,," in (tmp_path / "t.csv").read_text()                     # empty, never 0


def test_missing_report_rows_are_failed_not_zero():
    rows = T.rows_from_report(_frames([(1, 0)]), first=0, count=4, scale_to_full=1.0, min_tracks=1)
    assert [r.status for r in rows] == ["reference", "measured", "failed", "failed"]


def test_nan_estimate_is_failed():
    fr = _frames([(1, 0)]); fr[0]["dx"] = float("nan")
    assert T.rows_from_report(fr, 0, 2, 1.0, 1)[1].status == "failed"


def test_keyframes_refuse_invalid_frames():
    rows = T.rows_from_report(_frames([(1, 0), None, (1, 0)]), 0, 4, 1.0, 120)
    with pytest.raises(T.TrajectoryError, match="failed"):
        T.keyframes(rows)
    k = T.keyframes(rows, 0, 1)
    assert [x["x"] for x in k] == [0.0, 1.0]
    low = T.rows_from_report([{"t": 1, "dx": 1, "dy": 0, "rot_deg": 0, "scale": 1, "h_inlier_ratio": 0.2, "tracks": 10}], 0, 2, 1.0, 120)
    with pytest.raises(T.TrajectoryError, match="confidence"):
        T.keyframes(low)


def test_interpolation_is_explicit_and_flagged():
    rows = T.rows_from_report(_frames([(1, 0), None, (3, 0), None, None, None, (1, 0)]), 0, 8, 1.0, 120)
    filled = T.interpolate_gaps(rows, (0.0, 0.0), max_gap=2)
    assert rows[2].status == "failed"                                            # input untouched
    assert filled[2].status == "interpolated" and filled[2].dx_px == 2.0 and filled[2].confidence == 0.0
    assert [r.status for r in filled[4:7]] == ["failed"] * 3                     # longer gap stays failed
    with pytest.raises(T.TrajectoryError, match="interpolated"):
        T.keyframes(filled, 0, 3)
    k = T.keyframes(filled, 0, 3, allow_interpolated=True)
    assert k[-1]["x"] == 6.0 and k[2]["status"] == "interpolated"


def test_read_rejects_legacy_and_inconsistent_files(tmp_path):
    p = tmp_path / "old.csv"; p.write_text("source_frame,dx_px\n0,0\n")
    with pytest.raises(T.TrajectoryError, match="legacy"):
        T.read(p)
    rows = T.rows_from_report(_frames([None]), 0, 2, 1.0, 1)
    rows[1].dx_px = 0.0                                                         # a failed row smuggling a zero
    T.write(tmp_path / "bad.csv", rows, (0.0, 0.0))
    with pytest.raises(T.TrajectoryError, match="failed row carries motion"):
        T.read(tmp_path / "bad.csv")


def test_cumulative_is_exact_similarity_composition():
    """rotate 90 deg about the centre twice, then translate: a sum of steps would be wrong; composition is exact."""
    c = (100.0, 50.0)
    fr = [{"t": 1, "dx": 0, "dy": 0, "rot_deg": 90.0, "scale": 1.0, "h_inlier_ratio": 1, "tracks": 500},
          {"t": 2, "dx": 10, "dy": 0, "rot_deg": 0.0, "scale": 2.0, "h_inlier_ratio": 1, "tracks": 500}]
    rows = T.rows_from_report(fr, 0, 3, 1.0, 1, c)
    assert (rows[2].cum_x_px, rows[2].cum_y_px) == pytest.approx((10.0, 0.0))   # the centre content: rotated in place, then moved
    k = T.keyframes(rows, centre=c, min_confidence=0)
    p = (110.0, 50.0)                                                         # 10 px right of centre at frame 0
    assert T.apply(k[1], p) == pytest.approx((100.0, 60.0))                   # +90 deg about the centre
    assert T.apply(k[2], p) == pytest.approx((110.0, 70.0))                   # then x2 about the centre, +10 px in x
    # relative keyframes starting mid-range: frame 1 -> frame 2 maps (100, 60) to (110, 70)
    k12 = T.keyframes(rows, 1, 2, centre=c, min_confidence=0)
    assert T.apply(k12[1], (100.0, 60.0)) == pytest.approx((110.0, 70.0))
    assert T.apply(k12[0], (3.0, 4.0)) == pytest.approx((3.0, 4.0))           # identity at the first selected frame


def test_header_records_centre(tmp_path):
    rows = T.rows_from_report(_frames([(1, 0)]), 0, 2, 1.0, 1, (540.0, 960.0))
    T.write(tmp_path / "t.csv", rows, (540.0, 960.0))
    assert T.read_centre(tmp_path / "t.csv") == (540.0, 960.0)
