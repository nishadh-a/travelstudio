"""E2-B source probing, range validation (missing frames, timebase) and frame alignment anchors."""
import pytest

from travelstudio.vfx.scene import source as S

from .conftest import make_video


def test_probe_facts(video):
    s = S.probe(video, catalog=None)
    assert (s.frames_total, s.timebase, s.width, s.height, s.rotation) == (40, "30000/1001", 320, 240, 0)
    assert len(s.sha256) == 64 and not s.vfr


@pytest.mark.parametrize("first,count", [(35, 10), (-1, 5), (0, 0), (40, 1)])
def test_missing_or_invalid_frames_refused(video, first, count):
    s = S.probe(video, catalog=None)
    with pytest.raises(S.MissingFrames):
        S.validate_range(s, first, count)


def test_timebase_mismatch_refused(video):
    s = S.probe(video, catalog=None)
    with pytest.raises(S.TimebaseMismatch):
        S.validate_range(s, 0, 10, timebase="30/1")
    with pytest.raises(S.TimebaseMismatch):
        S.validate_range(s, 0, 10, timebase="garbage")
    assert S.validate_range(s, 0, 10, timebase="30000/1001").count == 10


def test_decode_exact_count_and_short_decode_raises(video):
    s = S.probe(video, catalog=None)
    frames = list(S.decode(s, S.validate_range(s, 5, 10), pix_fmt="gray"))
    assert len(frames) == 10 and frames[0].shape == (240, 320)
    bad = S.RangeRef(first=35, count=10, timebase=s.timebase)        # bypasses validation: decoder must still refuse
    with pytest.raises(S.MissingFrames):
        list(S.decode(s, bad, pix_fmt="gray"))


def test_anchors_are_stable_and_detect_misalignment(tmp_path):
    v = make_video(tmp_path / "moving.mp4", pan=2.0)                 # frames must differ for anchors to discriminate
    s = S.probe(v, catalog=None); r = S.validate_range(s, 5, 10)
    a1, a2 = S.anchors(s, r), S.anchors(s, r)
    assert a1 == a2 and a1["first"] != a1["last"]
    assert S.check_alignment(s, r.model_copy(update={"anchor_sha256": a1}))
    shifted = S.validate_range(s, 6, 10)
    assert not S.check_alignment(s, shifted.model_copy(update={"anchor_sha256": a1}))


def test_rotation_metadata_swaps_display_size(tmp_path):
    import subprocess
    v = make_video(tmp_path / "r.mp4")
    out = tmp_path / "rot.mp4"
    subprocess.run([S.FFMPEG, "-v", "error", "-y", "-display_rotation", "90", "-i", str(v), "-c", "copy", str(out)], check=True)
    s = S.probe(out, catalog=None)
    assert abs(s.rotation) == 90 and (s.width, s.height) == (240, 320)
    f = next(S.decode(s, S.validate_range(s, 0, 1), pix_fmt="gray"))
    assert f.shape == (320, 240)
