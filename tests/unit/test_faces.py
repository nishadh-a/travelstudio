import numpy as np
import pytest

from travelstudio.analysis.faces import FaceDetector, face_status
from travelstudio.analysis.visual import analyze_visual
from travelstudio.core.config import AnalysisConfig
from travelstudio.core.models import AssetKind, FaceFrame, FacesPayload, MediaAsset, Shot, make_shot_id
from travelstudio.core.project import YUNET_MODEL


def fp(*frames):
    return FacesPayload(detector="yunet_2023mar", low=0.5, high=0.8, frames=list(frames))


def test_face_status_rules():
    none = FaceFrame(frame=0, checked=True, max_score=0.1)
    strong = FaceFrame(frame=1, checked=True, max_score=0.95, count=1, largest_area_pct=4.0)
    between = FaceFrame(frame=2, checked=True, max_score=0.6)
    errored = FaceFrame(frame=3, checked=False, error="RuntimeError: boom")
    unchecked = FaceFrame(frame=4, checked=False)
    assert face_status(fp(none), [0]) == "none"
    assert face_status(fp(none, strong), [0, 1]) == "present"
    assert face_status(fp(none, between), [0, 2]) == "uncertain"
    assert face_status(fp(none, errored), [0, 3]) == "uncertain"          # detector exception
    assert face_status(fp(none, unchecked), [0, 4]) == "uncertain"
    assert face_status(fp(none), [0, 99]) == "uncertain"                   # frame never checked
    assert face_status(fp(none), []) == "uncertain"
    assert face_status(None, [0]) == "uncertain"


def test_detector_refuses_unverified_model(tmp_path):
    bad = tmp_path / "m.onnx"
    bad.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="sha256"):
        FaceDetector(bad, low=0.5)


@pytest.mark.skipif(not YUNET_MODEL.exists(), reason="YuNet model not downloaded")
def test_real_detector_on_blank_frame():
    det = FaceDetector(YUNET_MODEL, low=0.5)
    f = det.detect(np.full((360, 640, 3), 128, np.uint8), 7)
    assert f.frame == 7 and f.checked and f.count == 0 and f.max_score < 0.5


class FakeDetector:
    id = "fake"

    def detect(self, rgb, frame):
        return FaceFrame(frame=frame, checked=True, max_score=0.9, count=1, largest_area_pct=2.0)


def test_visual_emits_faces_on_the_same_sample_frames(media):
    aid = "sha256:" + "34" * 32
    asset = MediaAsset(asset_id=aid, paths=[str(media["canon25"])], size=1, kind=AssetKind.VIDEO, format="mp4",
                       rate="25", frame_count=25, duration=1.0)
    shot = Shot(shot_id=make_shot_id(aid, 0), asset_id=aid, index=0, src_in=0, src_out=25, rate="25",
                boundary_method="whole_clip", recipe_version="shots@1")
    out = analyze_visual(asset, media["canon25"], [shot], AnalysisConfig(), detector=FakeDetector())
    tech, faces = out
    assert faces["kind"] == "faces"
    assert [f["frame"] for f in faces["payload"]["frames"]] == tech["payload"]["sample_frames"]


def test_nan_max_score_rejected():
    with pytest.raises(ValueError):
        FaceFrame(frame=0, checked=True, max_score=float("nan"))
    with pytest.raises(ValueError):
        FaceFrame(frame=0, checked=True, max_score=-0.1)


def test_duplicate_frames_refused_by_payload():
    a = FaceFrame(frame=1, checked=True, max_score=0.1)
    b = FaceFrame(frame=1, checked=True, max_score=0.9)
    with pytest.raises(ValueError, match="unique"):
        fp(a, b)


@pytest.mark.skipif(not YUNET_MODEL.exists(), reason="YuNet model not downloaded")
def test_bad_input_gives_unchecked():
    det = FaceDetector(YUNET_MODEL, low=0.5)
    f = det.detect(np.full((360, 640), 128, np.uint8), 3)
    assert f.checked is False and f.error == "bad input shape/dtype"
    g = det.detect(np.full((360, 640, 3), 0.5, np.float32), 3)
    assert g.checked is False


def test_default_face_long_edge_is_960():
    assert AnalysisConfig().face_long_edge == 960
