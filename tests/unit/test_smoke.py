import platform

import travelstudio


def test_version():
    assert travelstudio.__version__ == "0.1.0"


def test_native_arm64_interpreter():
    assert platform.machine() == "arm64"


def test_m2_dependencies_import():
    import cv2
    import faster_whisper  # noqa: F401
    import scenedetect     # noqa: F401
    assert hasattr(cv2, "FaceDetectorYN")
    assert int(cv2.__version__.split(".")[0]) >= 4


def test_yunet_model_constants():
    from travelstudio.core.project import YUNET_MODEL, YUNET_SHA256
    assert YUNET_MODEL.name == "face_detection_yunet_2023mar.onnx"
    assert len(YUNET_SHA256) == 64
