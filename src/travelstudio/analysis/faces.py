"""L1 face presence and size with OpenCV YuNet. Presence only: no recognition, no identity, no face embeddings
(spec §6). Small faces can still be missed even at face_long_edge=960. That residual risk is why `uncertain` exists and why
cloud_faces is an explicit owner switch; both remain the safeguards."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Literal

import numpy as np

from travelstudio.core.models import FaceFrame, FacesPayload
from travelstudio.core.project import YUNET_SHA256

YUNET_ID = "yunet_2023mar"
FaceStatus = Literal["none", "present", "uncertain"]


class FaceDetector:
    id = YUNET_ID

    def __init__(self, model_path: Path, low: float):
        import cv2
        model_path = Path(model_path)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != YUNET_SHA256:
            raise ValueError(f"YuNet model sha256 mismatch ({digest[:12]}…); refusing to run an unverified model")
        self.low = low
        # threshold below `low` so scores between the bands are still reported (they make a shot `uncertain`)
        self._det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold=low * 0.5,
                                              nms_threshold=0.3, top_k=50)

    def detect(self, rgb: np.ndarray, frame: int) -> FaceFrame:
        import cv2
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            return FaceFrame(frame=frame, checked=False, error="bad input shape/dtype")
        try:
            h, w = rgb.shape[:2]
            self._det.setInputSize((w, h))
            _, faces = self._det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except Exception as exc:  # recorded per frame; makes the shot `uncertain`
            return FaceFrame(frame=frame, checked=False, error=f"{type(exc).__name__}: {exc}"[:200])
        if faces is None or len(faces) == 0:
            return FaceFrame(frame=frame, checked=True)
        scores = faces[:, 14]
        strong = faces[scores >= self.low]
        area = float((strong[:, 2] * strong[:, 3]).max() / (w * h) * 100) if len(strong) else 0.0
        return FaceFrame(frame=frame, checked=True, max_score=float(scores.max()), count=int(len(strong)),
                         largest_area_pct=round(area, 3))


def face_status(faces: FacesPayload | None, frames) -> FaceStatus:
    """`none` only when every requested frame was checked without error and scored below `low`."""
    frames = list(frames)
    if faces is None or not frames:
        return "uncertain"
    by = {f.frame: f for f in faces.frames}
    picked = [by.get(n) for n in frames]
    if any(f is not None and f.checked and f.error is None and f.max_score >= faces.high for f in picked):
        return "present"
    if all(f is not None and f.checked and f.error is None and math.isfinite(f.max_score)
           and 0 <= f.max_score < faces.low for f in picked):
        return "none"
    return "uncertain"
