"""Payloads are re-encoded from decoded pixels, so no source metadata (EXIF/XMP/GPS/ICC) can survive."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from travelstudio.analysis.faces import face_status
from travelstudio.inference.types import Payload


def encode_jpeg(rgb: np.ndarray, long_edge: int = 512, quality: int = 85) -> bytes:
    im = Image.fromarray(np.ascontiguousarray(rgb)).convert("RGB")
    im.thumbnail((long_edge, long_edge), Image.LANCZOS)        # never upscales
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)        # fresh image: no exif/icc/comment
    return buf.getvalue()


def frames_payload(asset_id: str, shot_id: str, frames: dict, faces, long_edge: int) -> Payload:
    order = sorted(frames)
    return Payload(asset_id=asset_id, shot_id=shot_id, kind="frames", mime="image/jpeg",
                   parts=tuple(encode_jpeg(frames[n], long_edge) for n in order), frame_refs=tuple(order),
                   face_status=face_status(faces, order))
