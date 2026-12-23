"""UploadPolicy (spec §6, R4): fail-closed. The gateway calls check() before any network adapter is reached."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from PIL import Image

from travelstudio.core.config import Privacy
from travelstudio.inference.types import Payload

POLICY_VERSION = "upload_policy@1"
_MP4_PRIVATE = (b"udta", b"loci", b"\xa9xyz", b"keys", b"meta", b"ISO6709", b"location")
_EMBEDDED = (b"Exif\x00\x00", b"http://ns.adobe.com/xap/", b"<x:xmpmeta")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def jpeg_metadata_markers(b: bytes) -> list[str]:
    """Walk the WHOLE JPEG stream. Empty list = clean. Anything unexpected is reported (fail-closed)."""
    if b[:2] != b"\xff\xd8":
        return ["not_jpeg"]
    found: list[str] = []
    n, i = len(b), 2
    sof = sos = False
    while True:
        if i + 2 > n:
            return found + ["truncated"]
        if b[i] != 0xFF:
            return found + ["corrupt"]
        m = b[i + 1]
        if m == 0xFF:                              # fill byte before a marker
            i += 1
            continue
        if m == 0xD9:                              # EOI: must be last two bytes, after a frame and a scan
            if i + 2 != n:
                found.append("trailing-bytes")
            if not (sof and sos):
                found.append("corrupt")
            break
        if m in (0x00, 0x01, 0xD8) or 0xD0 <= m <= 0xD7:
            return found + ["corrupt"]
        if i + 4 > n:
            return found + ["truncated"]
        seg = int.from_bytes(b[i + 2:i + 4], "big")
        if seg < 2 or i + 2 + seg > n:
            return found + ["corrupt"]
        if 0xE1 <= m <= 0xEF:
            found.append(f"APP{m - 0xE0}")
        elif m == 0xFE:
            found.append("COM")
        elif m == 0xE0:
            body = b[i + 4:i + 2 + seg]
            if not (seg == 16 and body[:5] == b"JFIF\x00" and body[12] == 0 and body[13] == 0):
                found.append("APP0-nonJFIF")
        elif 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            sof = True
        i += 2 + seg
        if m == 0xDA:                              # SOS: skip entropy-coded data to the next real marker
            if not sof:
                return found + ["corrupt"]
            sos = True
            while True:
                j = b.find(b"\xff", i)
                if j < 0 or j + 2 > n:
                    return found + ["truncated"]
                nxt = b[j + 1]
                if nxt == 0x00 or 0xD0 <= nxt <= 0xD7:
                    i = j + 2
                    continue
                i = j
                break
    if any(sig in b for sig in _EMBEDDED):
        found.append("embedded-metadata-signature")
    return found


def _decodable(b: bytes) -> bool:
    try:
        Image.open(io.BytesIO(b)).verify()
        return True
    except Exception:
        return False


def switch_decision(privacy: Privacy, kind: str, face_status: str) -> Decision:
    """The privacy-switch part of check(): cloud_vision, per-kind switch, faces. No payload inspection, so it can
    predict decisions (dry-run estimate) without bytes. check() always applies it in full."""
    if not privacy.cloud_vision:
        return Decision(False, "cloud_vision disabled")
    if kind == "segment" and not privacy.cloud_video_segments:
        return Decision(False, "cloud_video_segments disabled")
    if face_status != "none" and not privacy.cloud_faces:
        return Decision(False, f"faces {face_status} and cloud_faces disabled")
    return Decision(True, "allowed")


TEXT_MAX_BYTES = 400_000
_TEXT_REFUSE = (
    ("file path", re.compile(r"(?:/Users/|/home/|/private/|/Volumes/|[A-Za-z]:\\\\)")),
    ("e-mail address", re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,24}")),
    ("coordinates", re.compile(r"[-+]?\d{1,3}\.\d{4,}\s*[,;/ ]\s*[-+]?\d{1,3}\.\d{4,}")),
    ("full asset hash", re.compile(r"\b[0-9a-f]{64}\b")),
)


def _check_text(payload: Payload) -> Decision:
    """Text payloads (P1): derived catalog text only. UTF-8, bounded, and refused if it carries a file path, an e-mail
    address, coordinates or a full asset hash (clip ids use a 16-hex prefix)."""
    if payload.mime != "text/plain":
        return Decision(False, "unsupported kind/mime")
    if not payload.parts:
        return Decision(False, "empty payload")
    if payload.frame_refs or payload.face_status != "none":
        return Decision(False, "text payload with frame refs or faces")
    if any(not isinstance(p, (bytes, bytearray)) for p in payload.parts):
        return Decision(False, "payload part is not bytes")
    if sum(len(p) for p in payload.parts) > TEXT_MAX_BYTES:    # before any pattern scan (bounded work)
        return Decision(False, "text payload too large")
    for part in payload.parts:
        try:
            text = bytes(part).decode("utf-8")
        except UnicodeDecodeError:
            return Decision(False, "text payload is not utf-8")
        for what, rx in _TEXT_REFUSE:
            if rx.search(text):
                return Decision(False, f"{what} in text payload")
    return Decision(True, "allowed")


def check(privacy: Privacy, payload: Payload) -> Decision:
    sw = switch_decision(privacy, payload.kind, payload.face_status)
    if not sw.allowed:
        return sw
    if payload.kind == "text":
        return _check_text(payload)
    if (payload.kind, payload.mime) not in (("frames", "image/jpeg"), ("segment", "video/mp4")):
        return Decision(False, "unsupported kind/mime")
    if not payload.parts:
        return Decision(False, "empty payload")
    if payload.kind == "frames" and len(payload.parts) != len(payload.frame_refs):
        return Decision(False, "parts/frame_refs mismatch")
    for part in payload.parts:
        if not isinstance(part, (bytes, bytearray)):
            return Decision(False, "payload part is not bytes")
        part = bytes(part)
        if payload.mime == "image/jpeg":
            bad = jpeg_metadata_markers(part)
            if bad:
                return Decision(False, f"metadata in payload: {','.join(bad)}")
            if not _decodable(part):
                return Decision(False, "undecodable jpeg")
        else:
            if part[4:8] != b"ftyp":
                return Decision(False, "not an mp4 (no ftyp box)")
            if any(sig in part for sig in _MP4_PRIVATE):
                return Decision(False, "location/metadata box in video payload")
    return Decision(True, "allowed")
