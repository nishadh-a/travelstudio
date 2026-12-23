import io

import numpy as np
from PIL import Image

from travelstudio.core.config import Privacy
from travelstudio.core.models import FaceFrame, FacesPayload
from travelstudio.inference.payload import encode_jpeg, frames_payload
from travelstudio.inference.policy import check, jpeg_metadata_markers
from travelstudio.inference.types import HttpRequest, Payload

RGB = np.full((720, 1280, 3), 90, np.uint8)


def payload(face="none", kind="frames", parts=None, mime="image/jpeg"):
    return Payload(asset_id="sha256:" + "aa" * 32, shot_id="s", kind=kind, mime=mime,
                   parts=tuple(parts or [encode_jpeg(RGB)]), frame_refs=(0,), face_status=face)


def test_a15a_missing_switches_deny_everything():
    for face in ("none", "present", "uncertain"):
        d = check(Privacy(), payload(face))
        assert not d.allowed and "cloud_vision" in d.reason


def test_a15b_c_faces_blocked_when_cloud_faces_off():
    p = Privacy(cloud_vision=True)
    assert not check(p, payload("present")).allowed
    assert not check(p, payload("uncertain")).allowed


def test_a15d_face_free_allowed_and_faces_allowed_when_switched_on():
    assert check(Privacy(cloud_vision=True), payload("none")).allowed
    assert check(Privacy(cloud_vision=True, cloud_faces=True), payload("uncertain")).allowed


def test_segments_need_their_own_switch():
    seg = payload(kind="segment", parts=[b"\x00\x00\x00\x18ftypisom"], mime="video/mp4")
    assert not check(Privacy(cloud_vision=True), seg).allowed
    assert check(Privacy(cloud_vision=True, cloud_video_segments=True), seg).allowed


def test_a13_metadata_in_payload_is_refused():
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    buf = io.BytesIO()
    Image.fromarray(RGB).save(buf, "JPEG", exif=exif)
    assert "APP1" in jpeg_metadata_markers(buf.getvalue())
    assert not check(Privacy(cloud_vision=True), payload(parts=[buf.getvalue()])).allowed
    buf2 = io.BytesIO()
    Image.fromarray(RGB).save(buf2, "JPEG", comment=b"hello")
    assert "COM" in jpeg_metadata_markers(buf2.getvalue())


def test_a13_reencode_strips_exif_and_gps():
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    exif[0x8825] = {1: "N", 2: (18.0, 31.0, 0.0)}      # GPS IFD
    buf = io.BytesIO()
    Image.fromarray(RGB).save(buf, "JPEG", exif=exif)
    clean = encode_jpeg(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    assert jpeg_metadata_markers(clean) == [] and b"TestCam" not in clean and b"Exif" not in clean
    assert max(Image.open(io.BytesIO(clean)).size) == 512


def test_png_and_unknown_mime_refused():
    assert not check(Privacy(cloud_vision=True), payload(mime="image/png")).allowed


def test_frames_payload_face_status_and_order():
    faces = FacesPayload(detector="x", low=0.5, high=0.8, frames=[FaceFrame(frame=f, checked=True) for f in (3, 9)])
    p = frames_payload("sha256:" + "aa" * 32, "s", {9: RGB, 3: RGB}, faces, 512)
    assert p.frame_refs == (3, 9) and len(p.parts) == 2 and p.face_status == "none"
    assert frames_payload("sha256:" + "aa" * 32, "s", {3: RGB, 4: RGB}, faces, 512).face_status == "uncertain"


def test_payload_hash_and_request_repr():
    assert payload().payload_hash == payload().payload_hash
    assert payload("present").payload_hash == payload("none").payload_hash      # hash covers bytes, not the label
    r = HttpRequest(url="https://x", body=b"{}", headers={"x-goog-api-key": "SECRET"})
    assert "SECRET" not in repr(r)


# ---- hardening: structural bypass probes ----
import urllib.error  # noqa: E402

import pytest  # noqa: E402

from travelstudio.inference import types as inf_types  # noqa: E402

ON = Privacy(cloud_vision=True, cloud_faces=True, cloud_video_segments=True)


def _jpeg(**kw):
    buf = io.BytesIO()
    Image.fromarray(RGB).save(buf, "JPEG", **kw)
    return buf.getvalue()


def _seg(marker, body):
    return b"\xff" + bytes([marker]) + (len(body) + 2).to_bytes(2, "big") + body


def _denied(parts, kind="frames", mime="image/jpeg", refs=None):
    p = Payload(asset_id="sha256:" + "aa" * 32, shot_id="s", kind=kind, mime=mime, parts=tuple(parts),
                frame_refs=tuple(range(len(parts))) if refs is None else refs, face_status="none")
    return not check(ON, p).allowed


def test_zero_parts_denied():
    assert _denied([])


def test_kind_mime_pairing_exact():
    jpg, mp4 = encode_jpeg(RGB), b"\x00\x00\x00\x18ftypisom"
    assert _denied([jpg], mime="text/plain")
    assert _denied([mp4], kind="frames", mime="video/mp4")
    assert _denied([jpg], kind="segment", mime="image/jpeg")
    assert _denied([jpg], mime="IMAGE/JPEG")
    assert not _denied([jpg])


def test_parts_frame_refs_mismatch_denied():
    assert _denied([encode_jpeg(RGB)], refs=(0, 1))


def test_com_after_sos_denied():
    j = _jpeg()
    assert j[-2:] == b"\xff\xd9"
    evil = j[:-2] + _seg(0xFE, b"secret") + j[-2:]
    assert "COM" in jpeg_metadata_markers(evil)
    assert _denied([evil])


def test_app2_between_progressive_scans_denied():
    j = _jpeg(progressive=True)
    first = j.find(b"\xff\xda")
    second = j.find(b"\xff\xda", first + 2)
    assert second > 0
    evil = j[:second] + _seg(0xE2, b"ICC_PROFILE\x00gps") + j[second:]
    assert "APP2" in jpeg_metadata_markers(evil)
    assert _denied([evil])
    assert jpeg_metadata_markers(j) == []         # the untouched progressive file is clean


def test_trailing_bytes_after_eoi_denied():
    assert _denied([_jpeg() + b"Exif-ish trailing"])


def test_truncated_and_degenerate_jpegs_denied():
    assert _denied([b"\xff\xd8"])
    assert _denied([b"\xff\xd8\xff\xd9"])
    assert _denied([_jpeg()[:-2]])


def test_app0_length_overrun_denied():
    j = _jpeg()
    evil = j[:2] + b"\xff\xe0\xff\xff" + j[4:]
    assert _denied([evil])


def test_jfif_with_thumbnail_denied():
    j = _jpeg()
    assert j[2:4] == b"\xff\xe0" and j[6:11] == b"JFIF\x00"
    body = bytes(j[6:6 + 14])
    body = body[:12] + b"\x02\x02" + b"\x00" * 12
    evil = j[:2] + _seg(0xE0, body) + j[2 + 2 + int.from_bytes(j[4:6], "big"):]
    assert "APP0-nonJFIF" in jpeg_metadata_markers(evil)
    assert _denied([evil])


@pytest.mark.parametrize("size", [(64, 48), (333, 777), (1280, 720), (4000, 3000), (1, 1)])
def test_encode_jpeg_passes_strict_validator(size):
    w, h = size
    rgb = np.random.default_rng(1).integers(0, 255, (h, w, 3), dtype=np.uint8)
    out = encode_jpeg(rgb)
    assert jpeg_metadata_markers(out) == []
    assert not _denied([out])


def test_mp4_requires_ftyp_and_rejects_location_boxes():
    ok = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 16
    assert not _denied([ok], kind="segment", mime="video/mp4")
    assert _denied([b"\x00\x00\x00\x18moovisom" + b"\x00" * 16], kind="segment", mime="video/mp4")
    for sig in (b"loci", b"udta", b"\xa9xyz", b"keys", b"meta", b"ISO6709", b"location"):
        assert _denied([ok + sig + b"\x00"], kind="segment", mime="video/mp4"), sig


def test_transport_refuses_http():
    with pytest.raises(ValueError):
        inf_types.UrllibTransport().send(HttpRequest(url="http://x", body=b"{}"), 1.0)


def test_transport_does_not_follow_redirects(monkeypatch):
    assert inf_types._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://evil") is None
    seen = {}

    class FakeOpener:
        def open(self, req, timeout):
            raise urllib.error.HTTPError(req.full_url, 302, "Found", {}, io.BytesIO(b"moved"))

    def fake_build(*handlers):
        seen["handlers"] = handlers
        return FakeOpener()

    monkeypatch.setattr(inf_types.urllib.request, "build_opener", fake_build)
    r = inf_types.UrllibTransport().send(HttpRequest(url="https://x", body=b"{}"), 1.0)
    assert r.status == 302 and inf_types._NoRedirect in seen["handlers"]
