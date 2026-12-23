from PIL import Image

from travelstudio.core.models import AssetKind, AssetStatus, Device, MediaAsset
from travelstudio.ingest.thumbs import photo_thumb, video_thumbs
from travelstudio.review.contact_sheet import write_contact_sheet


def test_video_thumbs(media, tmp_path):
    outs = video_thumbs(media["dji"], 2.0, tmp_path, "abc")
    assert sorted(outs) == ["end", "mid", "start"]
    with Image.open(outs["mid"]) as im:
        assert max(im.size) == 320


def test_photo_thumb_via_sips(media, tmp_path):
    out = photo_thumb(media["jpeg"], tmp_path / "p.jpg")
    with Image.open(out) as im:
        assert max(im.size) <= 320


def test_contact_sheet_escapes_and_links(tmp_path):
    a = MediaAsset(asset_id="sha256:" + "e" * 64, paths=["/in/<x>.mp4"], size=1, kind=AssetKind.VIDEO,
                   format="x", device=Device.UNKNOWN, status=AssetStatus.EXCLUDED, status_reason="r",
                   flags=["needs_owner_review"])
    thumb = tmp_path / "thumbs" / "t.jpg"
    thumb.parent.mkdir()
    thumb.write_bytes(b"x")
    html = write_contact_sheet([a], {a.asset_id: {"mid": str(thumb)}}, tmp_path / "reviews" / "cs.html", "Pilot")
    text = html.read_text()
    assert "&lt;x&gt;.mp4" in text and "../thumbs/t.jpg" in text and "needs_owner_review" in text


def test_video_thumbs_short_clip_overstated_duration(tmp_path):
    from tests.conftest import make_clip
    clip = make_clip(tmp_path / "short.mp4", size="320x240", seconds=0.4, audio=False)
    outs = video_thumbs(clip, 0.6, tmp_path / "t", "s")
    assert len(outs) >= 1


def test_video_thumbs_missing_proxy_raises(tmp_path):
    import pytest
    with pytest.raises(RuntimeError):
        video_thumbs(tmp_path / "nope.mp4", 2.0, tmp_path / "t", "x")


def test_contact_sheet_url_quotes_paths(tmp_path):
    a = MediaAsset(asset_id="sha256:" + "f" * 64, paths=["/in/a.mp4"], size=1, kind=AssetKind.VIDEO,
                   format="x", device=Device.UNKNOWN, status=AssetStatus.EXCLUDED)
    thumb = tmp_path / "a b#c" / "t.jpg"
    thumb.parent.mkdir()
    thumb.write_bytes(b"x")
    text = write_contact_sheet([a], {a.asset_id: {"mid": str(thumb)}}, tmp_path / "cs.html", "P").read_text()
    assert "a%20b%23c" in text
    assert 'class="f"' not in text


def test_photo_thumb_bakes_exif_orientation(tmp_path):
    src = tmp_path / "o.jpg"
    im = Image.new("RGB", (64, 32), "red")
    exif = Image.Exif()
    exif[0x0112] = 6
    im.save(src, exif=exif)
    out = photo_thumb(src, tmp_path / "o_thumb.jpg")
    with Image.open(out) as t:
        assert t.height > t.width
