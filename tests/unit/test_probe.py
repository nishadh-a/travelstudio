import shutil
from fractions import Fraction

import pytest

from travelstudio.core.project import default_tools
from travelstudio.ingest.probe import (parse_streams, primary_video, run_exiftool_batch, run_ffprobe, scrub_ffprobe,
                                       split_private, summarize_video, ToolError)


def test_ffprobe_rotation_and_display_dims(media):
    fp = run_ffprobe(media["iphone_hlg"])
    s = summarize_video(parse_streams(fp), fp["format"])
    assert s["rotation"] == -90
    assert (s["width"], s["height"]) == (1920, 1080)
    assert (s["display_width"], s["display_height"]) == (1080, 1920)
    assert s["rate"] == Fraction(30) and s["frame_count"] == 30 and s["vfr"] is False


def test_ffprobe_ntsc(media):
    fp = run_ffprobe(media["dji"])
    v = primary_video(parse_streams(fp))
    assert v.rate == Fraction(30000, 1001) and v.pix_fmt == "yuv420p10le" and v.frame_count == 60


def test_no_video_stream(media):
    fp = run_ffprobe(media["no_video"])
    assert summarize_video(parse_streams(fp), fp["format"]) is None


def test_ffprobe_error_on_garbage(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"\0" * 100)
    with pytest.raises(ToolError):
        run_ffprobe(bad)


def test_exiftool_batch(media):
    out = run_exiftool_batch([media["jpeg"], media["canon25"]], default_tools().exiftool)
    assert out[str(media["jpeg"])]["File:FileType"] == "JPEG"
    assert str(media["canon25"]) in out


def test_split_private():
    pub, gps = split_private({"EXIF:Make": "Apple", "Composite:GPSLatitude": 22.3, "Composite:GPSLongitude": 114.2,
                              "QuickTime:LocationInformation": "x", "EXIF:GPSAltitude": 5})
    assert pub == {"EXIF:Make": "Apple"}
    assert gps == {"lat": 22.3, "lon": 114.2, "alt": None}


def test_scrub_ffprobe():
    fp = {"format": {"tags": {"com.apple.quicktime.location.ISO6709": "+22.3+114.2/", "encoder": "x"}},
          "streams": [{"tags": {"location": "y", "handler_name": "h"}}]}
    clean = scrub_ffprobe(fp)
    assert clean["format"]["tags"] == {"encoder": "x"}
    assert clean["streams"][0]["tags"] == {"handler_name": "h"}


def test_na_durations():
    fp = {"format": {"duration": "N/A"},
          "streams": [{"index": 0, "codec_type": "video", "codec_name": "hevc", "width": 10, "height": 10,
                       "duration": "", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"}]}
    s = summarize_video(parse_streams(fp), fp["format"])
    assert s["duration"] is None


def test_exiftool_unicode_path(media, tmp_path):
    p = tmp_path / "Café_台北.jpg"
    shutil.copy(media["jpeg"], p)
    out = run_exiftool_batch([p], default_tools().exiftool)
    assert str(p) in out


def test_exiftool_chunking(media):
    out = run_exiftool_batch([media["jpeg"], media["canon25"]], default_tools().exiftool, chunk=1)
    assert str(media["jpeg"]) in out and str(media["canon25"]) in out


def test_missing_ffprobe_binary(media):
    with pytest.raises(ToolError):
        run_ffprobe(media["jpeg"], ffprobe="/nonexistent/ffprobe")


def test_split_private_wider():
    drop = ["XMP:AbsoluteAltitude", "XMP:RelativeAltitude", "IPTC:City", "XMP:Country", "XMP:State",
            "Keys:LocationName", "QuickTime:GPSCoordinates"]
    keep = ["EXIF:Make", "EXIF:Model", "QuickTime:Encoder", "EXIF:DateTimeOriginal"]
    pub, gps = split_private({k: "x" for k in drop + keep})
    assert set(pub) == set(keep) and gps is None


def _vs(idx, codec, **kw):
    d = {"index": idx, "codec_type": "video", "codec_name": codec, "width": 100, "height": 100}
    d.update(kw)
    return d


def test_primary_video_selection():
    thumb = _vs(0, "mjpeg", disposition={"attached_pic": 1})
    assert primary_video(parse_streams({"streams": [thumb, _vs(1, "hevc")]})).codec_name == "hevc"
    real = _vs(0, "mjpeg", nb_frames="100", avg_frame_rate="30/1", r_frame_rate="30/1")
    assert primary_video(parse_streams({"streams": [real]})).index == 0
    assert primary_video(parse_streams({"streams": [thumb]})) is None


def test_vfr_and_zero_frames():
    def summ(r, a, nb="10"):
        fp = {"streams": [_vs(0, "hevc", r_frame_rate=r, avg_frame_rate=a, nb_frames=nb)]}
        return summarize_video(parse_streams(fp), {})
    assert summ("600/19", "109900/3667")["vfr"] is True
    assert summ("30000/1001", "30000/1001")["vfr"] is False
    assert summ("30/1", "30/1", nb="0")["frame_count"] is None
    assert parse_streams({"streams": [{"codec_type": "audio"}]})[0].index == 0
