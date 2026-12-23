from travelstudio.color.hlg_lut import write_cube
from travelstudio.core.models import Device, StreamInfo
from travelstudio.ingest.color import classify_color
from travelstudio.ingest.probe import parse_streams, primary_video, run_ffprobe, summarize_video
from travelstudio.ingest.proxy import ProxyError, generate_proxy, proxy_filter, validate_lrf


def _summary(path):
    fp = run_ffprobe(path)
    return summarize_video(parse_streams(fp), fp["format"])


def test_lrf_accepted_when_it_matches(media):
    check = validate_lrf(media["dji"], _summary(media["dji"]), media["dji_lrf"])
    assert check.ok, check.checks
    assert check.checks["frame_count_equal"] is True and check.checks["alignment_min_ncc"] >= 0.9


def test_lrf_rejected_on_frame_count(media):
    check = validate_lrf(media["dji_bad"], _summary(media["dji_bad"]), media["dji_bad_lrf"])
    assert not check.ok and check.checks["frame_count_equal"] is False


def test_generate_hlg_proxy_rotated_sdr_same_frames(media, tmp_path):
    s = _summary(media["iphone_hlg"])
    color = classify_color(s["stream"], Device.IPHONE)
    lut = write_cube(tmp_path / "hlg.cube", size=17)
    out = tmp_path / "p.mp4"
    info = generate_proxy(media["iphone_hlg"], out, color, lut, expected_frames=s["frame_count"])
    v = primary_video(parse_streams(run_ffprobe(out)))
    assert (v.width, v.height) == (720, 1280)                 # rotation baked, long edge 1280
    assert v.color_transfer == "bt709" and v.color_primaries == "bt709" and v.rotation == 0
    assert v.frame_count == s["frame_count"] and info["transform"] == "hlg2sdr@1"
    assert not (tmp_path / "p.partial.mp4").exists()


def test_frame_mismatch_raises_and_leaves_nothing(media, tmp_path):
    s = _summary(media["canon25"])
    color = classify_color(s["stream"], Device.CANON_R7)
    out = tmp_path / "c.mp4"
    try:
        generate_proxy(media["canon25"], out, color, None, expected_frames=s["frame_count"] + 1)
    except ProxyError:
        pass
    else:
        raise AssertionError("expected ProxyError")
    assert not out.exists() and not (tmp_path / "c.partial.mp4").exists()


def test_filter_chain_choice():
    hlg = classify_color(StreamInfo(index=0, codec_type="video", color_transfer="arib-std-b67",
                                    color_primaries="bt2020"), Device.IPHONE)
    assert "lut3d=file=" in proxy_filter(hlg, "/l.cube")
    sdr = classify_color(StreamInfo(index=0, codec_type="video", color_transfer="bt709"), Device.CANON_R7)
    assert "lut3d" not in proxy_filter(sdr, "/l.cube")


# ---- review fixes ----
import subprocess  # noqa: E402

from travelstudio.ingest.proxy import _ff_escape  # noqa: E402


def _lavfi(path, src, size, codec, frames, pix=None):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"{src}{'=' if '=' not in src else ':'}s={size}:r=30:d=10",
            "-frames:v", str(frames), "-c:v", codec]
    if pix:
        args += ["-pix_fmt", pix]
    args += ["-f", "mp4", str(path)]
    subprocess.run(args, check=True, capture_output=True)
    return path


def test_ff_escape_two_levels():
    assert _ff_escape("a b,c:d'e[f];g") == "a b\\,c\\\\:d\\\\\\'e\\[f\\]\\;g"


def test_proxy_with_awkward_lut_path(media, tmp_path):
    s = _summary(media["iphone_hlg"])
    color = classify_color(s["stream"], Device.IPHONE)
    lut = write_cube(tmp_path / "lut dir, x:y's [a];b" / "hlg.cube", size=17)
    info = generate_proxy(media["iphone_hlg"], tmp_path / "p.mp4", color, lut, expected_frames=s["frame_count"])
    assert info["frame_count"] == s["frame_count"]


def test_dark_lrf_accepted(tmp_path):
    o = _lavfi(tmp_path / "o.mp4", "color=c=black", "1080x1920", "libx265", 30, "yuv420p10le")
    l = _lavfi(tmp_path / "o.LRF", "color=c=black", "720x1280", "libx264", 30, "yuv420p")
    check = validate_lrf(o, _summary(o), l)
    assert check.ok, check.checks
    assert check.checks["alignment_low_contrast_samples"] >= 1


def test_one_frame_lrf_accepted(tmp_path):
    o = _lavfi(tmp_path / "o.mp4", "testsrc2", "1080x1920", "libx265", 1, "yuv420p10le")
    l = _lavfi(tmp_path / "o.LRF", "testsrc2", "720x1280", "libx264", 1, "yuv420p")
    check = validate_lrf(o, _summary(o), l)
    assert check.ok, check.checks


def test_lrf_with_different_content_rejected_on_ncc(tmp_path):
    o = _lavfi(tmp_path / "o.mp4", "testsrc2", "1080x1920", "libx264", 30, "yuv420p")
    l = _lavfi(tmp_path / "o.LRF", "color=c=red", "720x1280", "libx264", 30, "yuv420p")
    check = validate_lrf(o, _summary(o), l)
    assert not check.ok
    assert all(v is True for k, v in check.checks.items()
               if k not in ("alignment_min_ncc", "alignment_low_contrast_samples")), check.checks


def test_small_source_not_upscaled(tmp_path):
    src = _lavfi(tmp_path / "s.mp4", "testsrc2", "480x854", "libx264", 20, "yuv420p")
    s = _summary(src)
    info = generate_proxy(src, tmp_path / "p.mp4", None, None, expected_frames=s["frame_count"])
    v = primary_video(parse_streams(run_ffprobe(tmp_path / "p.mp4")))
    assert (v.width, v.height) == (480, 854) and info["frame_count"] == s["frame_count"]


# ---- GPS / metadata privacy ------------------------------------------------------------------------------------
import json  # noqa: E402
import subprocess  # noqa: E402

from travelstudio.core.privacy import PRIVATE_KEY  # noqa: E402
from travelstudio.ingest.proxy import strip_metadata  # noqa: E402

_GEO = "+48.8500+102.2900/"


def _tagged_source(path, fmt_flags=()):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=1",
                    "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-metadata", f"location={_GEO}", "-metadata", f"com.apple.quicktime.location.ISO6709={_GEO}",
                    "-movflags", "use_metadata_tags", *fmt_flags, str(path)], check=True, capture_output=True)
    return path


def _private_tags(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json",
                          "-show_streams", "-show_format", str(path)], check=True, capture_output=True, text=True)
    d = json.loads(out.stdout)
    tags = dict(d["format"].get("tags", {}))
    for s in d["streams"]:
        tags.update({f"s{s['index']}:{k}": v for k, v in s.get("tags", {}).items()})
    return {k: v for k, v in tags.items() if PRIVATE_KEY.search(k) or PRIVATE_KEY.search(str(v))}


def _frames(path):
    return primary_video(parse_streams(run_ffprobe(path))).frame_count


def test_generate_proxy_strips_gps_tags(tmp_path):
    src = _tagged_source(tmp_path / "src.mov")
    assert _private_tags(src), "fixture must really carry a location tag"
    out = tmp_path / "p.mp4"
    generate_proxy(src, out, None, None, expected_frames=_frames(src))
    assert _private_tags(out) == {}


def test_strip_metadata_removes_tags_keeps_frames(tmp_path):
    src = _tagged_source(tmp_path / "src.mov")
    old = tmp_path / "old.mp4"   # the pre-fix behaviour: ffmpeg copies global metadata
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-c:v", "libx264", "-c:a", "aac",
                    "-movflags", "+faststart", str(old)], check=True, capture_output=True)
    assert _private_tags(old), "old-behaviour proxy must carry the leak"
    n = _frames(old)
    strip_metadata(old, "ffmpeg", "ffprobe")
    assert _private_tags(old) == {} and _frames(old) == n
    assert not (tmp_path / "old.partial.mp4").exists()
