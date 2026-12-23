"""Synthetic media fixtures built with FFmpeg/PIL. No personal media is ever committed."""
from __future__ import annotations

import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

FF = shutil.which("ffmpeg") or "ffmpeg"


def _run(args):
    try:
        subprocess.run(args, check=True, capture_output=True, timeout=300)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"{args[0]} failed: {e.stderr.decode(errors='replace')[-800:]}") from e


def make_clip(path: Path, *, size="1080x1920", rate="30000/1001", seconds=2, codec="h264", hlg=False,
              rotation=None, audio=True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = round(seconds * Fraction(rate))  # d=<seconds> alone truncates NTSC (2 s @ 29.97 -> 59 frames)
    args = [FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={seconds + 1}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=f=440:d={seconds + 1}"]
    if codec == "hevc10":
        x265 = "log-level=error"
        if hlg:
            x265 += ":colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"
        args += ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", x265, "-tag:v", "hvc1"]
        if hlg:
            args += ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc"]
        else:
            args += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    else:
        args += ["-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    if audio:
        args += ["-c:a", "aac", "-shortest"]
    args += ["-frames:v", str(n_frames)]
    target = path if rotation is None else path.with_name("norot_" + path.name)
    if path.suffix.upper() == ".LRF":  # ffmpeg has no muxer for .LRF; it is an MP4 container
        args += ["-f", "mp4"]
    _run(args + [str(target)])
    if rotation is not None:
        _run([FF, "-nostdin", "-v", "error", "-y", "-display_rotation:v", str(rotation), "-i", str(target),
              "-c", "copy", str(path)])
        target.unlink()
    return path


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("media")
    m: dict[str, Path] = {}
    m["dji"] = make_clip(d / "DJI_20250313110519_0137_D.MP4", codec="hevc10")
    m["dji_lrf"] = make_clip(d / "DJI_20250313110519_0137_D.LRF", size="720x1280")
    m["dji_bad"] = make_clip(d / "DJI_20250313110600_0138_D.MP4", seconds=3, codec="hevc10")
    m["dji_bad_lrf"] = make_clip(d / "DJI_20250313110600_0138_D.LRF", size="720x1280", seconds=1)
    m["iphone_hlg"] = make_clip(d / "IMG_0001.MOV", size="1920x1080", rate="30", seconds=1, codec="hevc10",
                                hlg=True, rotation=-90)
    m["canon25"] = make_clip(d / "081A0001.MP4", size="1920x1080", rate="25", seconds=1)
    no_video = d / "DJI_20000101000000_0300_D.MP4"
    _run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac", str(no_video)])
    m["no_video"] = no_video
    Image.new("RGB", (64, 48), (200, 30, 30)).save(d / "IMG_0002.JPG", quality=90)
    m["jpeg"] = d / "IMG_0002.JPG"
    frames = [Image.new("RGB", (32, 32), c) for c in [(255, 0, 0), (0, 255, 0)]]
    frames[0].save(d / "anim.gif", save_all=True, append_images=frames[1:])
    m["gif"] = d / "anim.gif"
    (d / "IMG_O0002.AAE").write_text('<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"></plist>')
    m["aae"] = d / "IMG_O0002.AAE"
    (d / ".DS_Store").write_bytes(b"\0")
    m["_dir"] = d
    return m


@pytest.fixture(scope="session", autouse=True)
def _isolated_inference_cache_session(tmp_path_factory):
    # Module/session fixtures (e.g. the integration `pilot`/`analysed`) are set up before function-scoped autouse
    # fixtures, so isolate the cache for the whole session too; monkeypatch is function-scoped, hence os.environ.
    old = os.environ.get("TS_CACHE_ROOT")
    os.environ["TS_CACHE_ROOT"] = str(tmp_path_factory.getbasetemp() / "inference_cache")
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TS_CACHE_ROOT", None)
        else:
            os.environ["TS_CACHE_ROOT"] = old


@pytest.fixture(autouse=True)
def _isolated_inference_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("TS_CACHE_ROOT", str(tmp_path_factory.getbasetemp() / "inference_cache"))
