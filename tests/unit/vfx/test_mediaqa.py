import json
import subprocess

import numpy as np
import pytest

from tests.conftest import FF, make_clip
from travelstudio.vfx import mediaqa as Q

SIZE = "320x240"


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("mq") / "testsrc.mp4", size=SIZE, seconds=2)


@pytest.fixture(scope="module")
def frames(clip):
    return Q.frames_rgb(clip, 160, 120)


def test_probe_measures_frames_and_audio(clip):
    p = Q.probe(clip)
    assert (p["width"], p["height"], p["fps"], p["frames"]) == (320, 240, "30000/1001", 60)
    assert p["video_s"] == pytest.approx(60 * 1001 / 30000, abs=0.02)
    assert p["audio_codec"] == "aac" and p["sample_rate"] > 0 and p["audio_s"] > 1.9
    assert set(p["tags"]) == {"format", "streams"}


def test_probe_without_audio(tmp_path):
    p = Q.probe(make_clip(tmp_path / "silent.mp4", size=SIZE, seconds=1, audio=False))
    assert p["audio_s"] is None and p["audio_codec"] is None and p["sample_rate"] is None


def test_location_tags_ignores_chroma_location(clip):
    p = Q.probe(clip)
    raw = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(clip)],
                                    capture_output=True, text=True, check=True).stdout)
    assert any("chroma_location" in s for s in raw["streams"])            # the trap is really there
    assert Q.location_tags(p) is False


def test_location_tags_detects_a_location_tag(clip, tmp_path):
    out = tmp_path / "gps.mov"
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-i", str(clip), "-c", "copy",
                    "-metadata", "location=+48.8583+102.2947/", str(out)], check=True, capture_output=True)
    assert Q.location_tags(Q.probe(out)) is True


def test_frames_rgb_shape_and_select(clip, frames):
    assert frames.shape == (60, 120, 160, 3) and frames.dtype == np.uint8
    sel = Q.frames_rgb(clip, 160, 120, select=[0, 10, 59])
    assert sel.shape[0] == 3
    assert np.array_equal(sel[1], frames[10]) and np.array_equal(sel[2], frames[59])


def test_inserted_black_segment_is_detected(tmp_path):
    out = tmp_path / "with_black.mp4"
    lav = (f"testsrc2=s={SIZE}:r=30:d=1[a];color=c=black:s={SIZE}:r=30:d=0.5[b];"
           f"testsrc2=s={SIZE}:r=30:d=1[c];[a][b][c]concat=n=3:v=1:a=0,format=yuv420p")
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", lav, "-c:v", "libx264", str(out)],
                   check=True, capture_output=True)
    arr = Q.frames_rgb(out, 160, 120)
    assert arr.shape[0] == 75
    assert Q.black_frames(arr) == list(range(30, 45))


def test_frozen_frames_and_clip_pct(frames):
    arr = frames[:10].copy()
    arr[5] = arr[4]
    assert Q.frozen_frames(arr) == [5]
    white = np.full((2, 4, 4, 3), 255, np.uint8); white[1] = 128
    c = Q.clip_pct(white)
    assert c["high"] == pytest.approx(50.0) and c["low"] == 0.0


def test_psnr(frames):
    assert Q.psnr(frames[0], frames[0]) == 99.0
    assert Q.psnr(frames[0].astype(np.float32) / 255, frames[0].astype(np.float32) / 255) == 99.0
    assert 0 < Q.psnr(frames[0], frames[30]) < 40
    with pytest.raises(ValueError):
        Q.psnr(frames[0], frames[0][:10])


def test_psnr_rgba_over_grey_ignores_colour_under_zero_alpha():
    a = np.zeros((8, 8, 4), np.uint8); b = a.copy()
    a[..., :3] = 255; b[..., :3] = 0                                     # differ only where alpha = 0
    assert Q.psnr_rgba_over_grey(a, b) == 99.0
    a[..., 3] = 255; b[..., 3] = 255
    assert Q.psnr_rgba_over_grey(a, b) < 10


def test_join_seamless(frames):
    same = Q.join_seamless(frames, 30)                                   # two halves of one clip
    assert same["seamless"] is True
    spliced = np.concatenate([frames[:30], 255 - frames[30:]])           # a cut to different material
    other = Q.join_seamless(spliced, 30)
    assert other["seamless"] is False and other["across"] > 2 * other["inside"] + 0.5
    with pytest.raises(ValueError):
        Q.join_seamless(frames, 0)


def test_loudness(clip, tmp_path):
    lufs, tp = Q.loudness(clip)
    assert -40 < lufs < 0 and -20 < tp <= 1.0
    assert Q.loudness(make_clip(tmp_path / "mute.mp4", size=SIZE, seconds=1, audio=False)) == (None, None)


# --- 2025-03-24: whole-clip rgb48 decoding of a 340-frame 1080x1920 pair took ~8 GB and exhausted a 16 GB Mac ----
def test_iter_rgb48_streams_frames_and_selects_a_window(tmp_path):
    import types
    clip = make_clip(tmp_path / "c.mov", size="64x48", seconds=1, audio=False)
    it = Q.iter_rgb48(clip)
    assert isinstance(it, types.GeneratorType)                     # lazy: one frame in memory at a time
    frames = list(it)
    assert len(frames) == 30 and frames[0].shape == (48, 64, 3) and frames[0].dtype == np.uint16
    win = list(Q.iter_rgb48(clip, first=10, count=5))
    assert len(win) == 5 and np.array_equal(win[0], frames[10]) and np.array_equal(win[4], frames[14])


def test_psnr_scales_uint16_as_16_bit():
    a = np.full((2, 2, 3), 65535, np.uint16)
    b = a.copy(); b[0, 0, 0] = 0
    assert Q.psnr(a, a) == Q.PSNR_CAP
    assert abs(Q.psnr(a, b) - 10 * np.log10(12)) < 1e-6        # mse = 1/12 on the 0..1 scale
