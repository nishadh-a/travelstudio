import shutil
import subprocess
from fractions import Fraction

import numpy as np

from travelstudio.analysis.frames import expected_frames, iter_frames, read_audio, read_frames, sample_step

FF = shutil.which("ffmpeg") or "ffmpeg"


def ramp_clip(path, n=40, rate="30"):
    """Frame i is uniform grey 6*i, so a decoded frame identifies its own index."""
    data = b"".join(bytes([6 * i]) * (64 * 48) for i in range(n))
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x48",
                    "-r", rate, "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)],
                   input=data, check=True)
    return path


def test_sample_step():
    assert sample_step(Fraction(30000, 1001), 2) == 15
    assert sample_step(Fraction(120), 2) == 60
    assert sample_step(Fraction(1), 2) == 1


def test_expected_frames_grid_pairs_extras():
    assert expected_frames(40, 10, [], pairs=True) == [0, 1, 10, 11, 20, 21, 30, 31]
    assert expected_frames(40, 10, [5], pairs=True) == [0, 1, 5, 6, 10, 11, 20, 21, 30, 31]
    assert expected_frames(12, None, [3, 11, 50], pairs=False) == [3, 11]
    assert expected_frames(11, 10, [], pairs=True) == [0, 1, 10]          # no pair beyond the last frame


def test_iter_frames_maps_exact_indices(tmp_path):
    clip = ramp_clip(tmp_path / "ramp.mp4")
    got = dict(iter_frames(clip, 40, 10, [5], pairs=True, long_edge=64, ffmpeg=FF))
    assert sorted(got) == [0, 1, 5, 6, 10, 11, 20, 21, 30, 31]
    for n, rgb in got.items():
        assert abs(float(rgb.mean()) - 6 * n) < 3, n


def test_read_frames_arbitrary_list(tmp_path):
    clip = ramp_clip(tmp_path / "ramp.mp4")
    got = read_frames(clip, [33, 2, 17], long_edge=32, ffmpeg=FF)
    assert sorted(got) == [2, 17, 33] and max(got[17].shape[:2]) == 32
    assert abs(float(got[33].mean()) - 198) < 3


def test_read_audio(tmp_path, media):
    assert read_audio(ramp_clip(tmp_path / "silent.mp4"), ffmpeg=FF) is None
    a = read_audio(media["canon25"], sr=16000, ffmpeg=FF)
    assert a is not None and a.dtype == np.float32 and 14000 < a.size < 20000


def test_iter_frames_close_early_kills_ffmpeg(tmp_path, monkeypatch):
    from travelstudio.analysis import frames as fm
    clip = tmp_path / "long.mp4"          # many large frames: ffmpeg is still mid-decode when we close
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x480:r=30:d=40",
                    "-c:v", "libx264", "-qp", "0", str(clip)], check=True)
    procs = []
    real = subprocess.Popen

    def spy(*a, **k):
        p = real(*a, **k)
        procs.append(p)
        return p

    monkeypatch.setattr(fm.subprocess, "Popen", spy)
    gen = iter_frames(clip, 1200, 1, long_edge=64, ffmpeg=FF)
    n, _ = next(gen)
    assert n == 0
    gen.close()
    assert len(procs) == 1 and procs[0].poll() is not None
