"""Synthetic test media for E2 scene tests (never the originals)."""
import subprocess

import cv2
import numpy as np
import pytest

from travelstudio.vfx.scene import source as S


def make_video(path, n=40, w=320, h=240, rate="30000/1001", pan=0.0, seed=1, square=None):
    """Textured gray video; the view pans `pan` px/frame to the right (content moves left). `square`=(x, y, size, vx)
    draws an independently moving bright square."""
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur((rng.random((h + 40, int(w + abs(pan) * n + 80))) * 255).astype(np.uint8), (0, 0), 1.6)
    p = subprocess.Popen([S.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", rate,
                          "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for i in range(n):
        x0 = 40 + pan * i
        M = np.float32([[1, 0, -x0], [0, 1, -20]])
        fr = cv2.warpAffine(big, M, (w, h), flags=cv2.INTER_LINEAR)
        if square:
            sx, sy, sz, vx = square
            cv2.rectangle(fr, (int(sx + vx * i), sy), (int(sx + vx * i) + sz, sy + sz), 255, -1)
        p.stdin.write(np.ascontiguousarray(fr).tobytes())
    p.stdin.close(); assert p.wait() == 0
    return path


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "clip.mp4")
