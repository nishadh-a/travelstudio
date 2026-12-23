"""Frame and audio access on proxies. Proxies keep the original frame count (M1 A4), so frame indices are
source-exact. Decoding uses ffmpeg `select` on the frame number with passthrough timing, so output frame k is the
k-th wanted index (verified 2025-03-20)."""
from __future__ import annotations

import io
import os
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


def sample_step(rate: Fraction, fps: int) -> int:
    return max(1, round(Fraction(rate) / fps))


def expected_frames(n_frames: int, step: int | None, extras, pairs: bool) -> list[int]:
    want: set[int] = set()
    if step:
        for n in range(0, n_frames, step):
            want.add(n)
            if pairs and n + 1 < n_frames:
                want.add(n + 1)
    for n in extras:
        if 0 <= n < n_frames:
            want.add(n)
            if pairs and n + 1 < n_frames:
                want.add(n + 1)
    return sorted(want)


def select_expr(step: int | None, extras, pairs: bool) -> str:
    terms = []
    if step:
        terms.append(f"not(mod(n\\,{step}))")
        if pairs:
            terms.append(f"not(mod(n-1\\,{step}))")     # n=0 -> mod(-1,S) = -1 -> false
    for n in extras:
        terms.append(f"eq(n\\,{n})")
        if pairs:
            terms.append(f"eq(n\\,{n + 1})")
    return "select='" + "+".join(terms) + "'"


def _scale(long_edge: int) -> str:
    L = int(long_edge)                                   # never upscale
    return f"scale=w='if(gt(iw,ih),min({L},iw),-2)':h='if(gt(iw,ih),-2,min({L},ih))'"


_IEND = b"IEND\xaeB`\x82"
_DECODE_TIMEOUT_S = 3600


def iter_frames(src: Path, n_frames: int, step: int | None, extras=(), pairs: bool = False, long_edge: int = 640,
                ffmpeg: str = "ffmpeg") -> Iterator[tuple[int, np.ndarray]]:
    """Stream wanted frames as ffmpeg produces them (PNGs on a pipe, split on the IEND chunk)."""
    extras = list(extras)
    want = expected_frames(n_frames, step, extras, pairs)
    if not want:
        return
    vf = f"{select_expr(step, [e for e in extras if 0 <= e < n_frames], pairs)},{_scale(long_edge)},format=rgb24"
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-an", "-vf", vf, "-fps_mode", "passthrough",
           "-f", "image2pipe", "-vcodec", "png", "-"]
    deadline = time.monotonic() + _DECODE_TIMEOUT_S
    with tempfile.TemporaryFile() as err:                # file, not a pipe: no stderr deadlock
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL)
        try:
            buf = b""
            count = 0
            while True:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"ffmpeg frame decode timed out after {_DECODE_TIMEOUT_S}s")
                chunk = os.read(proc.stdout.fileno(), 1 << 20)
                if not chunk:
                    break
                buf += chunk
                while True:
                    i = buf.find(_IEND)
                    if i < 0:
                        break
                    png, buf = buf[:i + len(_IEND)], buf[i + len(_IEND):]
                    if count >= len(want):
                        raise RuntimeError(f"frame mapping mismatch for {Path(src).name}: "
                                           f"wanted {len(want)}, decoded more")
                    with Image.open(io.BytesIO(png)) as im:
                        arr = np.asarray(im.convert("RGB"))
                    n = want[count]
                    count += 1
                    yield n, arr
            try:
                rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as e:
                raise RuntimeError("ffmpeg frame decode timed out") from e
            if rc != 0:
                err.seek(0)
                raise RuntimeError(f"ffmpeg frame decode failed: {err.read().decode(errors='replace')[-400:]}")
            if count != len(want):
                raise RuntimeError(f"frame mapping mismatch for {Path(src).name}: wanted {len(want)}, decoded {count}")
        finally:
            if proc.poll() is None:                      # consumer stopped early, or an error: no orphan ffmpeg
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
            proc.wait()


def read_frames(src: Path, frames, long_edge: int = 512, ffmpeg: str = "ffmpeg") -> dict[int, np.ndarray]:
    frames = sorted(set(int(f) for f in frames))
    if not frames:
        return {}
    return dict(iter_frames(src, frames[-1] + 1, None, frames, pairs=False, long_edge=long_edge, ffmpeg=ffmpeg))


_NO_AUDIO = ("does not contain any stream", "matches no streams", "Output file is empty")


def read_audio(src: Path, sr: int = 16000, ffmpeg: str = "ffmpeg") -> np.ndarray | None:
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=3600)
    if r.returncode != 0:
        if any(s in r.stderr.decode(errors="replace") for s in _NO_AUDIO):
            return None
        raise RuntimeError(f"ffmpeg audio decode failed: {r.stderr.decode(errors='replace')[-400:]}")
    a = np.frombuffer(r.stdout, dtype="<f4").astype(np.float32)
    return a if a.size else None
