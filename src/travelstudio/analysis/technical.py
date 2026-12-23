"""L0 technical metrics on decoded proxy frames (8-bit SDR) and on shot audio."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np


def _gray(rgb: np.ndarray, long_edge: int | None = None) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if long_edge and max(g.shape) > long_edge:
        s = long_edge / max(g.shape)
        g = cv2.resize(g, (max(1, round(g.shape[1] * s)), max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return g


def frame_metrics(rgb: np.ndarray) -> dict:
    import cv2
    gray = _gray(rgb)
    g = gray.astype(np.float32)
    resid = g - cv2.GaussianBlur(g, (3, 3), 0)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    flat = mag <= np.percentile(mag, 20)
    return {"sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "exposure": float(g.mean()),
            "clip_low": float((gray <= 16).mean() * 100), "clip_high": float((gray >= 235).mean() * 100),
            "noise": float(resid[flat].std()) if flat.any() else None}


def flow_vector(a_rgb: np.ndarray, b_rgb: np.ndarray, long_edge: int) -> tuple[float, float, float]:
    import cv2
    a, b = _gray(a_rgb, long_edge), _gray(b_rgb, long_edge)
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return float(np.median(f[..., 0])), float(np.median(f[..., 1])), float(np.hypot(f[..., 0], f[..., 1]).mean())


def shake_score(motion) -> float | None:
    if len(motion) < 3:
        return None
    v = np.array([[m.dx, m.dy] for m in motion], dtype=np.float64)
    jitter = float(np.linalg.norm(np.diff(v, axis=0), axis=1).mean())
    return float(1.0 - np.exp(-jitter / 2.0))


def rms_db_window(audio: np.ndarray, sr: int, t: float, half: float = 0.25) -> float | None:
    seg = audio[max(0, int((t - half) * sr)): max(0, int((t + half) * sr))]
    if seg.size == 0:
        return None
    return float(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9))


_LUFS = re.compile(r"I:\s+(-?inf|-?\d+(?:\.\d+)?) LUFS")
_SIL_START = re.compile(r"silence_start: (-?\d+(?:\.\d+)?)")
_SIL_DUR = re.compile(r"silence_duration: (\d+(?:\.\d+)?)")


def audio_shot_stats(src: Path, start_s: float, dur_s: float, ffmpeg: str = "ffmpeg") -> tuple[float | None, float | None]:
    if dur_s <= 0:
        return None, None
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-ss", f"{start_s:.6f}", "-t", f"{dur_s:.6f}", "-i", str(src), "-vn",
           "-af", "ebur128=framelog=quiet,silencedetect=n=-45dB:d=0.3", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return None, None
    found = _LUFS.findall(r.stderr)
    lufs = None if not found or "inf" in found[-1] else float(found[-1])
    durs = [float(x) for x in _SIL_DUR.findall(r.stderr)]
    starts = [float(x) for x in _SIL_START.findall(r.stderr)]
    silence = sum(durs) + (max(0.0, dur_s - starts[-1]) if len(starts) > len(durs) else 0.0)
    return lufs, min(100.0, 100.0 * silence / dur_s)
