"""Media QA by measurement: never trust a tool's "complete"; count frames, measure pixels and loudness.

- `probe` counts decoded frames (`-count_frames`), not container metadata.
- `location_tags` looks at format and stream TAGS only: `chroma_location` is a stream field about chroma siting,
  not location metadata. Keys are matched with the shared fail-closed PRIVATE_KEY pattern.
- `psnr_rgba_over_grey` composites both images over mid grey first, so colour under alpha 0 does not count
  (the Blender pass comparison).
- `join_seamless` is the reel 3 rule: the diff across a join must be < 2x the median diff inside + 0.5.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from travelstudio.core.privacy import PRIVATE_KEY

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
PSNR_CAP = 99.0
TIMEOUT_S = 600


def _run(args: list[str]) -> subprocess.CompletedProcess:
    p = subprocess.run(args, capture_output=True, timeout=TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(args[0]).name} failed: {p.stderr.decode(errors='replace')[-800:]}")
    return p


def _f(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def probe(path: Path) -> dict:
    d = json.loads(_run([FFPROBE, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json",
                         str(path)]).stdout)
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        raise ValueError(f"{path}: no video stream")
    frames = int(v["nb_read_frames"]) if str(v.get("nb_read_frames", "")).isdigit() else None
    return {
        "width": int(v["width"]), "height": int(v["height"]),
        "fps": v.get("r_frame_rate"), "avg_fps": v.get("avg_frame_rate"),
        "frames": frames,
        "video_s": _f(v.get("duration")) or _f(d.get("format", {}).get("duration")),
        "audio_s": _f(a.get("duration")) if a else None,
        "audio_codec": a.get("codec_name") if a else None,
        "sample_rate": int(a["sample_rate"]) if a and a.get("sample_rate") else None,
        "tags": {"format": dict(d.get("format", {}).get("tags", {})),
                 "streams": [dict(s.get("tags", {})) for s in streams]},
    }


def location_tags(p: dict) -> bool:
    """True if any format or stream TAG key looks like location metadata (fail closed: over-matching is fine)."""
    tags = p.get("tags", {})
    keys = list(tags.get("format", {})) + [k for s in tags.get("streams", []) for k in s]
    return any(PRIVATE_KEY.search(str(k)) for k in keys)


def frames_rgb(path: Path, w: int, h: int, select: Union[Sequence[int], str, None] = None) -> np.ndarray:
    """Decode to (n, h, w, 3) uint8. `select`: frame indices or an ffmpeg select expression."""
    vf = []
    if select is not None:
        expr = select if isinstance(select, str) else "+".join(f"eq(n\\,{int(i)})" for i in select)
        vf.append(f"select='{expr}'")
    vf.append(f"scale={w}:{h}:flags=area")
    raw = _run([FFMPEG, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", ",".join(vf),
                "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    n = len(raw) // (w * h * 3)
    if n * w * h * 3 != len(raw):
        raise RuntimeError(f"{path}: decoded {len(raw)} bytes, not a whole number of {w}x{h} frames")
    return np.frombuffer(raw, np.uint8).reshape(n, h, w, 3)


def black_frames(arr: np.ndarray, thr: float = 8) -> list[int]:
    m = arr.reshape(arr.shape[0], -1).astype(np.float32).mean(axis=1)
    return [int(i) for i in np.nonzero(m < thr)[0]]


def frozen_frames(arr: np.ndarray, thr: float = 0.05) -> list[int]:
    """Indices i >= 1 whose mean absolute difference to frame i-1 is below `thr` (code values)."""
    a = arr.astype(np.float32)
    d = np.abs(a[1:] - a[:-1]).reshape(len(a) - 1, -1).mean(axis=1)
    return [int(i) + 1 for i in np.nonzero(d < thr)[0]]


def clip_pct(arr: np.ndarray) -> dict:
    """Percent of pixels with any channel at the top (255) / all channels at the bottom (0)."""
    a = np.asarray(arr)
    px = a.reshape(-1, a.shape[-1])
    return {"high": float((px >= 255).any(axis=1).mean() * 100), "low": float((px <= 0).all(axis=1).mean() * 100)}


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.uint8:
        return x.astype(np.float64) / 255.0
    if x.dtype == np.uint16:
        return x.astype(np.float64) / 65535.0
    return x.astype(np.float64)


def iter_rgb48(path: Path, first: Optional[int] = None, count: Optional[int] = None):
    """Yield (h, w, 3) uint16 frames ONE AT A TIME from an ffmpeg pipe (frames `first`..`first+count-1` when given).
    Whole-clip decoding of two 340-frame 1080x1920 rgb48 clips needed ~8 GB and exhausted a 16 GB Mac (2025-03-24)."""
    p = probe(Path(path))
    w, h = int(p["width"]), int(p["height"])
    vf = ["-vf", f"select='between(n\\,{int(first)}\\,{int(first) + int(count) - 1})'"] if first is not None else []
    size = w * h * 6
    proc = subprocess.Popen([FFMPEG, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", *vf,
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf:
                break
            if len(buf) != size:
                raise RuntimeError(f"{path}: truncated rgb48 frame ({len(buf)} of {size} bytes)")
            yield np.frombuffer(buf, "<u2").reshape(h, w, 3)
        if proc.wait(timeout=TIMEOUT_S) != 0:
            raise RuntimeError(f"{path}: ffmpeg failed: {proc.stderr.read().decode(errors='replace')[-300:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB on a 0..1 scale (uint8 is divided by 255; floats are taken as 0..1). Identical -> 99.0."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    mse = float(np.mean((_unit(a) - _unit(b)) ** 2))
    if mse == 0:
        return PSNR_CAP
    return min(PSNR_CAP, 10 * math.log10(1.0 / mse))


def psnr_rgba_over_grey(a_rgba: np.ndarray, b_rgba: np.ndarray, grey: float = 0.5) -> float:
    def over(x):
        x = _unit(x)
        alpha = x[..., 3:4]
        return x[..., :3] * alpha + grey * (1 - alpha)
    return psnr(over(a_rgba), over(b_rgba))


def join_seamless(arr: np.ndarray, j: int, window: int = 5) -> dict:
    """Is the join before frame `j` invisible? across = diff(j-1, j); inside = median of the neighbouring diffs."""
    if not 2 <= j <= len(arr) - 2:
        raise ValueError(f"join {j} needs at least two frames on each side (have {len(arr)})")
    a = arr.astype(np.float32)
    diff = lambda i: float(np.abs(a[i] - a[i - 1]).mean())   # diff between frame i-1 and i
    across = diff(j)
    near = [diff(i) for i in range(max(1, j - window), min(len(a), j + window + 1)) if i != j]
    inside = float(np.median(near))
    return {"seamless": across < 2 * inside + 0.5, "across": across, "inside": inside}


_I = re.compile(r"I:\s+(-?[\d.]+|-inf)\s+LUFS")
_TP = re.compile(r"True peak:\s+Peak:\s+(-?[\d.]+|-inf)\s+dBFS")


def loudness(path: Path) -> tuple[Optional[float], Optional[float]]:
    """(integrated LUFS, true peak dBTP) of the first audio stream via ebur128; (None, None) without audio."""
    has_audio = json.loads(_run([FFPROBE, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                 "-of", "json", str(path)]).stdout).get("streams")
    if not has_audio:
        return None, None
    err = _run([FFMPEG, "-nostdin", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
                "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr.decode(errors="replace")
    summary = err[err.rfind("Summary:"):] if "Summary:" in err else err
    i, tp = _I.search(summary), _TP.search(summary)
    if not i or not tp:
        raise RuntimeError(f"{path}: could not parse ebur128 summary")
    return float(i.group(1)), float(tp.group(1))
