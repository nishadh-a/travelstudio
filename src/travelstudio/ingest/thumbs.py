"""Thumbnails. Video thumbs come from the SDR proxy (already rotated); photos via macOS sips (CR3/HEIC/JPEG)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageOps

from travelstudio.core.atomic import atomic_output

THUMB_RECIPE = "thumbs@1"
_LONG_EDGE = "scale='if(gt(iw,ih),320,-2)':'if(gt(iw,ih),-2,320)'"


def _ffmpeg_frame(src: Path, t: float, dst: Path, ffmpeg: str) -> Path:
    with atomic_output(dst) as tmp:
        proc = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{max(t, 0):.3f}", "-i", str(src),
                               "-frames:v", "1", "-vf", _LONG_EDGE, "-q:v", "4", str(tmp)],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"thumbnail failed: {proc.stderr.strip()[:200]}")
    return dst


def video_thumbs(proxy: Path, duration: float, out_dir: Path, short_id: str, ffmpeg: str = "ffmpeg") -> dict[str, str]:
    """Each mark is independent: clamped inside the clip, retried once at t=0, skipped on failure.
    Raises RuntimeError only if no mark produced a frame."""
    marks = {"start": 0.1, "mid": 0.5, "end": 0.9}
    limit = max(0.0, duration - 0.1)
    outs: dict[str, str] = {}
    last_err: Exception | None = None
    for k, f in marks.items():
        dst = out_dir / f"{short_id}_{k}.jpg"
        for t in (min(duration * f, limit), 0.0):
            try:
                outs[k] = str(_ffmpeg_frame(proxy, t, dst, ffmpeg))
                break
            except RuntimeError as e:
                last_err = e
    if not outs:
        raise RuntimeError(f"no thumbnail produced for {proxy}: {last_err}")
    return outs


def photo_thumb(src: Path, dst: Path, sips: str = "sips") -> str:
    with atomic_output(dst) as tmp:
        proc = subprocess.run([sips, "-s", "format", "jpeg", "-Z", "320", str(src), "--out", str(tmp)],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"sips failed: {(proc.stderr or proc.stdout).strip()[:200]}")
        # sips does not bake EXIF orientation into pixels; do it here so thumbs are upright.
        with Image.open(tmp) as im:
            fixed = ImageOps.exif_transpose(im)
            fixed.load()
        fixed.save(tmp, format="JPEG", quality=88)
    return str(dst)


def animation_thumb(src: Path, dst: Path, ffmpeg: str = "ffmpeg") -> str:
    return str(_ffmpeg_frame(src, 0.0, dst, ffmpeg))
