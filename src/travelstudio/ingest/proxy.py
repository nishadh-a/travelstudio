"""Editorial proxies (spec §5.7, amendment 7). An LRF is reused only after every check passes."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from travelstudio.color.hlg_lut import LUT_ID
from travelstudio.core.atomic import atomic_output
from travelstudio.core.models import ColorInfo
from travelstudio.ingest.probe import parse_streams, primary_video, run_ffprobe, summarize_video

PROXY_RECIPE = "proxy@1"
_LOW_STD = 2.0
_LOW_MAD = 4.0


def _scale(long_edge: int = 1280) -> str:
    return f"scale=w='if(gt(iw,ih),{long_edge},-2)':h='if(gt(iw,ih),-2,{long_edge})'"


def _ff_escape(p) -> str:
    """Escape a path for use as a filter option value (two levels: option parser, then filtergraph)."""
    v = "".join("\\" + c if c in "\\':" else c for c in str(p))
    return "".join("\\" + c if c in "\\'[],;" else c for c in v)
_TAGS = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
_NCC_THRESHOLD = 0.9


class ProxyError(RuntimeError):
    pass


@dataclass
class LrfCheck:
    ok: bool
    checks: dict = field(default_factory=dict)


def gray_frame(path: Path, t: float, ffmpeg: str = "ffmpeg", size: int = 64) -> np.ndarray | None:
    try:
        proc = _gray_run(ffmpeg, path, t, size)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or len(proc.stdout) != size * size:
        return None
    return np.frombuffer(proc.stdout, dtype=np.uint8).astype(float).reshape(size, size)


def _gray_run(ffmpeg, path, t, size):
    return subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-ss", f"{max(t, 0):.4f}", "-i", str(path),
                           "-map", "0:v:0", "-frames:v", "1", "-vf", f"scale={size}:{size}:flags=area,format=gray",
                           "-f", "rawvideo", "-"], capture_output=True, timeout=120)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    if denom == 0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float((a * b).sum() / denom)


def validate_lrf(orig_path: Path, orig: dict, lrf_path: Path, ffprobe: str = "ffprobe",
                 ffmpeg: str = "ffmpeg") -> LrfCheck:
    checks: dict = {}
    try:
        fp = run_ffprobe(lrf_path, ffprobe)
    except Exception as exc:
        return LrfCheck(False, {"probe_error": str(exc)[:200]})
    lrf = summarize_video(parse_streams(fp), fp.get("format", {}))
    if lrf is None:
        return LrfCheck(False, {"decodable": False})
    checks["decodable"] = lrf["stream"].codec_name in ("h264", "hevc")
    checks["aspect_equal"] = abs(orig["display_width"] / orig["display_height"]
                                 - lrf["display_width"] / lrf["display_height"]) < 0.01
    checks["rotation_equal"] = orig["rotation"] == lrf["rotation"]
    checks["rate_equal"] = orig["rate"] == lrf["rate"]
    checks["frame_count_equal"] = (orig["frame_count"] is not None and orig["frame_count"] == lrf["frame_count"])
    frame = 1 / float(orig["rate"]) if orig["rate"] else 0.05
    checks["duration_within_1_frame"] = abs((orig["duration"] or 0) - (lrf["duration"] or 0)) <= frame + 1e-6
    scores = []
    low = 0
    if all(checks.values()):
        dur = orig["duration"] or 0
        last = max(0.0, (orig["frame_count"] - 1) / float(orig["rate"])) if orig["rate"] else 0.0
        times = sorted({round(min(max(t, 0.0), last), 4) for t in (0.0, dur / 2, dur - 2 * frame)})
        for t in times:
            a, b = gray_frame(orig_path, t, ffmpeg), gray_frame(lrf_path, t, ffmpeg)
            if a is None or b is None:
                scores.append(0.0)
            elif a.std() <= _LOW_STD and b.std() <= _LOW_STD:
                low += 1
                scores.append(1.0 if float(np.abs(a - b).mean()) <= _LOW_MAD else 0.0)
            else:
                scores.append(ncc(a, b))
        checks["alignment_low_contrast_samples"] = low
    checks["alignment_min_ncc"] = round(min(scores), 4) if scores else None
    ok = all(v is True for k, v in checks.items()
             if k not in ("alignment_min_ncc", "alignment_low_contrast_samples")) and bool(scores) \
        and min(scores) >= _NCC_THRESHOLD
    return LrfCheck(ok, checks)


EDIT_CLASSIFICATIONS = ("hlg_bt2020",)
EDIT_HDR_FORMATS = ("hlg", "dolby_vision_p8_hlg")


def wants_edit_transform(color: ColorInfo | None) -> bool:
    """Only classified HLG / DV8-HLG clips get an hlg2sdr edit proxy (@3 by default). SDR, DJI provisional Rec.709 (even with its
    possible-log flag), PQ and unknown are never transformed: they reuse their analysis proxy as the edit proxy."""
    return color is not None and color.classification in EDIT_CLASSIFICATIONS and color.hdr_format in EDIT_HDR_FORMATS


def proxy_filter(color: ColorInfo | None, lut_path, long_edge: int = 1280) -> str:
    _SCALE = _scale(long_edge)
    if color is not None and color.hdr_format in ("hlg", "dolby_vision_p8_hlg"):
        return ("scale=in_color_matrix=bt2020:in_range=tv:out_range=pc,format=rgb48le,"
                f"lut3d=file={_ff_escape(lut_path)}:interp=tetrahedral,"
                f"{_SCALE}:out_color_matrix=bt709:out_range=tv,format=yuv420p,{_TAGS}")
    return f"{_SCALE},format=yuv420p,{_TAGS}"


def generate_proxy(src: Path, dst: Path, color: ColorInfo | None, lut_path, expected_frames: int | None,
                   ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe", lut_id: str = LUT_ID, *,
                   max_long_edge: int = 1280, crf: int = 20) -> dict:
    """The proxy recipe. `max_long_edge` / `crf` exist for render.vertical's higher-resolution intermediates (the
    same filter chain - colour transform, LUT, rotation - at another size); the defaults are the proxy@1 values."""
    is_hlg = color is not None and color.hdr_format in ("hlg", "dolby_vision_p8_hlg")
    if is_hlg and lut_path is None:
        raise ProxyError("HLG source needs the hlg2sdr LUT")
    sv = primary_video(parse_streams(run_ffprobe(src, ffprobe)))
    vmap = f"0:{sv.index}" if sv is not None else "0:v:0"
    long_edge = max_long_edge
    if sv is not None and sv.width and sv.height:
        long_edge = min(max_long_edge, max(sv.width, sv.height))
    with atomic_output(Path(dst)) as tmp:
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(src), "-map", vmap, "-map", "0:a:0?",
               "-vf", proxy_filter(color, lut_path, long_edge), "-fps_mode", "passthrough",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
               "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
               "-map_metadata", "-1", "-map_chapters", "-1",   # privacy: never copy source GPS/location tags
               "-movflags", "+faststart", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        if proc.returncode != 0:
            raise ProxyError(f"ffmpeg failed: {proc.stderr.strip()[:300]}")
        v = primary_video(parse_streams(run_ffprobe(tmp, ffprobe)))
        if v is None:
            raise ProxyError("proxy has no video stream")
        if expected_frames is not None and v.frame_count != expected_frames:
            raise ProxyError(f"proxy frame count {v.frame_count} != original {expected_frames}")
    return {"transform": lut_id if is_hlg else None, "frame_count": v.frame_count, "path": str(dst)}


def strip_metadata(path: Path, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> None:
    """Remux an existing proxy in place with every global/stream metadata tag and chapter dropped (GPS privacy)."""
    path = Path(path)
    before = primary_video(parse_streams(run_ffprobe(path, ffprobe)))
    if before is None:
        raise ProxyError("cannot strip metadata: no video stream")
    with atomic_output(path) as tmp:
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(path), "-map", "0", "-c", "copy",
               "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        if proc.returncode != 0:
            raise ProxyError(f"ffmpeg failed: {proc.stderr.strip()[:300]}")
        after = primary_video(parse_streams(run_ffprobe(tmp, ffprobe)))
        if after is None or after.frame_count != before.frame_count:
            raise ProxyError(f"frame count changed on metadata strip: "
                             f"{before.frame_count} -> {after.frame_count if after else None}")
