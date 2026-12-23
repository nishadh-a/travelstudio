"""ffprobe / exiftool wrappers. Raw outputs are kept (minus private fields) for later re-parsing."""
from __future__ import annotations

import copy
from fractions import Fraction
import json
import subprocess
from pathlib import Path

from travelstudio.core.models import StreamInfo
from travelstudio.core.privacy import PRIVATE_KEY
from travelstudio.core.rational import parse_rate


class ToolError(RuntimeError):
    pass


def tool_version(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return "unknown"


def run_ffprobe(path: Path, ffprobe: str = "ffprobe") -> dict:
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    except subprocess.TimeoutExpired as e:
        raise ToolError(f"ffprobe timed out for {Path(path).name}") from e
    except OSError as e:
        raise ToolError(f"ffprobe could not run for {Path(path).name}: {e}") from e
    if proc.returncode != 0:
        raise ToolError(f"ffprobe failed for {Path(path).name}: {proc.stderr.strip()[:300]}")
    try:
        return json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as e:
        raise ToolError(f"ffprobe returned invalid JSON for {Path(path).name}: {e}") from e


def run_exiftool_batch(paths: list[Path], exiftool: str, chunk: int = 200) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(paths), chunk):
        batch = [str(p) for p in paths[i:i + chunk]]
        try:
            proc = subprocess.run([exiftool, "-j", "-G", "-n", "-api", "largefilesupport=1", "-q", "-q",
                                   "-charset", "filename=utf8", "-@", "-"],
                                  input="\n".join(batch), capture_output=True, encoding="utf-8", errors="replace",
                                  timeout=900)
        except subprocess.TimeoutExpired as e:
            raise ToolError("exiftool timed out") from e
        except OSError as e:
            raise ToolError(f"exiftool could not run: {e}") from e
        if not proc.stdout.strip():
            if proc.returncode != 0:
                raise ToolError(f"exiftool failed: {proc.stderr.strip()[:300]}")
            continue
        try:
            items = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise ToolError(f"exiftool returned invalid JSON: {e}") from e
        for item in items:
            out[item["SourceFile"]] = item
    return out


def split_private(exif: dict) -> tuple[dict, dict | None]:
    public = {k: v for k, v in exif.items() if not PRIVATE_KEY.search(k)}
    lat, lon = exif.get("Composite:GPSLatitude"), exif.get("Composite:GPSLongitude")
    if lat is None or lon is None:
        return public, None
    return public, {"lat": lat, "lon": lon, "alt": exif.get("Composite:GPSAltitude")}


def scrub_ffprobe(fp: dict) -> dict:
    clean = copy.deepcopy(fp)
    for holder in [clean.get("format", {})] + clean.get("streams", []):
        tags = holder.get("tags")
        if isinstance(tags, dict):
            holder["tags"] = {k: v for k, v in tags.items() if not PRIVATE_KEY.search(k)}
    return clean


def _f(x):
    try:
        if x is None or x == "" or x == "N/A":
            return None
        return float(x)
    except (ValueError, TypeError):
        return None


def _rate(value):
    if not value or str(value).startswith("0/"):
        return None
    try:
        return parse_rate(value)
    except ValueError:
        return None


def parse_streams(fp: dict) -> list[StreamInfo]:
    out = []
    for i, s in enumerate(fp.get("streams", [])):
        side = s.get("side_data_list") or []
        rotation = next((int(round(float(sd["rotation"]))) for sd in side if "rotation" in sd), 0)
        dv = next((int(sd["dv_profile"]) for sd in side if "dv_profile" in sd), None)
        is_video = s.get("codec_type") == "video"
        nb = s.get("nb_frames")
        out.append(StreamInfo(
            index=s.get("index", i), codec_type=s.get("codec_type", "unknown"), codec_name=s.get("codec_name"),
            width=s.get("width"), height=s.get("height"), pix_fmt=s.get("pix_fmt"),
            rate=_rate(s.get("r_frame_rate")) if is_video else None,
            avg_rate=_rate(s.get("avg_frame_rate")) if is_video else None,
            frame_count=int(nb) if nb and str(nb).isdigit() and int(nb) > 0 else None,
            duration=_f(s.get("duration")),
            sample_rate=int(s["sample_rate"]) if s.get("sample_rate") else None, channels=s.get("channels"),
            color_primaries=s.get("color_primaries"), color_transfer=s.get("color_transfer"),
            color_space=s.get("color_space"), color_range=s.get("color_range"),
            rotation=rotation, dv_profile=dv,
            attached_pic=bool((s.get("disposition") or {}).get("attached_pic")),
        ))
    return out


def primary_video(streams: list[StreamInfo]) -> StreamInfo | None:
    for s in streams:
        if s.codec_type == "video" and not s.attached_pic and s.codec_name not in ("mjpeg", "png") and s.width:
            return s
    for s in streams:
        if (s.codec_type == "video" and not s.attached_pic and s.width
                and ((s.frame_count or 0) > 1 or s.avg_rate)):
            return s
    return None


def summarize_video(streams: list[StreamInfo], fmt: dict) -> dict | None:
    v = primary_video(streams)
    if v is None:
        return None
    quarter = abs(v.rotation) % 180 == 90
    dw, dh = (v.height, v.width) if quarter else (v.width, v.height)
    duration = v.duration if v.duration is not None else _f(fmt.get("duration"))
    vfr = bool(v.rate and v.avg_rate and abs(v.rate - v.avg_rate) / v.rate > Fraction(5, 1000))
    return {"rate": v.rate, "frame_count": v.frame_count, "duration": duration, "width": v.width,
            "height": v.height, "display_width": dw, "display_height": dh, "rotation": v.rotation, "vfr": vfr,
            "stream": v}
