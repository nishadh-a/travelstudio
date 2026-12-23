"""Colour identity (spec §7). Ambiguity is flagged, never guessed; no transform is applied here."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from travelstudio.core.models import ColorInfo, Device, StreamInfo

DJI_INFERENCE_METHOD = "inferred+signalstats"
FLATNESS_RULE = "flatness@1"
_SDR_TRANSFERS = {"bt709", "smpte170m", "bt470bg", "iec61966-2-1", "bt2020-10"}


def bit_depth(pix_fmt: str | None) -> int:
    m = re.search(r"p(\d{2})(le|be)$", pix_fmt or "") or re.search(r"p0(10|12|16)(le|be)?$", pix_fmt or "")
    return int(m.group(1)) if m else 8


def _range(s: StreamInfo) -> str:
    if s.color_range == "pc" or (s.pix_fmt or "").startswith("yuvj"):
        return "full"
    return "limited" if s.color_range == "tv" else "unknown"


def classify_color(s: StreamInfo, device: Device) -> ColorInfo:
    depth, flags = bit_depth(s.pix_fmt), []
    common = dict(primaries=s.color_primaries, transfer=s.color_transfer, matrix=s.color_space, range=_range(s),
                  bit_depth=depth)
    t = s.color_transfer
    if t == "arib-std-b67":
        if s.color_primaries != "bt2020":
            flags.append("hlg_without_bt2020_primaries")
        hdr = "dolby_vision_p8_hlg" if s.dv_profile == 8 else "hlg"
        return ColorInfo(classification="hlg_bt2020", hdr_format=hdr, log_profile="none", confidence=0.95,
                         method="stream_tags", ambiguity_flags=flags, **common)
    if t == "smpte2084":
        return ColorInfo(classification="pq_bt2020", hdr_format="pq", log_profile="none", confidence=0.95,
                         method="stream_tags", **common)
    if t is None or t == "unknown":
        return ColorInfo(classification="unknown", confidence=0.3, method="stream_tags",
                         ambiguity_flags=["missing_color_tags"], **common)
    if t in _SDR_TRANSFERS:
        if device is Device.DJI_POCKET3 and depth >= 10 and t == "bt709":
            return ColorInfo(classification="dji_normal_rec709_10bit", hdr_format="sdr", log_profile="none",
                             confidence=0.9, method=DJI_INFERENCE_METHOD,
                             ambiguity_flags=["10bit_bt709_possible_log"], **common)
        conf, sflags = 0.9, []
        if depth >= 10 and t == "bt709":
            conf, sflags = 0.6, ["10bit_bt709_possible_log"]
        if device is Device.UNKNOWN:
            conf = min(conf, 0.7)
        return ColorInfo(classification="sdr_bt709", hdr_format="sdr", log_profile="none", confidence=conf,
                         method="stream_tags", ambiguity_flags=sflags, **common)
    return ColorInfo(classification="unknown", confidence=0.2, method="stream_tags",
                     ambiguity_flags=[f"unrecognised_transfer:{t}"], **common)


def _with_flag(flags: list[str], flag: str) -> list[str]:
    return flags if flag in flags else flags + [flag]


def apply_flatness_check(color: ColorInfo, stats: dict) -> ColorInfo:
    """Flag DJI clips that look flat like D-Log M (lifted blacks + compressed range). Flags only, never transforms.

    Samples a single mid-clip frame, so dark/foggy frames can mislead; it only flags for owner review.
    """
    if color.classification != "dji_normal_rec709_10bit":
        return color
    if not all(k in (stats or {}) for k in ("YMIN", "YLOW", "YHIGH")):
        return color.model_copy(update={"confidence": min(color.confidence, 0.7),
                                        "ambiguity_flags": _with_flag(color.ambiguity_flags,
                                                                      "flatness_check_unavailable")})
    if stats["YMIN"] >= 120 and (stats["YHIGH"] - stats["YLOW"]) < 450:
        return color.model_copy(update={"confidence": min(color.confidence, 0.5),
                                        "ambiguity_flags": _with_flag(color.ambiguity_flags,
                                                                      "looks_flat_possible_dlogm")})
    return color


def signalstats(path: Path, at_seconds: float, ffmpeg: str = "ffmpeg") -> dict[str, float]:
    """Single-frame luma stats; never raises. Returns {} on any failure (caller flags it)."""
    try:
        proc = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-ss", f"{at_seconds:.3f}", "-i", str(path),
                               "-frames:v", "1", "-vf", "scale=480:-2,signalstats,metadata=print:file=-", "-f", "null",
                               "-"], capture_output=True, text=True, timeout=120)
    except (subprocess.TimeoutExpired, OSError):
        return {}
    if proc.returncode != 0:
        return {}
    stats = {}
    for m in re.finditer(r"lavfi\.signalstats\.(\w+)=([-\d.]+)", proc.stdout):
        stats.setdefault(m.group(1), float(m.group(2)))
    return stats


def classify_photo_color(exif: dict) -> ColorInfo:
    profile = exif.get("ICC_Profile:ProfileDescription")
    if profile:
        return ColorInfo(classification=f"photo:{profile}", confidence=0.8, method="icc_profile")
    return ColorInfo(classification="photo:unknown", confidence=0.3, method="icc_profile",
                     ambiguity_flags=["no_icc_profile"])
