"""Shot boundaries (spec §6 L0): FFmpeg scdet + PySceneDetect content detector, merged; rational frame indices.

Raw camera takes have no edit cuts; content detectors over-fire on motion and exposure changes, so a cut needs
both detectors to agree. Long takes stay whole shots; sub-shot beats come from L1 salience.
"""
from __future__ import annotations

import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from travelstudio.core.models import Shot, make_shot_id

SHOTS_RECIPE = "shots@1"
SCDET_THRESHOLD = 10.0
CONTENT_THRESHOLD = 27.0
_SCD_TIME = re.compile(r"lavfi\.scd\.time=([0-9.]+)")


def scdet_cuts(src: Path, rate: Fraction, ffmpeg: str = "ffmpeg", threshold: float = SCDET_THRESHOLD) -> list[int]:
    # sc_pass=1 drops non-cut frames, so `frame:` counts passed frames only; use lavfi.scd.time (seconds).
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-an",
           "-vf", f"scdet=threshold={threshold}:sc_pass=1,metadata=mode=print:file=-", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"scdet failed: {r.stderr[-400:]}")
    return sorted({round(Fraction(t) * Fraction(rate)) for t in _SCD_TIME.findall(r.stdout + r.stderr)})


def pyscenedetect_cuts(src: Path, threshold: float = CONTENT_THRESHOLD, min_len_frames: int = 15) -> list[int]:
    from scenedetect import SceneManager, open_video
    from scenedetect.detectors import ContentDetector
    video = open_video(str(src), backend="opencv")
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=max(1, min_len_frames)))
    sm.detect_scenes(video, show_progress=False)
    return [start.get_frames() for start, _ in sm.get_scene_list()[1:]]


def merge_cuts(a: list[int], b: list[int], n_frames: int, tol: int, min_len: int,
               require_agreement: bool = True) -> list[tuple[int, str]]:
    tagged = sorted([(f, "scdet") for f in a] + [(f, "pyscenedetect") for f in b])
    clusters: list[list[tuple[int, str]]] = []
    for f, m in tagged:
        if clusters and f - clusters[-1][0][0] <= tol:
            clusters[-1].append((f, m))
        else:
            clusters.append([(f, m)])
    merged = []
    for c in clusters:
        methods = {m for _, m in c}
        if require_agreement and len(methods) < 2:
            continue
        merged.append((min(f for f, _ in c), "merged" if len(methods) > 1 else methods.pop()))
    out, last = [], 0
    for f, m in merged:
        if f - last >= min_len and n_frames - f >= min_len:
            out.append((f, m))
            last = f
    return out


def build_shots(asset_id: str, n_frames: int, rate: Fraction, cuts: list[tuple[int, str]], recipe: str) -> list[Shot]:
    if not cuts:
        return [Shot(shot_id=make_shot_id(asset_id, 0), asset_id=asset_id, index=0, src_in=0, src_out=n_frames,
                     rate=rate, boundary_method="whole_clip", recipe_version=recipe)]
    starts = [0] + [f for f, _ in cuts]
    ends = [f for f, _ in cuts] + [n_frames]
    methods = [cuts[0][1]] + [m for _, m in cuts]          # first shot is bounded by the first cut
    return [Shot(shot_id=make_shot_id(asset_id, s), asset_id=asset_id, index=i, src_in=s, src_out=e, rate=rate,
                 boundary_method=m, recipe_version=recipe)
            for i, (s, e, m) in enumerate(zip(starts, ends, methods))]


def detect_shots(asset, proxy: Path, acfg, ffmpeg: str = "ffmpeg") -> list[Shot]:
    rate, n = Fraction(asset.rate), int(asset.frame_count)
    min_len = max(1, math.ceil(acfg.min_shot_seconds * rate))
    a = scdet_cuts(proxy, rate, ffmpeg)
    b = pyscenedetect_cuts(proxy, min_len_frames=min_len)
    return build_shots(asset.asset_id, n, rate, merge_cuts(a, b, n, tol=max(1, round(rate / 2)), min_len=min_len),
                       SHOTS_RECIPE)
