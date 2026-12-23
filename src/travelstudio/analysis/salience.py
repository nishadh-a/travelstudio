"""L1 salience: per-sample score (motion + audio energy + faces + speech), candidate frames for L2 (always drawn from
face-checked sample frames), action/reaction flag and L2 eligibility. Rules, not a model: every number is measured."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from travelstudio.core.models import FacesPayload, SaliencePayload, SpeechPayload, TechnicalPayload

SALIENCE_RECIPE = "salience@2"
NEAR_BLACK = 20.0          # 8-bit proxy luma; near-black DJI clips measure ~1.2
VERY_BLURRY = 5.0          # Laplacian variance
DARK_LONG_TAKE_S = 10.0    # near-black shots LONGER than this stay L2-eligible: dark rides / stage shows are mean-dark
                           # but content-rich (measured)
MIN_SPACING_S = 0.75       # min gap between salience-picked frames in long/action shots
ACTION_MOTION = 2.0        # px/frame at flow_long_edge


def _z(values) -> np.ndarray:
    a = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
    if a.size == 0 or np.all(np.isnan(a)):
        return np.zeros(a.size)
    sd = np.nanstd(a) or 1.0
    return np.nan_to_num((a - np.nanmean(a)) / sd)


def select_frames(shot, tech: TechnicalPayload, faces: FacesPayload | None, speech: SpeechPayload | None,
                  rate: Fraction, acfg) -> SaliencePayload:
    fr = list(tech.sample_frames)
    secs = float(shot.seconds())
    reasons = []
    if secs < 0.5:
        reasons.append("too_short")
    if tech.exposure_mean is not None and tech.exposure_mean < NEAR_BLACK and secs <= DARK_LONG_TAKE_S:
        reasons.append("near_black")
    if tech.sharpness is not None and tech.sharpness < VERY_BLURRY:
        reasons.append("very_blurry")
    if not fr:
        return SaliencePayload(candidate_frames=[], scores=[], action_reaction=False, l2_eligible=False,
                               reasons=reasons + ["no_samples"])
    mag = {m.frame: m.mag for m in tech.motion}
    face = {f.frame: f for f in (faces.frames if faces else [])}
    spans = [(g.start, g.end) for g in (speech.segments if speech else [])]
    env = tech.audio_envelope if len(tech.audio_envelope) == len(fr) else [None] * len(fr)
    zm, za = _z([mag.get(i) for i in fr]), _z(env)
    scores = []
    for k, i in enumerate(fr):
        f, t = face.get(i), float(Fraction(i) / rate)
        sc = zm[k] + za[k]
        if f is not None and f.count > 0:
            sc += 1.0 + f.largest_area_pct / 25.0
        if any(a <= t < b for a, b in spans):
            sc += 0.5
        scores.append(round(float(sc), 4))
    pool = [k for k, i in enumerate(fr) if i in face and face[i].checked and face[i].error is None]
    if not pool:
        return SaliencePayload(candidate_frames=[], scores=[], action_reaction=False, l2_eligible=False,
                               reasons=reasons + ["faces_unchecked"])
    action = (tech.motion_mean or 0.0) > ACTION_MOTION and any(f.count > 0 for f in face.values())
    long_shot = secs >= acfg.long_take_seconds or action or (tech.motion_mean or 0.0) >= ACTION_MOTION
    if long_shot:
        want = min(len(pool), max(acfg.frames_long_min,
                                  min(acfg.frames_long_max, acfg.frames_long_min + round((secs - acfg.long_take_seconds) / 30))))
        k_cov = math.ceil(want / 2)
    else:
        want = min(len(pool), max(acfg.frames_per_shot_min, min(acfg.frames_per_shot_max, round(secs / 2) + 2)))
        k_cov = want
    span = max(1, shot.src_out - shot.src_in)
    centre = shot.src_in + span / 2
    buckets: dict[int, list[int]] = {}
    for k in pool:
        buckets.setdefault(min(k_cov - 1, max(0, (fr[k] - shot.src_in) * k_cov // span)), []).append(k)
    picked = []
    for b, ks in buckets.items():
        bc = shot.src_in + (b + 0.5) * span / k_cov
        picked.append(min(ks, key=lambda k: (-scores[k], abs(fr[k] - bc))))
    if long_shot and len(picked) < want:
        step = min((float(Fraction(y - x) / rate) for x, y in zip(fr, fr[1:]) if y > x), default=0.0)
        gap = max(step, MIN_SPACING_S)
        eps = 1e-9
        for k in sorted((k for k in pool if k not in picked), key=lambda k: (-scores[k], abs(fr[k] - centre))):
            if len(picked) >= want:
                break
            if all(abs(float(Fraction(fr[k] - fr[j]) / rate)) >= gap - eps for j in picked):
                picked.append(k)
    if len(picked) < want:
        rest = sorted((k for k in pool if k not in picked), key=lambda k: (-scores[k], abs(fr[k] - centre)))
        picked += rest[:want - len(picked)]
    picked = sorted(picked)[:want]
    return SaliencePayload(candidate_frames=[fr[k] for k in picked], scores=[scores[k] for k in picked],
                           action_reaction=bool(action), l2_eligible=not reasons, reasons=reasons)
