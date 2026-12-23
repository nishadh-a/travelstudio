"""One decode pass per asset -> L0 technical + (with a detector) L1 face-presence analyses for every shot."""
from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

from travelstudio.analysis.frames import iter_frames, read_audio, sample_step
from travelstudio.analysis.technical import audio_shot_stats, flow_vector, frame_metrics, rms_db_window, shake_score
from travelstudio.core.models import Analysis, Evidence, FaceFrame, FacesPayload, ModelRun, MotionSample, TechnicalPayload

VISUAL_RECIPE = "visual@1"
AUDIO_SR = 16000


def plan_samples(shots, n_frames: int, step: int) -> tuple[list[int], list[int]]:
    grid = set(range(0, n_frames, step))
    extras = []
    for s in shots:
        first = -(-s.src_in // step) * step              # first grid frame >= src_in
        if first >= s.src_out:
            extras.append((s.src_in + s.src_out - 1) // 2)
    return sorted(grid | set(extras)), sorted(set(extras))


def _med(values) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def _evidence(frames: list[int], rate: Fraction) -> list[Evidence]:
    picks = sorted({frames[0], frames[len(frames) // 2], frames[-1]}) if frames else []
    return [Evidence(frame=f, t=float(Fraction(f) / rate)) for f in picks]


def analyze_visual(asset, proxy: Path, shots, acfg, ffmpeg: str = "ffmpeg", detector=None) -> list[dict]:
    import cv2
    rate, n = Fraction(asset.rate), int(asset.frame_count)
    step = sample_step(rate, acfg.sample_fps)
    samples, extras = plan_samples(shots, n, step)
    sample_set = set(samples)
    metrics, flows, faces = {}, {}, {}
    pending = None
    for idx, rgb in iter_frames(proxy, n, step, extras, pairs=True, long_edge=acfg.face_long_edge, ffmpeg=ffmpeg):
        if pending is not None and idx == pending[0] + 1:
            flows[pending[0]] = flow_vector(pending[1], rgb, acfg.flow_long_edge)
        pending = None
        if idx in sample_set:
            metrics[idx] = frame_metrics(rgb)
            if detector is not None:
                faces[idx] = detector.detect(rgb, idx)
            pending = (idx, rgb)
    audio = read_audio(proxy, AUDIO_SR, ffmpeg)
    now = datetime.now(timezone.utc)
    run = ModelRun(provider="local", model="opencv", model_version=cv2.__version__, created_at=now,
                   params={"recipe": VISUAL_RECIPE, "sample_fps": acfg.sample_fps, "flow_long_edge": acfg.flow_long_edge})
    out: list[Analysis] = []
    for s in shots:
        fr = [i for i in samples if s.src_in <= i < s.src_out]
        m = [metrics[i] for i in fr if i in metrics]
        motion = [MotionSample(frame=i, dx=flows[i][0], dy=flows[i][1], mag=flows[i][2]) for i in fr if i in flows]
        lufs = silence = rms = None
        env = [None] * len(fr)
        if audio is not None:
            start, dur = float(Fraction(s.src_in) / rate), float(s.seconds())
            lufs, silence = audio_shot_stats(proxy, start, dur, ffmpeg)
            seg = audio[int(start * AUDIO_SR): int((start + dur) * AUDIO_SR)]
            rms = float(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9)) if seg.size else None
            env = [rms_db_window(audio, AUDIO_SR, float(Fraction(i) / rate)) for i in fr]
        tp = TechnicalPayload(
            sample_frames=fr, sharpness=_med(x["sharpness"] for x in m), exposure_mean=_med(x["exposure"] for x in m),
            clip_low_pct=_med(x["clip_low"] for x in m), clip_high_pct=_med(x["clip_high"] for x in m),
            noise=_med(x["noise"] for x in m), motion=motion,
            motion_mean=float(np.mean([x.mag for x in motion])) if motion else None, shake=shake_score(motion),
            has_audio=audio is not None, loudness_lufs=lufs, rms_db=rms, silence_pct=silence, audio_envelope=env)
        out.append(Analysis(analysis_id=f"{s.shot_id}|technical", shot_id=s.shot_id, asset_id=asset.asset_id,
                            level="L0", kind="technical", payload=tp, evidence=_evidence(fr, rate),
                            confidence=1.0 if m else 0.0, provenance=run, recipe_version=VISUAL_RECIPE))
        if detector is not None:
            frames = [faces.get(i) or FaceFrame(frame=i, checked=False, error="not decoded") for i in fr]
            fp = FacesPayload(detector=detector.id, low=acfg.face_low, high=acfg.face_high, frames=frames)
            frun = run.model_copy(update={"model": detector.id, "params": {"recipe": VISUAL_RECIPE,
                                                                             "long_edge": acfg.face_long_edge}})
            out.append(Analysis(analysis_id=f"{s.shot_id}|faces", shot_id=s.shot_id, asset_id=asset.asset_id,
                                level="L1", kind="faces", payload=fp, evidence=_evidence(fr, rate),
                                confidence=1.0, provenance=frun, recipe_version=VISUAL_RECIPE))
    return [a.model_dump(mode="json") for a in out]
