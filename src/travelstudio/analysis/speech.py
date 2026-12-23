"""L1 speech: local faster-whisper with its built-in VAD. Audio and transcripts never leave the machine
(cloud_audio stays false).

speech@2 language: whisper's own top language is unreliable on this footage (bystander chatter reads as
zh/ko/ne...; Hinglish/Marathi drift). So per shot we run whisper language detection on the *voiced spans only*, keep the
full distribution, restrict it to the languages actually spoken in the footage, renormalise, and accept the winner only when
it is clearly ahead; otherwise "unknown". The unrestricted top language is kept as evidence (`language_raw`)."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np

from travelstudio.analysis.frames import read_audio
from travelstudio.core.models import Analysis, Evidence, ModelRun, SpeechPayload, SpeechSegment

SR = 16000


@dataclass(frozen=True)
class SpeechRecipe:
    id: str = "speech@2"
    labels: tuple = ("en", "hi", "mr")
    min_renorm: float = 0.6        # renormalised probability of the winner within `labels`
    min_raw: float = 0.15          # its probability in whisper's full distribution
    min_voiced_s: float = 2.0      # total voiced seconds the decision is based on
    method: str = "whisper_restricted@1"
    detect_window_s: float = 30.0  # whisper's native window
    detect_windows: int = 3        # voiced windows averaged per shot
    min_tail_window_s: float = 1.0


RECIPE = SpeechRecipe()
SPEECH_RECIPE = RECIPE.id
_MODELS: dict = {}
_LOCK = threading.Lock()


def top_language(probs: dict) -> tuple:
    """Unrestricted top language, ties broken by code so the result never depends on dict order."""
    if not probs:
        return None, None
    lang, p = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return lang, float(p)


def restrict_language(probs: dict, voiced_s: float, recipe: SpeechRecipe = RECIPE) -> tuple:
    """(label, renormalised prob). (None, None) = no distribution (no speech); ("unknown", None) = not confident."""
    if not probs:
        return None, None
    mass = sum(max(0.0, float(probs.get(k, 0.0))) for k in recipe.labels)
    if mass <= 0 or voiced_s < recipe.min_voiced_s:
        return "unknown", None
    label, raw = sorted(((k, max(0.0, float(probs.get(k, 0.0)))) for k in recipe.labels),
                        key=lambda kv: (-kv[1], kv[0]))[0]
    renorm = raw / mass
    if renorm >= recipe.min_renorm and raw >= recipe.min_raw:
        return label, renorm
    return "unknown", None


@dataclass(frozen=True)
class ShotLanguage:
    label: Optional[str]
    prob: Optional[float]
    raw: Optional[str]
    raw_prob: Optional[float]
    method: str = RECIPE.method


def load_whisper(name: str, compute: str):
    with _LOCK:
        if (name, compute) not in _MODELS:
            from faster_whisper import WhisperModel
            _MODELS[(name, compute)] = WhisperModel(name, device="cpu", compute_type=compute, local_files_only=True)
        return _MODELS[(name, compute)]


def transcribe(model, audio, language: Optional[str] = None, offset: float = 0.0):
    kw = {"language": language} if language else {}
    segments, info = model.transcribe(audio, vad_filter=True, beam_size=5, condition_on_previous_text=False, **kw)
    segs = [SpeechSegment(start=float(s.start) + offset, end=float(s.end) + offset, text=s.text.strip(),
                          avg_logprob=float(s.avg_logprob), no_speech_prob=float(s.no_speech_prob)) for s in segments]
    return info.language, float(info.language_probability), segs


def detect_probs(model, voiced: np.ndarray, recipe: SpeechRecipe = RECIPE) -> dict:
    """Mean full language distribution over up to `detect_windows` windows of already-voiced audio."""
    n = int(recipe.detect_window_s * SR)
    total, count = {}, 0
    for i in range(recipe.detect_windows):
        win = voiced[i * n:(i + 1) * n]
        if win.size == 0 or (i > 0 and win.size < recipe.min_tail_window_s * SR):
            break
        _, _, allp = model.detect_language(audio=win)
        for lang, p in allp:
            total[lang] = total.get(lang, 0.0) + float(p)
        count += 1
    return {k: v / count for k, v in total.items()} if count else {}


# seg_overrides: shot_id -> forced-language segments (stored beside, never instead of, the auto segments)
def speech_by_shot(asset, shots, segments, model_name: str, languages: Optional[dict] = None,
                   seg_overrides: Optional[dict] = None) -> list[Analysis]:
    rate = Fraction(asset.rate)
    try:
        import faster_whisper
        version = faster_whisper.__version__
    except Exception:  # version is provenance only
        version = None
    run = ModelRun(provider="local", model=f"faster-whisper-{model_name}", model_version=version,
                   params={"recipe": SPEECH_RECIPE, "vad": True, "language_method": RECIPE.method}, created_at=datetime.now(timezone.utc))
    out = []
    for s in shots:
        start, end = float(Fraction(s.src_in) / rate), float(Fraction(s.src_out) / rate)
        ov = [g for g in segments if g.end > start and g.start < end]   # auto-pass timings only (see SpeechPayload)
        lang = (languages or {}).get(s.shot_id) if ov else None
        covered = sum(min(g.end, end) - max(g.start, start) for g in ov)
        ratio = max(0.0, min(1.0, covered / (end - start))) if end > start else 0.0
        ev = [Evidence(frame=max(s.src_in, min(s.src_out - 1, round(Fraction(g.start) * rate))), t=max(g.start, 0.0),
                       note=g.text[:80]) for g in ov[:3]]
        out.append(Analysis(analysis_id=f"{s.shot_id}|speech", shot_id=s.shot_id, asset_id=asset.asset_id, level="L1",
                            kind="speech", payload=SpeechPayload(
                                model=f"faster-whisper-{model_name}",
                                language=lang.label if lang else None, language_prob=lang.prob if lang else None,
                                language_raw=lang.raw if lang else None,
                                language_raw_prob=lang.raw_prob if lang else None,
                                language_method=lang.method if lang else None, segments=ov,
                                forced_segments=(seg_overrides or {}).get(s.shot_id) or [], speech_ratio=ratio),
                            evidence=ev, confidence=(1.0 if lang is None else (lang.prob or 0.0)),
                            provenance=run,
                            recipe_version=SPEECH_RECIPE))
    return out


def _decide_shots(model, audio, shots, rate, segments, auto_lang):
    """Per shot: detect on voiced spans only, restrict, and re-transcribe (language forced) only when the final
    label is en/hi/mr and differs from what whisper auto-picked."""
    languages, overrides = {}, {}
    for s in shots:
        start, end = float(Fraction(s.src_in) / rate), float(Fraction(s.src_out) / rate)
        ov = [g for g in segments if g.end > start and g.start < end]
        if not ov:
            continue
        spans = [(max(g.start, start), min(g.end, end)) for g in ov]
        voiced_s = sum(b - a for a, b in spans)
        voiced = np.concatenate([audio[int(a * SR):int(b * SR)] for a, b in spans]) if spans else audio[:0]
        probs = detect_probs(model, voiced) if voiced.size else {}
        label, prob = restrict_language(probs, voiced_s)
        if label is None:                  # speech exists but no distribution: undecidable, never "no speech"
            label = "unknown"
        raw, raw_prob = top_language(probs)
        languages[s.shot_id] = ShotLanguage(label, prob, raw, raw_prob)
        if label in RECIPE.labels and label != auto_lang:
            a, b = int(start * SR), min(int(end * SR), audio.size)
            _, _, segs = transcribe(model, audio[a:b], language=label, offset=start)
            overrides[s.shot_id] = segs
    return languages, overrides


def analyze_speech(asset, proxy: Path, shots, acfg, ffmpeg: str = "ffmpeg", model_loader=load_whisper) -> list[dict]:
    audio = read_audio(proxy, SR, ffmpeg)
    languages, overrides = {}, {}
    if audio is None:
        segs = []
    else:
        model = model_loader(acfg.whisper_model, acfg.whisper_compute)
        auto_lang, _, segs = transcribe(model, audio)
        languages, overrides = _decide_shots(model, audio, shots, Fraction(asset.rate), segs, auto_lang)
    return [a.model_dump(mode="json")
            for a in speech_by_shot(asset, shots, segs, acfg.whisper_model, languages, overrides)]
