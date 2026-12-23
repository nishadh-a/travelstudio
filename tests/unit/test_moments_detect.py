"""moments@1 (M3 T5): rule-based moment detection inside continuous recordings, on synthetic signals."""
import json
import random
from datetime import datetime, timezone
from fractions import Fraction

import pytest

from travelstudio.analysis import moments as M
from travelstudio.analysis.signals import ShotSignals, SignalSample
from travelstudio.core.models import (SCHEMA_VERSIONS, Moment, SaliencePayload, SemanticPayload, Shot, SpeechPayload,
                                      SpeechSegment, make_moment_id, make_shot_id)

AID = "sha256:" + "c" * 64
WHEN = datetime(2025, 3, 20, tzinfo=timezone.utc)


def _shot(seconds, rate=30, src_in=0):
    n = round(seconds * rate)
    return Shot(shot_id=make_shot_id(AID, src_in), asset_id=AID, index=0, src_in=src_in, src_out=src_in + n,
                rate=str(rate), boundary_method="whole_clip", recipe_version="shots@1")


def _speech(segs, text=None):
    """Realistic text density (~12 chars/s) unless `text` is given."""
    return SpeechPayload(model="fake", language="en" if segs else None, speech_ratio=0.0,
                         segments=[SpeechSegment(start=a, end=b, text=text if text is not None else
                                                 "w" * max(2, round((b - a) * 12)), avg_logprob=-0.2,
                                                 no_speech_prob=0.1) for a, b in segs])


def _sig(shot, *, motion=lambda t: "static", raw=None, faces=lambda t: 0, area=0.05, onset=lambda t: 0.0,
         comp=lambda t: 0.0, loud=lambda t: -40.0, segs=(), salience=lambda t: 0.0, step=15, real=None, vfr=False):
    """Synthetic signals@2 samples every `step` frames. `real(frame)` gives the real time (VFR); default nominal."""
    rate = Fraction(shot.rate)
    real = real or (lambda f: float(Fraction(f) / rate))
    frames = list(range(shot.src_in, shot.src_out, step))
    out = []
    for k, f in enumerate(frames):
        t = real(f)
        lo = real(frames[k - 1]) if k else t
        out.append(SignalSample(
            frame=f, t=f"{(Fraction(f) / rate).numerator}/{(Fraction(f) / rate).denominator}", t_real=round(t, 3),
            comp_change=0.0 if k == 0 else comp(t), luma_delta=0.0, face_checked=True, face_count=faces(t),
            face_largest_area=area if faces(t) else 0.0, audio_onset=0.0 if k == 0 else onset(t),
            loudness_db=loud(t), speech=any((a < t and b > lo) or a <= t < b for a, b in segs),
            speech_start=any(lo < a <= t for a, b in segs), motion_state=motion(t),
            motion_state_raw=(raw or motion)(t), salience=salience(t)))
    return ShotSignals(recipe_params={}, shot_id=shot.shot_id, rate=f"{rate.numerator}/{rate.denominator}",
                       has_audio=True, vfr=vfr, samples=out)


def _detect(shot, sig, segs=(), sem=None, sal=None, recipe=M.RECIPE_V1):
    return M.detect_moments(shot, sig, _speech(segs), sem, sal, recipe, input_hashes=["h"], created_at=WHEN)


def _secs(m, shot, real=None):
    rate = Fraction(shot.rate)
    if real:
        return real(m.src_in), real(m.src_out)
    return float(Fraction(m.src_in) / rate), float(Fraction(m.src_out) / rate)


def _inside_speech(x, segs, tol):
    return any(a + tol < x < b - tol for a, b in segs)


# --- boundaries -----------------------------------------------------------------------------------------------
def test_pan_static_speech_boundaries_within_half_second():
    shot = _shot(60)
    segs = [(40.0, 43.0), (43.0, 46.0)]
    sig = _sig(shot, motion=lambda t: "pan_tilt" if t < 20 else "static",
               comp=lambda t: 0.12 if t < 20 else 0.02, segs=segs, faces=lambda t: 1 if t >= 38 else 0)
    b = M.boundaries(shot, sig, _speech(segs))
    for want in (20.0, 40.0, 46.0):
        assert any(abs(x - want) <= 0.5 for x in b), (want, b)
    for x in b:                                         # boundaries never sit inside speech
        assert not _inside_speech(x, segs, 1e-6)


def test_exclamation_in_long_static_shot_yields_reaction_or_speech_moment():
    shot = _shot(60)
    segs = [(30.0, 30.3)]
    sig = _sig(shot, faces=lambda t: 1, onset=lambda t: 0.9 if 30.0 < t <= 30.5 else 0.02,
               loud=lambda t: -15.0 if 30.0 < t <= 31.0 else -40.0, segs=segs)
    ms = _detect(shot, sig, segs)
    hit = [m for m in ms if _secs(m, shot)[0] <= 30.0 and _secs(m, shot)[1] >= 30.3]
    assert hit, [(m.kind, _secs(m, shot)) for m in ms]
    assert hit[0].kind in ("reaction", "speech")
    a, b = _secs(hit[0], shot)
    assert 2.5 <= b - a <= 12.0
    assert hit[0].confidence >= 0.5


# --- hard rules (property test) ---------------------------------------------------------------------------------
def _random_fixture(rng):
    seconds = rng.choice([3.0, 5.5, 8.0, 15.0, 31.0, 47.0, 66.0, 90.0]) + rng.random()
    shot = _shot(seconds, rate=rng.choice([30, 25]), src_in=rng.choice([0, 300]))
    t0 = shot.src_in / int(shot.rate)
    segs, t = [], t0 + rng.uniform(0, 4)
    while t < t0 + seconds - 0.5:
        d = rng.uniform(0.3, 7.0)
        segs.append((round(t, 2), round(min(t + d, t0 + seconds + rng.choice([0, 2])), 2)))
        t += d + rng.choice([0.0, 0.1, rng.uniform(0.5, 6)])
    if rng.random() < 0.2:
        segs = []
    states = ["static", "pan_tilt", "walk", "shake"]
    cuts = sorted(rng.uniform(t0, t0 + seconds) for _ in range(rng.randint(0, 6)))
    st = {c: rng.choice(states) for c in cuts}
    motion = lambda x: next((st[c] for c in reversed(cuts) if c <= x), "static")
    sig = _sig(shot, motion=motion, faces=lambda x: int((x * 7) % 5 > 2), comp=lambda x: abs(((x * 13) % 1) - 0.5) / 3,
               onset=lambda x: 0.8 if (x * 3) % 11 < 0.6 else 0.05, loud=lambda x: -20 - (x * 5) % 20, segs=segs,
               salience=lambda x: (x * 17) % 3)
    return shot, sig, segs


@pytest.mark.parametrize("recipe", [M.RECIPE_V1, M.RECIPE_V2], ids=["v1", "v2"])
@pytest.mark.parametrize("seed", range(40))
def test_property_hard_rules(seed, recipe):
    rng = random.Random(seed)
    shot, sig, segs = _random_fixture(rng)
    ms = _detect(shot, sig, segs, recipe=recipe)
    rate = Fraction(shot.rate)
    tol = 1 / float(rate) + 1e-6
    s0, s1 = shot.src_in / float(rate), shot.src_out / float(rate)
    assert ms, "every shot gets at least one moment"
    assert len({m.moment_id for m in ms}) == len(ms)
    for m in ms:
        assert isinstance(m.src_in, int) and shot.src_in <= m.src_in < m.src_out <= shot.src_out
        assert m.shot_id == shot.shot_id and m.moment_id == make_moment_id(AID, m.src_in, m.src_out, "rules")
        a, b = _secs(m, shot)
        if a > s0 + 1e-9:
            assert not _inside_speech(a, segs, tol), (a, segs)
        if b < s1 - 1e-9:
            assert not _inside_speech(b, segs, tol), (b, segs)
        whole = m.src_in == shot.src_in and m.src_out == shot.src_out and s1 - s0 < M.RECIPE_V1.short_shot_s
        if not whole:
            assert M.RECIPE_V1.min_len_s - 1e-6 <= b - a <= M.RECIPE_V1.max_len_s + 1e-6, (a, b)
        assert 0 <= m.confidence <= 1 and 0 <= m.salience <= 1
        assert m.description_source in ("l2_evidence", "inherited_from_shot", "rules")
        assert m.evidence and m.provenance.model == "moments_rules" and m.provenance.model_version == recipe.id
    assert len(ms) <= max(1, round((s1 - s0) / recipe.density_s))


def test_short_shot_is_one_whole_moment():
    shot = _shot(4.0)
    ms = _detect(shot, _sig(shot, faces=lambda t: 1, motion=lambda t: "pan_tilt"))
    assert len(ms) == 1 and (ms[0].src_in, ms[0].src_out) == (shot.src_in, shot.src_out)


# --- selection ----------------------------------------------------------------------------------------------------
def _cand(a, b, kind, score):
    return M.Candidate(t_in=a, t_out=b, f_in=int(a * 30), f_out=int(b * 30), kind=kind, score=score, confidence=0.5)


def test_nms_same_kind_dropped_different_kind_kept_and_recorded():
    cands = [_cand(10, 16, "speech", 0.9), _cand(11, 17, "speech", 0.8),     # IoU 5/7 >= 0.5: dropped
             _cand(13, 19, "reaction", 0.7),                                  # different kind, IoU 3/9: kept
             _cand(30, 36, "speech", 0.6)]
    kept = M.select_candidates(cands, 60.0, M.RECIPE_V1)
    spans = [(c.t_in, c.t_out, c.kind) for c in kept]
    assert (11, 17, "speech") not in spans
    assert (10, 16, "speech") in spans and (13, 19, "reaction") in spans and (30, 36, "speech") in spans
    reac = next(c for c in kept if c.kind == "reaction")
    assert any(o[2] == "speech" for o in reac.overlaps)          # (f_in, f_out, kind, iou)


def test_density_cap_and_floor():
    cands = [_cand(i * 2.5, i * 2.5 + 5, k, 0.9 - i * 0.01) for i, k in
             zip(range(20), ["speech", "reaction", "gesture", "action"] * 5)]
    assert len(M.select_candidates(cands, 30.0, M.RECIPE_V1)) <= 5
    low = [_cand(0, 5, "other", 0.05), _cand(10, 15, "other", 0.04), _cand(20, 25, "camera_move", 0.03)]
    kept = M.select_candidates(low, 30.0, M.RECIPE_V1)
    assert [(c.t_in, c.score) for c in kept] == [(0, 0.05)]      # below floor: only the shot's best survives


def test_motion_only_peaks_do_not_give_confident_moments():
    shot = _shot(60)
    sig = _sig(shot, motion=lambda t: "pan_tilt" if int(t // 5) % 2 else "static",
               comp=lambda t: 0.4 if (t % 5) < 0.5 else 0.02)
    ms = _detect(shot, sig)
    assert ms
    assert all(m.confidence < 0.5 for m in ms), [(m.kind, m.confidence) for m in ms]
    assert not any(m.kind in ("speech", "reaction", "interaction", "gesture") for m in ms)


def test_busy_shot_gives_several_moments_not_microclips():
    shot = _shot(60)
    segs = [(5.0, 9.0), (20.0, 25.0), (41.0, 44.5)]
    sig = _sig(shot, segs=segs, faces=lambda t: 1 if 3 < t < 50 else 0,
               onset=lambda t: 0.9 if abs(t - 33.0) < 0.3 else 0.03, loud=lambda t: -12 if abs(t - 33) < 0.6 else -35,
               motion=lambda t: "pan_tilt" if t >= 50 else "static")
    ms = _detect(shot, sig, segs)
    assert 3 <= len(ms) <= 10
    for a, b in segs:                                       # each line of dialogue is covered by some moment
        assert any(_secs(m, shot)[0] <= a and _secs(m, shot)[1] >= b for m in ms), (a, b)


# --- description / determinism / VFR ---------------------------------------------------------------------------
def _sem(frames):
    return SemanticPayload(description="Two kids laugh at a fountain.", actions=["laughing"], gestures=["waving"],
                           emotional_reactions=["delight"], evidence_frames=frames, narrative_relevance=0.8)


def test_description_sources():
    shot = _shot(60)
    segs = [(10.0, 14.0), (40.0, 44.0)]
    sig = _sig(shot, segs=segs, faces=lambda t: 1)
    ms = _detect(shot, sig, segs, sem=_sem([12 * 30]))
    srcs = {m.description_source for m in ms}
    with_ev = [m for m in ms if m.src_in <= 360 < m.src_out]
    assert with_ev and all(m.description_source == "l2_evidence" for m in with_ev)
    assert "Two kids laugh" in with_ev[0].description and "waving" in with_ev[0].description
    others = [m for m in ms if not m.src_in <= 360 < m.src_out]
    assert others and all(m.description_source == "inherited_from_shot" for m in others)
    assert "inherited_from_shot" in srcs
    assert {m.description_source for m in _detect(shot, sig, segs)} == {"rules"}


def test_deterministic_ids_and_bytes():
    shot, sig, segs = _random_fixture(random.Random(7))
    a = [m.model_dump_json() for m in _detect(shot, sig, segs, sem=_sem([shot.src_in + 90]))]
    b = [m.model_dump_json() for m in _detect(shot, sig, segs, sem=_sem([shot.src_in + 90]))]
    assert a == b
    for m in json.loads("[" + ",".join(a) + "]"):
        assert m["moment_id"] == make_moment_id(AID, m["src_in"], m["src_out"], "rules")
        assert m["recipe_version"] == "moments@1"


def test_vfr_uses_real_time():
    """Nominal 120 fps, 2 s real between samples (60-frame grid), real length ~66 s: lengths in REAL seconds."""
    shot = Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=1896, rate="120",
                boundary_method="whole_clip", recipe_version="shots@1")
    real = lambda f: f / 1896 * 66.25
    segs = [(20.0, 24.0), (50.0, 53.0)]
    sig = _sig(shot, step=60, real=real, vfr=True, segs=segs, faces=lambda t: 1)
    ms = _detect(shot, sig, segs)
    assert len(ms) >= 2
    tol = 66.25 / 1896 + 1e-6
    for m in ms:
        a, b = real(m.src_in), real(m.src_out)
        assert M.RECIPE_V1.min_len_s - tol <= b - a <= M.RECIPE_V1.max_len_s + tol, (a, b)
        assert not _inside_speech(a, segs, tol) and not _inside_speech(b, segs, tol)
    assert any(real(m.src_in) <= 20.0 and real(m.src_out) >= 24.0 for m in ms)


def test_recipe_params_are_scalar_and_versioned():
    r = M.MomentRecipe()
    assert r.id == "moments@1" and M.RECIPE_V1 == r and M.RECIPE.id == "moments@3"
    assert set(M.recipe_params(M.RECIPE_V1)) < set(M.recipe_params(M.RECIPE_V2))   # @1 params unchanged by @2
    with pytest.raises(Exception):
        r.min_len_s = 1.0                                # frozen
    assert all(isinstance(v, (str, int, float, bool)) for v in M.recipe_params(r).values())


# --- model 1.1.0 ------------------------------------------------------------------------------------------------
def test_moment_1_1_fields_and_1_0_rows_load():
    assert SCHEMA_VERSIONS["Moment"] == "1.1.0"
    old = {"schema_version": "1.0.0", "moment_id": make_moment_id(AID, 0, 30, "rules"),
           "shot_id": make_shot_id(AID, 0), "asset_id": AID, "src_in": 0, "src_out": 30, "rate": "30",
           "kind": "other", "description": "x", "salience": 0.5, "source": "rules", "recipe_version": "moments@0",
           "provenance": {"schema_version": "1.0.0", "provider": "local", "model": "rules",
                          "created_at": "2025-03-20T00:00:00Z"}}
    m = Moment.model_validate(old)
    assert m.schema_version == "1.1.0" and m.confidence == 0.0 and m.description_source == "inherited_from_shot"
    with pytest.raises(ValueError):
        Moment.model_validate({**old, "schema_version": "1.1.0", "confidence": 1.5, "description_source": "rules"})
    with pytest.raises(ValueError):
        Moment.model_validate({**old, "schema_version": "1.1.0", "confidence": 0.5, "description_source": "bogus"})


def test_implausible_whisper_span_is_not_treated_as_speech():
    """whisper sometimes emits one segment over minutes of ambience (real take: 33 chars over 354 s). It must not
    block every cut nor make the shot 'speech'; it is surfaced in evidence instead."""
    shot = _shot(90)
    segs = [(10.0, 85.0)]
    sig = _sig(shot, segs=segs, faces=lambda t: 1, onset=lambda t: 0.9 if abs(t - 40) < 0.3 else 0.03)
    ms = M.detect_moments(shot, sig, _speech(segs, text="thank you for watching"), None, None, M.RECIPE_V1, input_hashes=["h"],
                          created_at=WHEN)
    assert len(ms) >= 3 and not any(m.kind == "speech" for m in ms)
    assert any(e.ref == "speech_untrusted" for m in ms for e in m.evidence)
    dense = M.detect_moments(shot, _sig(shot, segs=[(10.0, 14.0)]), _speech([(10.0, 14.0)]), None, None, M.RECIPE_V1,
                             input_hashes=["h"], created_at=WHEN)
    assert any(m.kind == "speech" for m in dense)


def test_merged_long_whisper_segment_counts_as_voiced_but_cannot_block_cuts():
    shot = _shot(60)
    segs = [(5.0, 45.0)]                                   # 40 s "segment" with plausible sparse text (3 chars/s)
    sig = _sig(shot, segs=segs, faces=lambda t: 1)
    ms = M.detect_moments(shot, sig, _speech(segs, text="w" * 120), None, None, M.RECIPE_V1, input_hashes=["h"],
                          created_at=WHEN)
    inside = [m for m in ms if 5.0 <= _secs(m, shot)[0] and _secs(m, shot)[1] <= 45.0]
    assert len(inside) >= 2 and all(m.kind == "speech" for m in inside)
    assert all(any(e.ref == "speech_long" and "cut inside" in e.note for e in m.evidence) for m in inside)
    for m in ms:
        a, b = _secs(m, shot)
        assert M.RECIPE_V1.min_len_s - 1e-6 <= b - a <= M.RECIPE_V1.max_len_s + 1e-6
