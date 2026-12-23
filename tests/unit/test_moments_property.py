"""Property test over generated shots (adapted from the T5 reviewer's probe): VFR / slo-mo, odd rates, src_in > 0,
1-sample and sample-less shots, sub-second shots, no audio, long / untrusted / abutting speech segments, semantic
present / absent. Hard invariants for every recipe; @3 is frame-exact (no edge even a fraction of a frame inside
trusted speech), @1/@2 keep their documented one-frame tolerance."""
import math
import random
from datetime import datetime, timezone
from fractions import Fraction

import pytest

from travelstudio.analysis import moments as M
from travelstudio.analysis.signals import ShotSignals, SignalSample
from travelstudio.core.models import SemanticPayload, Shot, SpeechPayload, SpeechSegment, make_shot_id

AID = "sha256:" + "d" * 64
WHEN = datetime(2025, 3, 20, tzinfo=timezone.utc)
SEEDS = 120


def _gen(seed):
    rng = random.Random(seed)
    rate = Fraction(rng.choice(["30", "25", "30000/1001", "60", "120", "24000/1001"]))
    vfr = rng.random() < 0.4
    seconds = rng.choice([0.2, 1.0, 2.0, 4.0, 5.99, 6.0, 7.0, 13.0, 31.0, 75.0]) + rng.random() * 0.5
    src_in = rng.choice([0, 1, 777, 3001])
    n = max(1, round(seconds * rate))
    shot = Shot(shot_id=make_shot_id(AID, src_in), asset_id=AID, index=0, src_in=src_in, src_out=src_in + n,
                rate=str(rate), boundary_method="whole_clip", recipe_version="shots@1")
    speed = rng.uniform(0.2, 1.0) if vfr else 1.0
    offs = rng.uniform(0, 3) if vfr else 0.0

    def real(f):
        base = float(Fraction(f) / rate)
        return base if not vfr else offs + base / speed + 0.02 * math.sin(f / 7.0)

    step = max(1, round(float(rate) / 2)) if rng.random() < 0.7 else rng.choice([5, 61])
    frames = list(range(src_in, src_in + n, step))
    if rng.random() < 0.1:
        frames = frames[:1]
    if rng.random() < 0.05:
        frames = []
    t0r, t1r = real(src_in), real(src_in + n)
    segs, t = [], t0r + rng.uniform(-1, 3)
    while t < t1r:
        d = rng.choice([rng.uniform(0.1, 7), rng.uniform(7, 20)])
        segs.append((round(t, 2), round(t + d, 2)))
        t += d + rng.choice([0, 0.05, rng.uniform(0.3, 5)])
    if rng.random() < 0.15:
        segs = []
    has_audio = rng.random() > 0.15
    states = ["static", "pan_tilt", "walk", "shake"]
    samples, prev = [], None
    for k, f in enumerate(frames):
        tr = round(real(f), 3)
        if prev is not None and tr <= prev:
            tr = prev + 0.001
        prev = tr
        fc = rng.choice([0, 0, 1, 2])
        samples.append(SignalSample(
            frame=f, t=f"{(Fraction(f) / rate).numerator}/{(Fraction(f) / rate).denominator}", t_real=tr,
            comp_change=0.0 if k == 0 else rng.choice([0.0, 0.01, 0.3, rng.random()]),
            luma_delta=rng.choice([0.0, rng.uniform(-20, 20)]), face_checked=rng.random() > 0.2, face_count=fc,
            face_largest_area=rng.uniform(0.001, 0.2) if fc else 0.0,
            audio_onset=(rng.choice([0.0, 0.02, 0.9]) if has_audio else None),
            loudness_db=(rng.uniform(-60, -10) if has_audio else None), speech=False, speech_start=False,
            motion_state=rng.choice(states), motion_state_raw=rng.choice(states),
            salience=rng.choice([0.0, rng.random() * 3])))
    sig = ShotSignals(recipe_params={}, shot_id=shot.shot_id, rate=str(rate), has_audio=has_audio, vfr=vfr,
                      samples=samples)
    mode = rng.choice(["dense", "sparse", "mixed"])
    cps = lambda: 12 if mode == "dense" else (0.5 if mode == "sparse" else rng.choice([0.5, 12]))
    sp = SpeechPayload(model="fake", language=rng.choice(["en", None, "hi"]) if segs else None, speech_ratio=0.0,
                       segments=[SpeechSegment(start=a, end=b, text="w" * max(1, round((b - a) * cps())),
                                               avg_logprob=-0.2, no_speech_prob=0.1) for a, b in segs]) \
        if rng.random() > 0.1 else None
    sem = None
    if rng.random() < 0.5:
        sem = SemanticPayload(description="x", actions=["a"], interactions=["talk"], gestures=["wave"],
                              evidence_frames=[rng.randrange(src_in, src_in + n) for _ in range(3)])
    return shot, sig, sp, sem


@pytest.mark.parametrize("recipe", [M.RECIPE_V1, M.RECIPE_V2, M.RECIPE_V3], ids=["v1", "v2", "v3"])
def test_generated_shots_hard_invariants(recipe):
    for seed in range(SEEDS):
        shot, sig, sp, sem = _gen(seed)
        ms = M.detect_moments(shot, sig, sp, sem, None, recipe, input_hashes=["h"], created_at=WHEN)
        again = M.detect_moments(shot, sig, sp, sem, None, recipe, input_hashes=["h"], created_at=WHEN)
        assert [m.model_dump_json() for m in ms] == [m.model_dump_json() for m in again], seed
        S = M._shot_class(recipe)(shot, sig, sp, sem, None, recipe)
        clock, trusted = S.clock, S.speech.segs
        if recipe is M.RECIPE_V3 and S.t1 - S.t0 < recipe.min_shot_s:
            assert ms == [], seed
            continue
        assert ms and len({m.moment_id for m in ms}) == len(ms), seed
        tol = 1e-6 if recipe is M.RECIPE_V3 else clock.frame_s + 1e-6
        for m in ms:
            assert isinstance(m.src_in, int) and shot.src_in <= m.src_in < m.src_out <= shot.src_out, seed
            a, b = clock.time_of(m.src_in), clock.time_of(m.src_out)
            if (m.src_in, m.src_out) != (shot.src_in, shot.src_out):
                assert recipe.min_len_s - 1e-6 <= b - a <= recipe.max_len_s + 1e-6, (seed, a, b)
            for x, edge in ((a, m.src_in == shot.src_in), (b, m.src_out == shot.src_out)):
                assert edge or not any(s + tol < x < e - tol for s, e in trusted), (seed, x)
            if recipe is M.RECIPE_V3 and S.t1 - S.t0 < recipe.min_len_s:
                assert m.confidence <= recipe.short_shot_confidence, seed
