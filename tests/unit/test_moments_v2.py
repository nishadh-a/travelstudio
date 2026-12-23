"""moments@2 (controller T6 evaluation of @1): visual events, dialogue-aware speech kind, close-face reactions,
coverage-oriented selection. @1 behaviour stays available (RECIPE_V1)."""
from tests.unit.test_moments_detect import _detect, _secs, _shot, _sig
from travelstudio.analysis import moments as M

V1, V2 = M.RECIPE_V1, M.RECIPE_V2


def _covering(ms, shot, a, b):
    return [m for m in ms if _secs(m, shot)[0] <= a and _secs(m, shot)[1] >= b]


def _reveal_sig(shot, at=(30.0,), motion=lambda t: "walk"):
    """Boat-ride-like take: camera always moving, no faces, no speech, flat audio; at each `at` the scene brightens
    by ~40 luma levels over 2 s with a sustained composition change (ice cave appears)."""
    def luma(t):
        return 10.0 if any(x < t <= x + 2.0 for x in at) else 0.0

    def comp(t):
        return 0.25 if any(x < t <= x + 2.5 for x in at) else 0.03 + 0.01 * ((t * 7) % 3)

    sig = _sig(shot, motion=motion, comp=comp, onset=lambda t: 0.25 + 0.02 * ((t * 3) % 2))
    for s in sig.samples:
        s.luma_delta = luma(s.t_real)
    return sig


def test_visual_reveal_without_speech_or_faces_is_a_scored_scenic_reveal():
    shot = _shot(60)
    sig = _reveal_sig(shot)
    ms = _detect(shot, sig, recipe=V2)
    hit = _covering(ms, shot, 30.0, 32.0)
    assert hit and hit[0].kind == "scenic_reveal", [(m.kind, _secs(m, shot)) for m in ms]
    assert hit[0].salience >= V2.floor_score + 0.1
    assert any(e.ref == "kind" and "visual event" in e.note for e in hit[0].evidence)
    assert not any(m.kind == "scenic_reveal" for m in _detect(shot, sig, recipe=V1))   # @1 was blind to it


def test_soundtrack_voice_is_not_speech_but_nearby_dialogue_is():
    shot = _shot(60)
    segs = [(10.0, 15.0), (15.2, 20.0)]
    quiet = lambda t: -30.0 if 10 <= t <= 20 else -20.0            # voice quieter than the shot median: soundtrack
    amb = _sig(shot, segs=segs, loud=quiet)
    assert any(m.kind == "speech" for m in _detect(shot, amb, segs, recipe=V1))
    v2 = _detect(shot, amb, segs, recipe=V2)
    assert not any(m.kind == "speech" for m in v2), [(m.kind, _secs(m, shot)) for m in v2]
    faces = _sig(shot, segs=segs, loud=quiet, faces=lambda t: 1)
    assert any(m.kind == "speech" for m in _detect(shot, faces, segs, recipe=V2))
    loud = _sig(shot, segs=segs, loud=lambda t: -12.0 if 10 <= t <= 20 else -25.0)
    assert any(m.kind == "speech" for m in _detect(shot, loud, segs, recipe=V2))


def test_face_coming_close_with_onset_is_a_reaction_not_camera_move():
    shot = _shot(60)
    sig = _sig(shot, motion=lambda t: "pan_tilt", faces=lambda t: 1 if t >= 39.5 else 0,
               onset=lambda t: 0.9 if 40.0 < t <= 40.5 else 0.25)
    for s in sig.samples:
        s.face_largest_area = 0.09 if s.t_real >= 40.0 else (0.01 if s.face_count else 0.0)
    ms = _detect(shot, sig, recipe=V2)
    hit = _covering(ms, shot, 39.5, 41.0)
    assert hit and hit[0].kind == "reaction", [(m.kind, _secs(m, shot)) for m in ms]
    assert all(m.kind != "camera_move" for m in hit)


def test_coverage_every_interesting_stretch_gets_a_moment_within_density_and_no_microclips():
    shot = _shot(120)
    at = (14.0, 55.0, 96.0)
    sig = _reveal_sig(shot, at=at)
    ms = _detect(shot, sig, recipe=V2)
    for x in at:
        assert any(_secs(m, shot)[0] <= x + 2.0 and _secs(m, shot)[1] >= x + 0.5 for m in ms), (x, ms)
    assert len(ms) <= round(120 / V2.density_s)
    assert all(_secs(m, shot)[1] - _secs(m, shot)[0] >= V2.min_len_s - 1e-6 for m in ms)


def test_coverage_forces_a_low_scored_candidate_in_a_top_bin_but_respects_cap():
    c = lambda a, b, k, sc: M.Candidate(t_in=a, t_out=b, f_in=int(a * 30), f_out=int(b * 30), kind=k, score=sc,
                                        confidence=0.3)
    cands = [c(0, 6, "speech", 0.9), c(21, 27, "other", 0.05), c(42, 48, "other", 0.04)]
    plain = M.select_candidates(cands, 60.0, V2)
    assert [(x.t_in, x.t_out) for x in plain] == [(0, 6)]                  # floor drops the low ones
    cov = M.select_candidates(cands, 60.0, V2, coverage=[(20.0, 30.0)])
    assert [(x.t_in, x.t_out) for x in cov] == [(0, 6), (21, 27)]
    assert "[coverage]" in next(x for x in cov if x.t_in == 21).rule
    one = M.select_candidates(cands, 6.0, V2, coverage=[(20.0, 30.0), (40.0, 50.0)])
    assert len(one) == 1                                                    # density cap still wins


def test_v2_deterministic_and_versioned():
    shot = _shot(60)
    sig = _reveal_sig(shot)
    a = [m.model_dump_json() for m in _detect(shot, sig, recipe=V2)]
    assert a == [m.model_dump_json() for m in _detect(shot, sig, recipe=V2)]
    assert all('"recipe_version":"moments@2"' in x for x in a)
