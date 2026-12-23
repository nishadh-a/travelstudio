from fractions import Fraction

from travelstudio.analysis.salience import select_frames
from travelstudio.core.config import AnalysisConfig
from travelstudio.core.models import (FaceFrame, FacesPayload, MotionSample, Shot, SpeechPayload, TechnicalPayload,
                                      make_shot_id)

AID = "sha256:" + "78" * 32


def shot(a, b):
    return Shot(shot_id=make_shot_id(AID, a), asset_id=AID, index=0, src_in=a, src_out=b, rate="30",
                boundary_method="scdet", recipe_version="shots@1")


def tech(frames, mags=None, exposure=100.0, sharp=50.0):
    mags = mags or [1.0] * len(frames)
    return TechnicalPayload(sample_frames=frames, exposure_mean=exposure, sharpness=sharp, has_audio=False,
                            motion=[MotionSample(frame=f, dx=m, dy=0, mag=m) for f, m in zip(frames, mags)],
                            motion_mean=sum(mags) / len(mags), audio_envelope=[None] * len(frames))


def faces(frames, count=0):
    return FacesPayload(detector="x", low=0.5, high=0.8,
                        frames=[FaceFrame(frame=f, checked=True, max_score=0.9 if count else 0.1, count=count)
                                for f in frames])


def test_candidates_are_sample_frames_within_bounds_and_include_peak():
    frames = list(range(0, 300, 15))                     # 10 s shot, 20 samples
    mags = [1.0] * 20
    mags[9] = 12.0                                       # motion spike at frame 135 (mean stays < ACTION_MOTION)
    p = select_frames(shot(0, 300), tech(frames, mags), faces(frames), None, Fraction(30), AnalysisConfig())
    assert 3 <= len(p.candidate_frames) <= 5 and set(p.candidate_frames) <= set(frames)
    assert 135 in p.candidate_frames and p.candidate_frames == sorted(p.candidate_frames)
    assert p.l2_eligible and not p.action_reaction


def test_short_shot_single_sample():
    p = select_frames(shot(0, 10), tech([5]), faces([5]), None, Fraction(30), AnalysisConfig())
    assert p.candidate_frames == [5]


def test_ineligible_reasons():
    p = select_frames(shot(0, 10), tech([5], exposure=5.0, sharp=1.0), faces([5]), None, Fraction(30), AnalysisConfig())
    assert not p.l2_eligible and set(p.reasons) == {"too_short", "near_black", "very_blurry"}


def test_action_reaction_needs_motion_and_faces():
    frames = list(range(0, 90, 15))
    p = select_frames(shot(0, 90), tech(frames, [5.0] * 6), faces(frames, count=1),
                      SpeechPayload(model="m", speech_ratio=0.0), Fraction(30), AnalysisConfig())
    assert p.action_reaction


def test_long_shot_candidates_span_the_shot():
    frames = list(range(0, 1800, 15))                    # 60 s single shot, 120 flat samples
    p = select_frames(shot(0, 1800), tech(frames), faces(frames), None, Fraction(30), AnalysisConfig())
    c = p.candidate_frames
    assert 6 <= len(c) <= 8 and set(c) <= set(frames)
    assert c[0] <= 1800 * 0.15 and c[-1] >= 1800 * 0.85
    assert c[-1] - c[0] >= 1800 * 0.70


def test_long_shot_candidates_are_evenly_spread():
    frames = list(range(0, 1800, 15))
    c = select_frames(shot(0, 1800), tech(frames), faces(frames), None, Fraction(30), AnalysisConfig()).candidate_frames
    assert 6 <= len(c) <= 8 and c == sorted(c)
    assert all(b - a <= 1800 * 0.4 for a, b in zip(c, c[1:]))
    assert sum(1 for x in c if x < 180) <= 1


def test_candidates_only_from_face_checked_frames():
    frames = list(range(0, 300, 15))
    fp = faces(frames)
    for f in fp.frames[::2]:
        f.checked = False
    fp.frames[1].checked, fp.frames[1].error = True, "boom"
    ok = {f.frame for f in fp.frames if f.checked and f.error is None}
    p = select_frames(shot(0, 300), tech(frames), fp, None, Fraction(30), AnalysisConfig())
    assert p.candidate_frames and set(p.candidate_frames) <= ok
    assert len(p.scores) == len(p.candidate_frames)


def test_no_faces_payload_means_no_candidates():
    frames = list(range(0, 300, 15))
    p = select_frames(shot(0, 300), tech(frames), None, None, Fraction(30), AnalysisConfig())
    assert p.candidate_frames == [] and p.scores == [] and not p.l2_eligible
    assert "faces_unchecked" in p.reasons


def test_60s_shot_with_two_motion_spikes_includes_both():
    frames = list(range(0, 1800, 15))
    mags = [1.0] * 120
    mags[30] = 25.0                                      # frame 450 (15 s)
    mags[100] = 25.0                                     # frame 1500 (50 s)
    c = select_frames(shot(0, 1800), tech(frames, mags), faces(frames), None, Fraction(30),
                      AnalysisConfig()).candidate_frames
    assert 6 <= len(c) <= 8 and 450 in c and 1500 in c and c == sorted(c)


def test_ordinary_4s_shot_keeps_3_to_4():
    frames = list(range(0, 120, 15))
    c = select_frames(shot(0, 120), tech(frames), faces(frames), None, Fraction(30), AnalysisConfig()).candidate_frames
    assert 3 <= len(c) <= 4


def test_8s_action_shot_gets_at_least_6():
    frames = list(range(0, 240, 15))                     # 16 samples
    p = select_frames(shot(0, 240), tech(frames, [5.0] * 16), faces(frames, count=1), None, Fraction(30),
                      AnalysisConfig())
    assert p.action_reaction and len(p.candidate_frames) >= 6


def test_long_shot_spacing_respected_and_clustered_scores_do_not_crowd():
    frames = list(range(0, 1800, 15))
    mags = [1.0] * 120
    for i in range(50, 56):                              # a cluster of adjacent high-motion samples
        mags[i] = 20.0 + i
    c = select_frames(shot(0, 1800), tech(frames, mags), faces(frames), None, Fraction(30),
                      AnalysisConfig()).candidate_frames
    k_cov = 4                                            # ceil(7 / 2) coverage picks are exempt from spacing
    assert len(c) >= 6
    assert all(b - a >= 23 for a, b in zip(c, c[1:]))    # >= 0.75 s apart: the cluster cannot crowd itself in
    assert c[0] < 600 and c[-1] > 1200                   # and the rest of the shot is still covered


def test_dark_long_take_stays_eligible():
    """Dark rides / stage shows are mean-dark but content-rich: a near-black shot longer than 10 s is still sent to L2
    (owner decision 2025-03-23, after the Frozen Ever After ride was silently skipped)."""
    frames = list(range(0, 600, 15))                     # 20 s
    p = select_frames(shot(0, 600), tech(frames, exposure=12.0), faces(frames), None, Fraction(30), AnalysisConfig())
    assert p.l2_eligible and "near_black" not in p.reasons


def test_dark_short_clip_still_skipped():
    frames = list(range(0, 270, 15))                     # 9 s pocket recording
    p = select_frames(shot(0, 270), tech(frames, exposure=12.0), faces(frames), None, Fraction(30), AnalysisConfig())
    assert not p.l2_eligible and "near_black" in p.reasons


def test_dark_exactly_10s_is_skipped():
    frames = list(range(0, 300, 15))                     # 10.0 s: rule is strictly longer than 10 s
    p = select_frames(shot(0, 300), tech(frames, exposure=12.0), faces(frames), None, Fraction(30), AnalysisConfig())
    assert "near_black" in p.reasons
