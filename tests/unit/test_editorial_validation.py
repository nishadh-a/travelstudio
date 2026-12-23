"""M3 T7: pure editorial validation (A16/A17 timing rules, sync guard, ranges, contiguity) + real-time spans."""
from datetime import datetime, timezone
from fractions import Fraction

import pytest

from travelstudio.core.models import (AssetKind, EditDecision, FramingRecipe, MediaAsset, Moment, ModelRun,
                                      ReviewDecision, Shot, Timeline, make_edit_id, make_moment_id, make_shot_id)
from travelstudio.core.rational import seconds_to_frames
from travelstudio.editorial.conform import (VfrTimingError, conform_allows, default_conform_policy,
                                            realtime_tl_out, source_real_span)
from travelstudio.editorial.validation import (EditValidationError, approval_state, assert_valid, check_tracks,
                                               validate_decision, validate_timeline)

NTSC = Fraction(30000, 1001)
TL = "timeline:t7"
FR = FramingRecipe()
RUN = ModelRun(provider="local", model="rules", created_at=datetime(2025, 3, 20, tzinfo=timezone.utc))


def _aid(c):
    return "sha256:" + c * 64


def _asset(c="a", rate="30", frames=900, vfr=False, kind=AssetKind.VIDEO, **kw):
    return MediaAsset(asset_id=_aid(c), paths=[f"/orig/{c}.mp4"], size=1, kind=kind, format="mp4", rate=rate,
                      vfr=vfr, frame_count=frames, **kw)


def _dec(asset, seq=0, track="V1", src_in=0, src_out=300, tl_in=0, tl_out=None, mode="realtime", real=None,
         **kw):
    rate = asset.rate or NTSC
    if real is None:
        real = (Fraction(src_in) / rate, Fraction(src_out) / rate)
    if tl_out is None:
        n = src_out - src_in if mode != "realtime" else seconds_to_frames(real[1] - real[0], NTSC)
        tl_out = tl_in + n
    base = dict(edit_id=make_edit_id(TL, track, seq), timeline_id=TL, seq=seq, track=track,
                asset_id=asset.asset_id, src_rate=rate, src_in=src_in, src_out=src_out, src_real_in=real[0],
                src_real_out=real[1], tl_in=tl_in, tl_out=tl_out, timing_mode=mode, audio_sync_required=False,
                framing_recipe_id=FR.recipe_id if track.startswith("V") else None,
                framing_recipe_digest=FR.digest() if track.startswith("V") else None,
                audio_role="location", decision_source="planner", rationale="r")
    base.update(kw)
    return EditDecision(**base)


def _codes(issues):
    return {i.code for i in issues}


# --- realtime (A16) ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rate,frames", [("25", 250), ("30", 300), ("30000/1001", 300), ("24000/1001", 240)])
def test_realtime_duration_matches_source_within_one_frame(rate, frames):
    a = _asset(rate=rate)
    d = _dec(a, src_out=frames)
    assert validate_decision(d, a) == []
    assert "duration.realtime" in _codes(validate_decision(_dec(a, src_out=frames, tl_out=frames + 5), a))


def test_realtime_25_on_2997_keeps_real_duration():
    a = _asset(rate="25")
    d = _dec(a, src_out=250)                       # 10 s of source
    assert d.tl_out - d.tl_in == 300               # 10 s on a 29.97 timeline (cadence duplicates frames)
    assert validate_decision(d, a) == []
    # frame-for-frame on a realtime decision would be 8.34 s: rejected
    assert "duration.realtime" in _codes(validate_decision(_dec(a, src_out=250, tl_out=250), a))


VFR_FRAMES = 1896                                   # iPhone "120 fps" slo-mo: nominal 15.8 s
VFR_SAMPLES = [(0, 0.0), (948, 33.125), (1896, 66.25)]   # real pts: 66.25 s


def test_vfr_realtime_validates_by_real_time():
    a = _asset("b", rate="120", frames=VFR_FRAMES, vfr=True)
    start, end = source_real_span(a, 0, VFR_FRAMES, pts=VFR_SAMPLES)
    assert (start, end) == (0, Fraction(265, 4))
    d = _dec(a, src_out=VFR_FRAMES, real=(start, end))
    assert d.tl_out == seconds_to_frames(Fraction(265, 4), NTSC) == 1986
    assert validate_decision(d, a, pts=VFR_SAMPLES) == []
    # nominal timing (15.8 s on screen) is wrong for this file, however it is stored
    nominal = _dec(a, src_out=VFR_FRAMES, real=(start, end), tl_out=seconds_to_frames(Fraction(158, 10), NTSC))
    assert "duration.realtime" in _codes(validate_decision(nominal, a, pts=VFR_SAMPLES))
    lying = _dec(a, src_out=VFR_FRAMES, real=(0, Fraction(158, 10)))
    assert "real_span.mismatch" in _codes(validate_decision(lying, a, pts=VFR_SAMPLES))
    # without real pts a VFR span cannot be verified: fail closed
    assert "real_span.unverified" in _codes(validate_decision(d, a))


def test_source_real_span_nominal_interp_and_errors():
    a = _asset(rate="30000/1001")
    assert source_real_span(a, 30, 60) == (Fraction(30 * 1001, 30000), Fraction(60 * 1001, 30000))
    v = _asset("b", rate="120", frames=VFR_FRAMES, vfr=True)
    with pytest.raises(VfrTimingError):
        source_real_span(v, 0, 10)
    s, e = source_real_span(v, 474, 1422, pts=VFR_SAMPLES)          # interpolated, exact
    assert e - s == Fraction(265, 8)
    assert source_real_span(v, 0, 2, pts=lambda f: Fraction(f, 30)) == (0, Fraction(1, 15))
    with pytest.raises(ValueError):
        source_real_span(a, 10, 10)
    with pytest.raises(ValueError):
        source_real_span(a, 0, 901)                                    # beyond the asset


# --- creative_conform / slow_motion + sync guard (A17) -------------------------------------------------------
def test_creative_conform_on_speech_without_override_is_rejected():
    a = _asset(rate="30")
    d = _dec(a, mode="creative_conform", audio_sync_required=True, decision_source="owner")
    assert "sync.guard" in _codes(validate_decision(d, a))
    s = _dec(a, mode="slow_motion", audio_sync_required=True, decision_source="owner")
    assert "sync.guard" in _codes(validate_decision(s, _asset(rate="30")))


def test_slow_motion_on_speech_with_owner_override_is_accepted_and_recorded():
    a = _asset(rate="120", frames=1200)
    d = _dec(a, src_out=240, mode="slow_motion", audio_sync_required=True, audio_role="muted",
             override={"by": "owner", "reason": "slow-mo the jump; dialogue not needed"}, decision_source="owner")
    assert validate_decision(d, a) == []
    assert d.override.reason.startswith("slow-mo") and d.speed == Fraction(240, 120) / (Fraction(240) / NTSC)
    assert d.speed < Fraction(1, 2)


def test_creative_conform_with_owner_override_is_accepted():
    a = _asset(rate="30")
    d = _dec(a, mode="creative_conform", audio_sync_required=True, decision_source="owner",
             override={"by": "owner", "reason": "fine"})
    assert validate_decision(d, a) == []


def test_creative_conform_30_to_2997_on_silent_broll():
    a = _asset(rate="30")
    d = _dec(a, src_out=300, mode="creative_conform", audio_role="muted")     # planner, via the default policy
    assert validate_decision(d, a, conform_policy=default_conform_policy()) == []
    assert d.tl_out - d.tl_in == d.src_out - d.src_in == 300                 # frame count = source frames
    assert d.tl_seconds() / d.real_seconds() == Fraction(1001, 1000)          # +0.1 %
    assert d.speed == Fraction(1000, 1001)


def test_planner_creative_conform_needs_policy_and_silence():
    a = _asset(rate="30")
    d = _dec(a, mode="creative_conform", audio_role="muted")
    assert "conform.policy" in _codes(validate_decision(d, a))                 # no policy given
    loud = _dec(a, mode="creative_conform", audio_role="location")
    assert "conform.policy" in _codes(validate_decision(loud, a, conform_policy=default_conform_policy()))


def test_speech_in_range_requires_sync_flag():
    a = _asset(rate="30")
    d = _dec(a)                                     # 0..10 s, flag false
    assert "sync.flag" in _codes(validate_decision(d, a, speech_spans=[(4.0, 6.5)]))
    assert validate_decision(d, a, speech_spans=[(12.0, 13.0)]) == []
    assert validate_decision(_dec(a, audio_sync_required=True), a, speech_spans=[(4.0, 6.5)]) == []


@pytest.mark.parametrize("rate", ["25", "24"])
def test_creative_conform_non_ntsc_ratio_is_realtime_only(rate):
    a = _asset(rate=rate)
    d = _dec(a, mode="creative_conform", audio_role="muted", decision_source="owner")
    assert "conform.ratio" in _codes(validate_decision(d, a))


def test_creative_conform_on_vfr_is_rejected():
    a = _asset("b", rate="30", vfr=True)
    d = _dec(a, mode="creative_conform", audio_role="muted", decision_source="owner")
    assert "conform.vfr" in _codes(validate_decision(d, a, pts=lambda f: Fraction(f, 30)))


def test_slow_motion_needs_high_rate_and_frame_for_frame():
    a = _asset(rate="30")
    assert "slow_motion.rate" in _codes(validate_decision(_dec(a, mode="slow_motion", decision_source="owner"), a))
    h = _asset(rate="120", frames=1200)
    bad = _dec(h, src_out=240, mode="slow_motion", tl_out=100, decision_source="owner")
    assert "duration.frame_for_frame" in _codes(validate_decision(bad, h))


def test_conform_policy_lists_ntsc_pairs_only():
    p = default_conform_policy()
    assert conform_allows(p, Fraction(30), NTSC, "creative_conform", audio_role="muted", sync=False)
    assert conform_allows(p, Fraction(24), Fraction(24000, 1001), "creative_conform", audio_role="music", sync=False)
    assert not conform_allows(p, Fraction(25), NTSC, "creative_conform", audio_role="muted", sync=False)
    assert not conform_allows(p, Fraction(30), NTSC, "creative_conform", audio_role="dialogue", sync=False)
    assert not conform_allows(p, Fraction(30), NTSC, "creative_conform", audio_role="muted", sync=True)
    assert p.kind == "conform_policy" and p.recipe_id == "conform_policy@1"


# --- ranges, originals, moments ------------------------------------------------------------------------------
def test_source_range_inside_asset_and_rate_matches():
    a = _asset(rate="30", frames=200)
    assert "range.asset" in _codes(validate_decision(_dec(a, src_out=300), a))
    assert "rate.mismatch" in _codes(validate_decision(_dec(a, src_out=100, src_rate="25"), a))


def test_sidecar_or_proxy_asset_is_not_an_original():
    lrf = _asset("c", rate="30", kind=AssetKind.SIDECAR, sidecar_of=_aid("a"))
    assert "asset.not_original" in _codes(validate_decision(_dec(lrf), lrf))
    assert "asset.mismatch" in _codes(validate_decision(_dec(_asset("a")), _asset("d")))


def _moment(a, src_in, src_out):
    return Moment(moment_id=make_moment_id(a.asset_id, src_in, src_out, "rules"),
                  shot_id=make_shot_id(a.asset_id, 0), asset_id=a.asset_id, src_in=src_in, src_out=src_out,
                  rate=a.rate, kind="action", salience=0.5, source="rules", provenance=RUN, recipe_version="m@1")


def test_source_range_inside_moment_and_shot():
    a = _asset(rate="30")
    m = _moment(a, 60, 300)
    shot = Shot(shot_id=make_shot_id(a.asset_id, 0), asset_id=a.asset_id, index=0, src_in=0, src_out=600,
                rate="30", boundary_method="scdet", recipe_version="s@1")
    ok = _dec(a, src_in=90, src_out=270, moment_id=m.moment_id, shot_id=shot.shot_id)
    assert validate_decision(ok, a, moment=m, shot=shot) == []
    out = _dec(a, src_in=30, src_out=270, moment_id=m.moment_id)
    assert "range.moment" in _codes(validate_decision(out, a, moment=m))
    assert "moment.unknown" in _codes(validate_decision(out, a))
    past = _dec(a, src_in=500, src_out=700, shot_id=shot.shot_id)
    assert "range.shot" in _codes(validate_decision(past, a, shot=shot))


def test_photo_decisions():
    p = _asset("e", rate=None, frames=None, kind=AssetKind.PHOTO)
    d = _dec(p, src_in=0, src_out=1, real=(0, 0), tl_out=120, src_rate="30000/1001",
             photo_move_recipe_id="photo_move:kb@1", photo_move_recipe_digest="d" * 64, audio_role="muted")
    assert validate_decision(d, p) == []
    no_move = _dec(p, src_in=0, src_out=1, real=(0, 0), tl_out=120, src_rate="30000/1001", audio_role="muted")
    assert "photo.move" in _codes(validate_decision(no_move, p))


def test_excluded_asset_rejected():
    a = _asset(rate="30", status="excluded")
    assert "asset.status" in _codes(validate_decision(_dec(a), a))


# --- timeline contiguity -------------------------------------------------------------------------------------
def _timeline():
    return Timeline(timeline_id=TL, name="t", decision_source="planner")


def test_v1_contiguous_from_zero_and_no_overlap_on_audio():
    a = _asset(rate="30000/1001", frames=9000)
    v = [_dec(a, 0, src_in=0, src_out=300, tl_in=0), _dec(a, 1, src_in=300, src_out=600, tl_in=300)]
    assert check_tracks(_timeline(), v) == []
    gap = [v[0], _dec(a, 1, src_in=300, src_out=600, tl_in=310)]
    assert "track.gap" in _codes(check_tracks(_timeline(), gap))
    overlap = [v[0], _dec(a, 1, src_in=300, src_out=600, tl_in=290)]
    assert "track.overlap" in _codes(check_tracks(_timeline(), overlap))
    late = [_dec(a, 0, src_in=0, src_out=300, tl_in=5)]
    assert "track.start" in _codes(check_tracks(_timeline(), late))
    aud = [_dec(a, 0, track="A1", src_in=0, src_out=300, tl_in=0, audio_role="music"),
           _dec(a, 1, track="A1", src_in=300, src_out=600, tl_in=400, audio_role="music")]
    assert check_tracks(_timeline(), v + aud) == []                         # gaps allowed on audio tracks
    aud_ov = [aud[0], _dec(a, 1, track="A1", src_in=300, src_out=600, tl_in=200, audio_role="music")]
    assert "track.overlap" in _codes(check_tracks(_timeline(), v + aud_ov))
    swapped = [_dec(a, 0, src_in=300, src_out=600, tl_in=300), _dec(a, 1, src_in=0, src_out=300, tl_in=0)]
    assert "track.order" in _codes(check_tracks(_timeline(), swapped))


def test_timeline_rate_and_id_must_match():
    a = _asset(rate="30")
    other = Timeline(timeline_id="timeline:other", name="t", decision_source="planner")
    assert "timeline.mismatch" in _codes(check_tracks(other, [_dec(a)]))
    t25 = Timeline(timeline_id=TL, name="t", rate="25", decision_source="planner")
    assert "timeline.rate" in _codes(check_tracks(t25, [_dec(a)]))


def test_validate_timeline_collects_and_assert_raises():
    a = _asset(rate="30000/1001", frames=9000)
    good = [_dec(a, 0, src_in=0, src_out=300), _dec(a, 1, src_in=300, src_out=600, tl_in=300)]
    assert validate_timeline(_timeline(), good, {a.asset_id: a}) == []
    bad = good + [_dec(a, 2, src_in=600, src_out=9600, tl_in=600)]
    issues = validate_timeline(_timeline(), bad, {a.asset_id: a})
    assert "range.asset" in _codes(issues)
    with pytest.raises(EditValidationError) as exc:
        assert_valid(_timeline(), bad, {a.asset_id: a})
    assert exc.value.issues == issues
    missing = validate_timeline(_timeline(), good, {})
    assert "asset.unknown" in _codes(missing)
    assert validate_timeline(_timeline(), good, {a.asset_id: a}) == validate_timeline(_timeline(), list(reversed(good)),
                                                                                       {a.asset_id: a})


def test_dissolve_longer_than_clip_rejected():
    a = _asset(rate="30")
    d = _dec(a, src_out=30, transition_in="dissolve:60")
    assert "transition.length" in _codes(validate_decision(d, a))


# --- approval state: only ReviewDecisions change it ----------------------------------------------------------
def test_approval_state_uses_latest_owner_review():
    t0 = datetime(2025, 3, 21, 10, tzinfo=timezone.utc)
    t1 = datetime(2025, 3, 21, 11, tzinfo=timezone.utc)
    r0 = ReviewDecision(review_id="review:cp4:1", gate="cp4", subject_id="dirs:1", choice="select:a",
                        created_at=t0)
    r1 = ReviewDecision(review_id="review:cp4:2", gate="cp4", subject_id="dirs:1", choice="select:b",
                        notes="more scenery", created_at=t1)
    r5 = ReviewDecision(review_id="review:cp5:1", gate="cp5", subject_id="dirs:1", choice="approve", created_at=t0)
    assert approval_state([r1, r0, r5], "cp4", "dirs:1") == r1
    assert approval_state([r0, r5], "cp5", "dirs:1") == r5
    assert approval_state([], "cp4", "dirs:1") is None
    other = ReviewDecision(review_id="review:cp4:3", gate="cp4", subject_id="dirs:2", choice="reject",
                           created_at=t1.replace(hour=12))
    assert approval_state([r0, r1, other], "cp4", "dirs:1") == r1         # another subject never counts
    assert approval_state([r0, r1, other], "cp4", "dirs:2") == other


# --- review fixes (54b0a0f review) --------------------------------------------------------------------------
def test_vfr_without_pts_fails_closed_in_every_mode():
    a = _asset("b", rate="120", frames=1896, vfr=True)
    for mode, src in (("slow_motion", "owner"), ("creative_conform", "owner"), ("realtime", "planner")):
        d = _dec(a, src_out=480, mode=mode, real=(0, 1), decision_source=src, audio_role="muted",
                 tl_out=480 if mode != "realtime" else 30)
        assert "real_span.unverified" in _codes(validate_decision(d, a)), mode
    # with real pts the claimed (0, 1) s span over 480 frames is exposed, and speech in the real span is caught
    d = _dec(a, src_out=480, mode="slow_motion", real=(0, 1), decision_source="owner", audio_role="muted", tl_out=480)
    codes = _codes(validate_decision(d, a, pts=VFR_SAMPLES, speech_spans=[(5.0, 6.0)]))
    assert "real_span.mismatch" in codes


def test_bad_range_or_missing_rate_reports_unverified():
    a = _asset(rate="30", frames=200)
    assert "real_span.unverified" in _codes(validate_decision(_dec(a, src_out=300), a))
    norate = _asset(rate=None, frames=None)
    assert "real_span.unverified" in _codes(validate_decision(_dec(norate, src_rate="30"), norate))


def test_audio_only_assets_are_t15():
    m = _asset("f", rate=None, frames=None, kind=AssetKind.AUDIO)
    d = _dec(m, track="A2", src_rate="30", audio_role="music")
    issues = validate_decision(d, m)
    assert [i.code for i in issues] == ["asset.audio_unsupported"] and "T15" in issues[0].message


def test_source_real_span_end_of_last_frame():
    a = _asset("b", rate="30", frames=900, vfr=True)

    def pts(f):
        if f >= 900:
            raise AssertionError("no pts beyond the last frame")
        return Fraction(f, 30)
    assert source_real_span(a, 0, 900, pts=pts) == (0, Fraction(900, 30))       # last pts + preceding interval
    assert source_real_span(a, 0, 900, pts=pts, last_frame_duration=Fraction(1, 20)) == (0, Fraction(899, 30)
                                                                                         + Fraction(1, 20))
    assert source_real_span(a, 0, 899, pts=pts) == (0, Fraction(899, 30))       # next frame's pts


def test_speech_spans_on_audio_clock_shifted_by_av_offset():
    a = _asset(rate="30")                                    # decision covers video-clock 0..10 s
    d = _dec(a, av_offset_s="1/2")                           # audio stream starts 0.5 s after the video
    assert validate_decision(d, a, speech_spans=[(9.7, 9.9)]) == []           # = 10.2..10.4 s on the video clock
    assert "sync.flag" in _codes(validate_decision(_dec(a), a, speech_spans=[(9.7, 9.9)]))   # no offset: inside
    late = _dec(a, av_offset_s="-1/2")                       # audio starts first: 10.2 s audio = 9.7 s video
    assert "sync.flag" in _codes(validate_decision(late, a, speech_spans=[(10.2, 10.4)]))


def test_dissolve_handles():
    a = _asset(rate="30000/1001", frames=900)
    assert "transition.handles" in _codes(validate_decision(_dec(a, src_in=0, src_out=300,
                                                                 transition_in="dissolve:10"), a))
    assert validate_decision(_dec(a, src_in=10, src_out=310, transition_in="dissolve:10"), a) == []
    assert "transition.handles" in _codes(validate_decision(_dec(a, src_in=600, src_out=900,
                                                                 transition_out="dissolve:10"), a))
    assert validate_decision(_dec(a, src_in=590, src_out=890, transition_out="dissolve:10"), a) == []
    c25 = _asset(rate="25", frames=900)       # realtime 25 fps: 12 timeline frames = 10.01 -> 11 source frames
    assert validate_decision(_dec(c25, src_in=11, src_out=261, transition_in="dissolve:12"), c25) == []
    assert "transition.handles" in _codes(validate_decision(_dec(c25, src_in=10, src_out=260,
                                                                 transition_in="dissolve:12"), c25))


def test_paired_transitions():
    a = _asset(rate="30000/1001", frames=9000)
    v = [_dec(a, 0, src_in=100, src_out=400, transition_out="dissolve:10"),
         _dec(a, 1, src_in=500, src_out=800, tl_in=300, transition_in="dissolve:10")]
    assert check_tracks(_timeline(), v) == []
    v[1] = _dec(a, 1, src_in=500, src_out=800, tl_in=300)
    assert "transition.pair" in _codes(check_tracks(_timeline(), v))


def test_link_groups():
    a = _asset(rate="30000/1001", frames=9000)
    v = _dec(a, 0, src_in=300, src_out=600, link_group="link:1")
    straight = _dec(a, 0, track="A1", src_in=300, src_out=600, link_group="link:1")
    assert check_tracks(_timeline(), [v, straight]) == []
    jcut = _dec(a, 0, track="A1", src_in=285, src_out=600, tl_in=0, link_group="link:1", link_offset=-15)
    assert "link.offset" in _codes(check_tracks(_timeline(), [v, jcut]))     # starts at 0, not -15
    v2 = _dec(a, 1, src_in=300, src_out=600, tl_in=300, link_group="link:2")
    j2 = _dec(a, 0, track="A1", src_in=285, src_out=600, tl_in=285, link_group="link:2", link_offset=-15)
    head = _dec(a, 0, src_in=0, src_out=300)
    assert check_tracks(_timeline(), [head, v2, j2]) == []                  # J-cut: audio leads by 15 frames
    drift = _dec(a, 0, track="A1", src_in=330, src_out=630, tl_in=285, link_group="link:2", link_offset=-15)
    assert "link.sync" in _codes(check_tracks(_timeline(), [head, v2, drift]))
    other = _asset("c", rate="30000/1001", frames=9000)
    foreign = _dec(other, 0, track="A1", src_in=300, src_out=600, link_group="link:1")
    assert "link.asset" in _codes(check_tracks(_timeline(), [v, foreign]))
    assert "link.audio" in _codes(check_tracks(_timeline(), [v]))
    far = _dec(a, 0, track="A1", src_in=300, src_out=600, tl_in=2000, link_group="link:1", link_offset=2000)
    assert "link.overlap" in _codes(check_tracks(_timeline(), [v, far]))


def test_realtime_tl_out_rule():
    assert realtime_tl_out(Fraction(0), Fraction(10), NTSC) == 300          # 299.7 -> 300
    assert realtime_tl_out(Fraction(10), Fraction(10), NTSC) == 599         # 599.4 -> 599 (cumulative)
    assert realtime_tl_out(Fraction(0), Fraction(1, 2), Fraction(5)) == 2   # 2.5 -> 2 (ties to even)
    assert realtime_tl_out(Fraction(0), Fraction(3, 2), Fraction(5)) == 8   # 7.5 -> 8
    # a long timeline does not drift: 400 x 10 s at 30 fps-source = cumulative exact
    cum, prev = Fraction(0), 0
    for _ in range(400):
        out = realtime_tl_out(cum, Fraction(10), NTSC)
        assert abs((out - prev) - Fraction(10) * NTSC) <= 1
        cum, prev = cum + 10, out
    assert prev == round(Fraction(4000) * NTSC)


def test_planner_realtime_events_follow_the_rule_exactly():
    a = _asset(rate="30", frames=9000)                        # 10 s clips: 299.7 frames each on 29.97
    tls, cum, prev = [], Fraction(0), 0
    for i in range(3):
        out = realtime_tl_out(cum, Fraction(10), NTSC)
        tls.append((prev, out))
        cum, prev = cum + 10, out
    assert tls == [(0, 300), (300, 599), (599, 899)]
    good = [_dec(a, i, src_in=300 * i, src_out=300 * (i + 1), tl_in=t0, tl_out=t1) for i, (t0, t1) in enumerate(tls)]
    assert validate_timeline(_timeline(), good, {a.asset_id: a}) == []
    off = good[:2] + [_dec(a, 2, src_in=600, src_out=900, tl_in=599, tl_out=898)]     # within +-1, not the rule
    assert "duration.realtime_rule" in _codes(validate_timeline(_timeline(), off, {a.asset_id: a}))
    owner = good[:2] + [_dec(a, 2, src_in=600, src_out=900, tl_in=599, tl_out=898, decision_source="owner")]
    assert validate_timeline(_timeline(), owner, {a.asset_id: a}) == []     # +-1 guard only


def test_av_offset_must_be_consistent_per_asset():
    a = _asset(rate="30000/1001", frames=9000)
    one = [_dec(a, 0, src_in=0, src_out=300, av_offset_s="1/2"),
           _dec(a, 1, src_in=300, src_out=600, tl_in=300, av_offset_s="1/2")]
    assert validate_timeline(_timeline(), one, {a.asset_id: a}) == []
    two = [one[0], _dec(a, 1, src_in=300, src_out=600, tl_in=300)]
    assert "av_offset.inconsistent" in _codes(validate_timeline(_timeline(), two, {a.asset_id: a}))
