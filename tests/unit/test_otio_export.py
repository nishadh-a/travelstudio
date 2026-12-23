"""M3 T12: SQLite EDL -> OTIO 0.18 (originals as media, proxies/plates as metadata, explicit gaps, markers,
timing modes incl. VFR real time, muted / speech-muted audio kept as clips) + the round trip through the reader."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import opentimelineio as otio
import pytest

from travelstudio.catalog import db
from travelstudio.core.models import (Analysis, AssetKind, EditDecision, EditMarker, FramingRecipe, MediaAsset,
                                      ModelRun, ProxyRecord, Shot, SpeechPayload, SpeechSegment, StreamInfo, Timeline,
                                      make_edit_id, make_moment_id, make_shot_id)
from travelstudio.editorial.conform import realtime_tl_out, source_real_span
from travelstudio.editorial.validation import check_tracks
from travelstudio.interchange import otio_export as ox

NTSC = Fraction(30000, 1001)
TL = "timeline:t12"
BF = FramingRecipe()
FF = FramingRecipe(recipe_id="fill_frame@1")
RUN = ModelRun(provider="local", model="whisper", created_at=datetime(2025, 3, 21, tzinfo=timezone.utc))
ROOT = "/orig/Raw Footage"


def aid(c):
    return "sha256:" + c * 64


def _streams(w, h, audio=True):
    s = [StreamInfo(index=0, codec_type="video", width=w, height=h)]
    if audio:
        s.append(StreamInfo(index=1, codec_type="audio", sample_rate=48000, channels=2))
    return s


# mixed rates: 29.97 DJI, 30 iPhone, 25 Canon landscape, VFR Meta (nominal 600/19), iPhone 120 slo-mo (VFR), a photo
ASSETS = {
    "a": dict(name="DJI_0001 City Ride.MP4", rate="30000/1001", frames=900, w=1080, h=1920),
    "b": dict(name="IMG_0002.MOV", rate="30", frames=900, w=1080, h=1920),
    "c": dict(name="Canon R7 #3.MP4", rate="25", frames=600, w=1920, h=1080),
    "d": dict(name="meta glasses é.mp4", rate="600/19", frames=400, w=1080, h=1920, vfr=True),
    "e": dict(name="IMG_0005 slomo.MOV", rate="120", frames=1896, w=1080, h=1920, vfr=True),
    "f": dict(name="group hug.HEIC", kind=AssetKind.PHOTO, w=3024, h=4032),
}
D_PTS = [(0, Fraction(0)), (400, Fraction(14))]           # Meta clip: nominal 12.67 s, real 14 s
E_PTS = [(0, Fraction(0)), (1896, Fraction(265, 4))]      # iPhone slo-mo: nominal 15.8 s, real 66.25 s
PTS = {"d": D_PTS, "e": E_PTS}


def make_asset(c):
    spec = ASSETS[c]
    kind = spec.get("kind", AssetKind.VIDEO)
    photo = kind == AssetKind.PHOTO
    return MediaAsset(asset_id=aid(c), paths=[f"{ROOT}/{spec['name']}"], size=1, kind=kind,
                      format="heic" if photo else "mp4", rate=None if photo else spec["rate"],
                      vfr=spec.get("vfr", False), frame_count=None if photo else spec["frames"],
                      width=spec["w"], height=spec["h"], display_width=spec["w"], display_height=spec["h"],
                      streams=_streams(spec["w"], spec["h"], audio=not photo))


def _real(asset, src_in, src_out):
    pts = next((v for c, v in PTS.items() if aid(c) == asset.asset_id), None)
    return source_real_span(asset, src_in, src_out, pts=pts)


def _dec(asset, track, seq, src_in, src_out, tl_in, tl_out, *, mode="realtime", framing=BF, real=None, **kw):
    real = real if real is not None else _real(asset, src_in, src_out)
    video = track.startswith("V")
    base = dict(edit_id=make_edit_id(TL, track, seq), timeline_id=TL, seq=seq, track=track, asset_id=asset.asset_id,
                src_rate=asset.rate or NTSC, src_in=src_in, src_out=src_out, src_real_in=real[0], src_real_out=real[1],
                tl_in=tl_in, tl_out=tl_out, timing_mode=mode, audio_sync_required=False,
                framing_recipe_id=framing.recipe_id if video else None,
                framing_recipe_digest=framing.digest() if video else None,
                audio_role="muted" if video else "location", decision_source="planner",
                rationale=f"why {track}{seq}")
    base.update(kw)
    return EditDecision(**base)


def synthetic():
    """A planner-valid EDL: mixed rates, one VFR realtime clip, one slow-motion clip, one photo, one dissolve,
    two audio tracks with a gap, a muted clip and a speech-muted location clip."""
    A = {c: make_asset(c) for c in ASSETS}
    v1, cum, t = [], Fraction(0), 0

    def realtime(c, src_in, src_out, **kw):
        nonlocal cum, t
        real = _real(A[c], src_in, src_out)
        out = realtime_tl_out(cum, real[1] - real[0], NTSC)
        d = _dec(A[c], "V1", len(v1), src_in, src_out, t, out, real=real, **kw)
        v1.append(d)
        cum, t = cum + real[1] - real[0], out
        return d

    def other(c, src_in, src_out, n, **kw):
        nonlocal cum, t
        d = _dec(A[c], "V1", len(v1), src_in, src_out, t, t + n, **kw)
        v1.append(d)
        t = t + n
        cum = Fraction(t) / NTSC
        return d

    moment = make_moment_id(aid("a"), 30, 330, "rules")
    a0 = realtime("a", 30, 330, moment_id=moment, shot_id=make_shot_id(aid("a"), 0),
                  markers=[EditMarker(tl_frame=45, label="tram doors open", moment_id=moment)],
                  link_group="link:a0")
    b1 = realtime("b", 60, 360, transition_out="dissolve:10")
    c2 = realtime("c", 50, 300, framing=FF, transition_in="dissolve:10")
    d3 = realtime("d", 40, 240, link_group="link:d3")          # src_in > 0 on every timing mode
    e4 = other("e", 100, 340, 240, mode="slow_motion", decision_source="owner")
    f5 = other("f", 0, 1, 120, real=(0, 0), photo_move_recipe_id="photo_move:push@1",
               photo_move_recipe_digest="c" * 64, rationale="the warm hug ending (N4)")
    a = [
        _dec(A["a"], "A1", 0, 30, 330, a0.tl_in, a0.tl_out, audio_sync_required=True, link_group="link:a0",
             gain_db=-3.0),
        _dec(A["b"], "A1", 1, 60, 360, b1.tl_in, b1.tl_out, gain_db=0.0),
        # gap on A1 under c2
        _dec(A["d"], "A1", 2, 40, 240, d3.tl_in, d3.tl_out, link_group="link:d3", audio_role="muted",
             gain_db=-6.0),
        _dec(A["e"], "A2", 0, 1500, 1740, e4.tl_in, e4.tl_out, mode="slow_motion", decision_source="owner"),
    ]
    tl = Timeline(timeline_id=TL, name="Through Their Eyes", decision_source="planner")
    decisions = v1 + a
    assert check_tracks(tl, decisions) == []
    return tl, decisions, A


SPEECH = {aid("a"): [(Fraction(2), Fraction(4))]}       # audio clock, seconds from the asset start


def catalog(tmp_path, *, edit_proxies=True):
    """A real tmp catalog holding the synthetic timeline (originals online, proxies recorded)."""
    tl, decisions, A = synthetic()
    tmp_path.mkdir(parents=True, exist_ok=True)
    conn = db.connect(tmp_path / "catalog.db")
    for c, a in A.items():
        db.upsert_asset(conn, a)
        db.record_path(conn, a.paths[0], a.asset_id, 1, 1)
        if a.kind == AssetKind.VIDEO:
            db.put_proxy(conn, ProxyRecord(asset_id=a.asset_id, method="generated",
                                           path=f"/proj/proxies/{c}.mp4", recipe_version="proxy@2"))
    db.put_recipe(conn, BF)
    db.put_recipe(conn, FF)
    db.put_timeline(conn, tl)
    db.replace_edit_decisions(conn, TL, decisions)
    return conn, tl, decisions, A


def inputs(tmp_path, **kw):
    conn, *_ = catalog(tmp_path)
    kw.setdefault("speech", SPEECH)
    return ox.load_inputs(conn, TL, pins={}, **kw)


def clips(track):
    return [c for c in track if isinstance(c, otio.schema.Clip)]


# --- structure -----------------------------------------------------------------------------------------------
def test_tracks_and_media_are_originals(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    names = [t.name for t in tl.tracks]
    assert names == ["V1", "V2", "V3", "A1", "A2"]
    kinds = {t.name: t.kind for t in tl.tracks}
    assert kinds["V1"] == otio.schema.TrackKind.Video and kinds["A1"] == otio.schema.TrackKind.Audio
    originals = {Path(f"{ROOT}/{s['name']}").as_uri() for s in ASSETS.values()}
    for clip in tl.find_clips():
        ref = clip.media_reference
        assert isinstance(ref, otio.schema.ExternalReference)
        assert ref.target_url in originals, ref.target_url        # no render given: originals only
        assert "proxies" not in ref.target_url
    # percent-encoded file URLs (spaces, '#', non-ASCII)
    assert any("Raw%20Footage/Canon%20R7%20%233.MP4" in c.media_reference.target_url for c in tl.find_clips())
    assert any("%C3%A9.mp4" in c.media_reference.target_url for c in tl.find_clips())


def test_proxies_and_plates_in_metadata_only(tmp_path):
    inp = inputs(tmp_path, renders={make_edit_id(TL, "V1", 0): {"plate": "/proj/render_cache/plate_a0.mp4"}})
    tl = ox.build_otio(inp)[0]
    v1 = clips(tl.tracks[0])
    meta = v1[0].metadata["travelstudio"]
    assert meta["role"] == "plate"
    assert meta["plate"]["path"] == "/proj/render_cache/plate_a0.mp4"
    assert meta["plate"]["recipe_id"] == "blurred_fill@1" and meta["plate"]["digest"] == BF.digest()
    assert v1[0].media_reference.metadata["travelstudio"]["proxy"]["path"] == "/proj/proxies/a.mp4"
    urls = {c.media_reference.target_url for c in tl.find_clips()}
    assert not any("render_cache/plate" in u or "/proxies/" in u for u in urls)


def test_proxy_as_media_reference_is_refused(tmp_path):
    inp = inputs(tmp_path)
    bad = dict(inp.originals)
    bad[aid("a")] = "/proj/proxies/a.mp4"
    with pytest.raises(ox.ExportError, match="proxy"):
        ox.build_otio(inp.replace(originals=bad))
    inp2 = inputs(tmp_path / "x", renders={make_edit_id(TL, "V1", 5): {"move_clip": "/proj/proxies/b.mp4"}})
    with pytest.raises(ox.ExportError, match="proxy"):
        ox.build_otio(inp2)


def test_blurred_fill_layers_and_fill_frame(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    v1, v2 = tl.tracks[0], tl.tracks[1]
    roles1 = [c.metadata["travelstudio"]["role"] for c in clips(v1)]
    assert roles1 == ["plate", "plate", "fill", "plate", "plate", "plate"]
    assert [e.effect_name for e in clips(v1)[0].effects] == ["travelstudio.blurred_fill_background"]
    # fill_frame (Canon landscape): the original fills V1 and V2 holds an explicit gap
    v2_items = [x for x in v2 if not isinstance(x, otio.schema.Transition)]
    assert isinstance(v2_items[2], otio.schema.Gap)
    assert v2.range_of_child(v2_items[2]).duration == clips(v1)[2].source_range.duration
    assert [c.metadata["travelstudio"]["role"] for c in clips(v2)] == ["fit"] * 4 + ["still"]


def test_photo_layers(tmp_path):
    move = "/proj/render_cache/move_f5.mp4"
    tl, log = ox.build_otio(inputs(tmp_path, renders={make_edit_id(TL, "V1", 5): {"move_clip": move}}))
    v2, v3 = tl.tracks[1], tl.tracks[2]
    last = clips(v2)[-1]
    assert last.metadata["travelstudio"]["role"] == "move_clip"
    assert last.media_reference.target_url == Path(move).as_uri()
    assert last.media_reference.metadata["travelstudio"]["kind"] == "render"
    assert v3.enabled is False
    (orig,) = clips(v3)
    assert orig.enabled is False and orig.metadata["travelstudio"]["role"] == "photo_original"
    assert orig.media_reference.target_url == Path(f"{ROOT}/group hug.HEIC").as_uri()
    assert v3.range_of_child(orig) == v2.range_of_child(last)
    assert isinstance(v3[0], otio.schema.Gap)                       # explicit lead gap on V3
    constructs = {e["construct"] for e in log.entries()}
    assert "photo.move" in constructs and "photo.move_unrendered" not in constructs


def test_unrendered_photo_move_falls_back_to_the_still(tmp_path):
    tl, log = ox.build_otio(inputs(tmp_path))
    last = clips(tl.tracks[1])[-1]
    assert last.metadata["travelstudio"]["role"] == "still"
    assert last.metadata["travelstudio"]["photo_move"] == {"recipe_id": "photo_move:push@1", "digest": "c" * 64,
                                                           "rendered": False}
    assert "photo.move_unrendered" in {e["construct"] for e in log.fallbacks()}


def test_explicit_gaps_on_audio(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    a1 = tl.tracks[3]
    items = list(a1)
    assert [type(x).__name__ for x in items] == ["Clip", "Clip", "Gap", "Clip"]
    _, decisions, _ = synthetic()
    c2 = [d for d in decisions if d.edit_id == make_edit_id(TL, "V1", 2)][0]
    gap = a1.range_of_child(items[2])
    assert (gap.start_time.value, gap.duration.value) == (c2.tl_in, c2.tl_frames)
    a2 = tl.tracks[4]
    assert isinstance(a2[0], otio.schema.Gap)                      # A2 starts with a lead gap


def test_timing_modes(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    by_id = {c.metadata["travelstudio"]["edit_id"]: c for c in clips(tl.tracks[1])}
    a0 = by_id[make_edit_id(TL, "V1", 0)]
    assert a0.effects == [] or all(not isinstance(e, otio.schema.LinearTimeWarp) for e in a0.effects)
    d3 = by_id[make_edit_id(TL, "V1", 3)]
    (warp,) = [e for e in d3.effects if isinstance(e, otio.schema.LinearTimeWarp)]
    meta = d3.metadata["travelstudio"]
    assert meta["timing_mode"] == "realtime" and meta["vfr"] is True
    assert meta["src_real_in"] == "7/5" and meta["src_real_out"] == "42/5"
    # exactly src 40..240 (nominal axis) plays over the realtime duration
    frames = Fraction(meta["tl_out"] - meta["tl_in"])
    assert Fraction(meta["frame_axis_speed"]) == Fraction(200) / Fraction(600, 19) / (frames / NTSC)
    assert warp.time_scalar == pytest.approx(float(Fraction(meta["frame_axis_speed"])))
    e4 = by_id[make_edit_id(TL, "V1", 4)]
    (warp,) = [e for e in e4.effects if isinstance(e, otio.schema.LinearTimeWarp)]
    assert e4.metadata["travelstudio"]["timing_mode"] == "slow_motion"
    assert Fraction(e4.metadata["travelstudio"]["speed"]) == Fraction(30000, 1001) / 120
    assert warp.time_scalar == pytest.approx(30000 / 1001 / 120)
    # AUDIO is clocked in real time: start = src_real_in, speed = real span / record duration (never the nominal
    # frame-axis warp, which would stretch the slo-mo ride sound ~4x)
    a2 = clips(tl.tracks[4])[0]
    m = a2.metadata["travelstudio"]
    assert m["source_axis"] == "real_time"
    assert a2.source_range.start_time.to_seconds() == pytest.approx(float(Fraction(m["src_real_in"])))
    (aw,) = [e for e in a2.effects if isinstance(e, otio.schema.LinearTimeWarp)]
    real = Fraction(m["src_real_out"]) - Fraction(m["src_real_in"])
    assert aw.time_scalar == pytest.approx(float(real / (Fraction(240) / NTSC)))
    assert 1.0 < aw.time_scalar < 1.1                         # ~real speed, not 0.25
    a1d = [c for c in clips(tl.tracks[3]) if c.metadata["travelstudio"]["edit_id"] == make_edit_id(TL, "A1", 2)][0]
    assert not [e for e in a1d.effects if isinstance(e, otio.schema.LinearTimeWarp)]   # VFR realtime audio: speed 1
    assert a1d.source_range.start_time.to_seconds() == pytest.approx(1.4)


def test_audio_mute_and_gain_metadata(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    a1 = {c.metadata["travelstudio"]["edit_id"]: c for c in clips(tl.tracks[3])}
    loc = a1[make_edit_id(TL, "A1", 0)].metadata["travelstudio"]["audio"]
    assert loc["role"] == "location" and loc["muted"] is False and loc["gain_db"] == -3.0
    # speech 2..4 s (audio clock, av_offset 0) inside src real 30/r..330/r: local 2-30/r .. 4-30/r s
    r = NTSC
    lo, hi = Fraction(2) - Fraction(30) / r, Fraction(4) - Fraction(30) / r
    import math
    assert [list(x) for x in loc["speech_mute"]["spans_src_real"]] == [["2/1", "4/1"]]
    assert [list(x) for x in loc["speech_mute"]["spans_tl"]] == [[math.floor(lo * r), math.ceil(hi * r)]]
    assert loc["speech_mute"]["source"] == "analyzed"
    muted = a1[make_edit_id(TL, "A1", 2)]
    m = muted.metadata["travelstudio"]["audio"]
    assert muted.enabled is True and m["muted"] is True and m["gain_db"] == -6.0 and m["effective_gain_db"] is None
    b = a1[make_edit_id(TL, "A1", 1)].metadata["travelstudio"]["audio"]
    # b was never speech-analysed: UNKNOWN, never "no speech" (fail open would contradict N8)
    assert b["speech_mute"]["source"] == "not_analyzed" and b["effective_gain_db"] == 0.0
    log = ox.build_otio(inputs(tmp_path / "s"))[1]
    assert make_edit_id(TL, "A1", 1) in {i for r in log.fallbacks() if r["construct"] == "audio.speech_unanalyzed"
                                         for i in r["edit_ids"]}
    clean = ox.build_otio(inputs(tmp_path / "t", speech={**SPEECH, aid("b"): []}))[0]
    bb = [c for c in clips(clean.tracks[3]) if c.metadata["travelstudio"]["edit_id"] == make_edit_id(TL, "A1", 1)]
    assert bb[0].metadata["travelstudio"]["audio"]["speech_mute"]["source"] == "analyzed"


def test_markers_carry_moment_and_rationale(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    marks = list(tl.tracks.markers)
    moment = make_moment_id(aid("a"), 30, 330, "rules")
    owner = [m for m in marks if m.name == "tram doors open"]
    assert owner and owner[0].marked_range.start_time.value == 45
    assert owner[0].metadata["travelstudio"]["moment_id"] == moment
    auto = [m for m in marks if m.metadata["travelstudio"].get("kind") == "event"]
    assert len(auto) == 6                                          # one per picture event
    first = sorted(auto, key=lambda m: m.marked_range.start_time.value)[0]
    assert first.metadata["travelstudio"]["moment_id"] == moment
    assert first.comment == "why V10"
    assert any(m.comment == "the warm hug ending (N4)" for m in auto)


def test_dissolve_is_a_centred_transition(tmp_path):
    tl = ox.build_otio(inputs(tmp_path))[0]
    for track in tl.tracks[:2]:
        (tr,) = [x for x in track if isinstance(x, otio.schema.Transition)]
        assert tr.transition_type == otio.schema.TransitionTypes.SMPTE_Dissolve
        assert (tr.in_offset.value, tr.out_offset.value) == (5, 5)
        assert tr.in_offset.rate == pytest.approx(float(NTSC))


def test_unsupported_edl_track_raises(tmp_path):
    inp = inputs(tmp_path)
    d = inp.decisions[0]
    extra = d.model_copy(update={"track": "V2", "edit_id": make_edit_id(TL, "V2", 0), "seq": 0, "markers": []})
    with pytest.raises(ox.ExportError, match="V2"):
        ox.build_otio(inp.replace(decisions=tuple(inp.decisions) + (extra,)))


# --- determinism + round trip ---------------------------------------------------------------------------------
def test_byte_identical_rerun(tmp_path):
    p1, p2 = tmp_path / "a.otio", tmp_path / "b.otio"
    ox.write_otio(inputs(tmp_path / "1"), p1)
    ox.write_otio(inputs(tmp_path / "2"), p2)
    assert p1.read_bytes() == p2.read_bytes()
    assert not list(tmp_path.glob("*.partial*"))


def test_round_trip_through_the_otio_reader(tmp_path):
    inp = inputs(tmp_path)
    path = tmp_path / "t.otio"
    ox.write_otio(inp, path)
    back = otio.adapters.read_from_file(str(path))
    events = ox.events_from_otio(back)
    expected = ox.expected_events(inp)
    assert ox.events_match(events, expected)
    # every source range lies inside its media's available range (VFR audio is real-time: past the nominal 15.8 s)
    for clip in back.find_clips():
        av = clip.media_reference.available_range
        if av is None:
            continue
        s0 = clip.source_range.start_time.to_seconds()
        scalar = 1.0
        for e in clip.effects:
            if isinstance(e, otio.schema.LinearTimeWarp):
                scalar *= e.time_scalar
        s1 = s0 + clip.source_range.duration.to_seconds() * scalar
        assert av.start_time.to_seconds() <= s0 and s1 <= av.end_time_exclusive().to_seconds() + 1e-6, clip.name
    a2 = [e for e in events if e["track"] == "A2"][0]
    assert a2["native_src_end_s"] > 1896 / 120
    # spot checks against the EDL itself (identity, ranges, order, record positions, durations)
    _, decisions, A = synthetic()
    by_track = {}
    for e in events:
        by_track.setdefault(e["track"], []).append(e)
    for d in decisions:
        layers = ["V2", "V1"] if d.track == "V1" else [d.track]     # fill_frame has no V2 layer
        ev = next(e for layer in layers for e in by_track[layer] if e["edit_id"] == d.edit_id)
        assert ev["asset_id"] == d.asset_id or ev["role"] == "move_clip"
        assert (ev["tl_in"], ev["tl_out"]) == (d.tl_in, d.tl_out)
        assert (ev["src_in"], ev["src_out"]) == (d.src_in, d.src_out)
        assert ev["src_rate"] == d.src_rate
        assert ev["target_url"] == Path(A[next(c for c in A if aid(c) == d.asset_id)].paths[0]).as_uri()
    order = [e["edit_id"] for e in by_track["V1"]]
    assert order == [make_edit_id(TL, "V1", i) for i in range(6)]
    # source ranges rebuilt from NATIVE OTIO fields (start, duration x time_scalar) agree with the EDL
    dec = {d.edit_id: d for d in decisions}
    for e in events:
        d = dec[e["edit_id"]]
        if e["source_axis"] == "nominal_frame_axis":
            assert e["native_src_start_s"] == pytest.approx(float(Fraction(d.src_in) / d.src_rate), abs=1e-6)
            tol = 1e-6 if (d.timing_mode != "realtime" or A[[c for c in A if aid(c) == d.asset_id][0]].vfr) \
                else float(1 / d.src_rate) + 1e-6           # CFR realtime: NLE cadence, +-1 source frame
            assert e["native_src_end_s"] == pytest.approx(float(Fraction(d.src_out) / d.src_rate), abs=tol)
        elif e["source_axis"] == "real_time":
            assert e["native_src_start_s"] == pytest.approx(float(d.src_real_in), abs=1e-6)
            tol = 1e-6 if d.timing_mode != "realtime" else float(1 / d.tl_rate) + 1e-6
            assert e["native_src_end_s"] == pytest.approx(float(d.src_real_out), abs=tol)
        else:                                               # stills / renders start at 0
            assert e["native_src_start_s"] == 0


def test_load_inputs_reads_speech_from_the_catalog(tmp_path):
    conn, *_ = catalog(tmp_path)
    s = Shot(shot_id=make_shot_id(aid("a"), 0), asset_id=aid("a"), index=0, src_in=0, src_out=900,
             rate="30000/1001", boundary_method="scdet", recipe_version="shots@1")
    db.replace_shots(conn, aid("a"), [s])
    seg = SpeechSegment(start=2.0, end=4.0, text="x", avg_logprob=-0.1, no_speech_prob=0.1)
    db.put_analysis(conn, Analysis(analysis_id=f"{s.shot_id}|speech", shot_id=s.shot_id, asset_id=aid("a"),
                                   level="L1", kind="speech", confidence=1.0, provenance=RUN,
                                   recipe_version="speech@2",
                                   payload=SpeechPayload(model="base", language="en", segments=[seg],
                                                         speech_ratio=0.2)))
    inp = ox.load_inputs(conn, TL, pins={})
    assert inp.speech[aid("a")] == [(Fraction(2), Fraction(4))]
    assert inp.proxies[aid("a")] == "/proj/proxies/a.mp4"
    assert inp.originals[aid("a")] == f"{ROOT}/{ASSETS['a']['name']}"
    assert "/proj/proxies/a.mp4" in inp.forbidden_paths


def test_unpaired_dissolves_are_fades_not_dropped(tmp_path):
    inp = inputs(tmp_path)
    ds = list(inp.decisions)
    i = next(k for k, d in enumerate(ds) if d.edit_id == make_edit_id(TL, "V1", 0))
    ds[i] = ds[i].model_copy(update={"transition_in": "dissolve:12"})
    log = ox.build_otio(inp.replace(decisions=tuple(ds)))[1]
    fades = [r for r in log.fallbacks() if r["construct"] == "transition.edge_fade"]
    assert fades and make_edit_id(TL, "V1", 0) in fades[0]["edit_ids"]


def test_dissolve_without_source_handle_fails_closed(tmp_path):
    inp = inputs(tmp_path)
    ds = list(inp.decisions)
    # incoming c2 starts at src 50 @25 fps (2 s of handle); move it to src 0 -> no frames before the cut
    i = next(k for k, d in enumerate(ds) if d.edit_id == make_edit_id(TL, "V1", 2))
    c = ds[i]
    real = (Fraction(0), Fraction(250, 25))
    ds[i] = c.model_copy(update={"src_in": 0, "src_out": 250, "src_real_in": real[0], "src_real_out": real[1]})
    with pytest.raises(ox.ExportError, match="handle|source before"):
        ox.build_otio(inp.replace(decisions=tuple(ds)))


def test_events_need_a_timeline_rate():
    tl = otio.schema.Timeline(name="x")
    tl.global_start_time = None
    with pytest.raises(ox.ExportError):
        ox.events_from_otio(tl)


def test_dtd_failure_writes_nothing(tmp_path, monkeypatch):
    from travelstudio.interchange import fcpxml as fx
    conn, *_ = catalog(tmp_path / "c")
    monkeypatch.setattr(fx, "dtd_validate", lambda p: "invalid (FCPXMLv1_10.dtd): boom")
    out = tmp_path / "out"
    with pytest.raises(ox.ExportError, match="DTD"):
        ox.export_timeline(conn, TL, out, pins={}, speech=SPEECH)
    assert not out.exists() or not list(out.iterdir())
