"""M3 T13: the Resolve read-back diff (`interchange.roundtrip`) against a fake Resolve object model: a clean import
diffs empty; a 1-frame source shift, a record shift, a wrong source, a missing clip, a track move, an enabled flip,
a wrong timeline rate and an un-normalised start timecode are each detected; timecode offsets are normalised and
reported (API first, ffprobe fallback)."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from tests.unit.test_otio_export import ASSETS, ROOT, aid, inputs
from tests.unit.test_resolve_fake import FakeResolve
from travelstudio.core.models import make_edit_id
from travelstudio.interchange import otio_export as ox
from travelstudio.interchange import roundtrip as rt

TL = "timeline:t12"


VFR_RATE = {f"{ROOT}/{ASSETS['d']['name']}": Fraction(29)}      # round(400 frames / 14 s)


def media_spec(inp, tc=None):
    out = {}
    for a in inp.assets.values():
        p = inp.originals[a.asset_id]
        out[p] = {"fps": None if a.rate is None else float(a.rate), "frames": a.frame_count,
                  "start_tc": (tc or {}).get(a.asset_id)}
        if a.vfr and a.asset_id == aid("d"):              # Resolve's own rate for a VFR file: frames / real length
            out[p]["resolve_fps"] = 29.0
    return out


def imported(tmp_path, *, tc=None, report_with_tc=False, timeline_start=108000):
    """The synthetic EDL exported to OTIO and imported into a fake Resolve project (media pre-imported)."""
    from tests.unit.test_resolve_adapter import with_vfr_duration
    inp = with_vfr_duration(inputs(tmp_path / "cat"))
    layout = ox.plan_layout(inp)
    plain = tmp_path / "t.otio"
    plain.write_text(ox.otio_text(inp, layout)[0])
    from travelstudio.interchange.resolve import resolve_otio     # what the adapter imports (Resolve-adapted)
    path = tmp_path / "t.resolve.otio"
    offsets = {inp.originals[a]: rt.tc_to_frames(t, inp.assets[a].rate) for a, t in (tc or {}).items()}
    dpath = inp.originals[aid("d")]
    resolve_otio(plain, path, offsets, Fraction(30000, 1001), {dpath: (VFR_RATE[dpath], 400)})
    r = FakeResolve([], media_spec(inp, tc), timeline_start=timeline_start)
    r.report_with_tc = report_with_tc
    project = r.GetProjectManager().CreateProject("TravelStudio test rc1")
    for k, v in {"timelineFrameRate": "29.97", "timelineResolutionWidth": "1920",
                 "timelineResolutionHeight": "1080"}.items():
        project.SetSetting(k, v)
    pool = project.GetMediaPool()
    pool.ImportMedia(list(media_spec(inp)))
    timeline = pool.ImportTimelineFromFile(str(path), {"importSourceClips": False})
    ident = {p: a for a, p in inp.originals.items()}
    return inp, layout, timeline, ident


def run(layout, timeline, ident, **kw):
    return rt.verify(timeline, rt.expected_events(layout, vfr_rates=VFR_RATE), identity=ident.get, **kw)


def fields(report, edit_id=None):
    return sorted({(m["edit_id"], m["field"]) for row in report["events"] for m in row["mismatches"]
                   if edit_id is None or m["edit_id"] == edit_id})


def item(timeline, kind, index, edit_id):
    return next(i for i in timeline.tracks[kind][index - 1] if f"[{edit_id}]" in i.name)


# --- clean ------------------------------------------------------------------------------------------------------
def test_clean_import_diffs_empty(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    report = run(layout, timeline, ident)
    assert report["ok"], (fields(report), report["missing"], report["extra"], report["timeline_mismatches"])
    assert report["missing"] == [] and report["extra"] == [] and report["order"] == []
    n = sum(1 for items in layout.tracks.values() for it in items if not it.is_gap)
    assert report["counts"]["expected"] == n == report["counts"]["paired"]
    # every field the plan names is compared on every non-still event
    row = next(r for r in report["events"] if r["edit_id"] == make_edit_id(TL, "V1", 1) and r["track"] == "V2")
    assert {"identity", "track", "tl_in", "duration", "src_in", "src_out", "clip_fps", "enabled"} <= set(row["checked"])
    assert report["timeline"]["start_frame"] == 108000


def test_timeline_start_offset_is_normalised(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path, timeline_start=0)
    assert run(layout, timeline, ident)["ok"]


def test_vfr_and_slow_motion_source_ranges_checked(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    report = run(layout, timeline, ident)
    e4 = next(r for r in report["events"] if r["edit_id"] == make_edit_id(TL, "V1", 4) and r["track"] == "V2")
    assert e4["expected"]["src_in"] == "100" and e4["expected"]["src_out"] == "340"
    assert "speed" in e4["checked"]


# --- injected faults ----------------------------------------------------------------------------------------------
def test_one_frame_source_shift_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 0)
    item(timeline, "video", 2, eid).src_start += 1
    report = run(layout, timeline, ident)
    assert not report["ok"]
    assert fields(report) == [(eid, "src_in")]


def test_record_shift_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "A1", 1)
    it = item(timeline, "audio", 1, eid)
    it.start += 1
    it.end += 1
    report = run(layout, timeline, ident)
    assert not report["ok"] and (eid, "tl_in") in fields(report)


def test_wrong_source_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 0)
    other = next(c for c in timeline.project.pool.all_items if c.path.endswith(ASSETS["b"]["name"]))
    item(timeline, "video", 2, eid).mpi = other
    report = run(layout, timeline, ident)
    assert not report["ok"]
    assert (eid, "identity") in fields(report)


def test_unknown_path_identity_fails_closed(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 0)
    ident.pop(inp.originals[aid("a")])                   # the catalog no longer vouches for the file
    report = run(layout, timeline, ident)
    assert not report["ok"] and (eid, "identity") in fields(report)


def test_missing_clip_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 2)
    timeline.tracks["video"][0].remove(item(timeline, "video", 1, eid))      # fill_frame: V1 only
    report = run(layout, timeline, ident)
    assert not report["ok"]
    assert [(m["edit_id"], m["track"]) for m in report["missing"]] == [(eid, "V1")]
    assert fields(report) == []                         # the rest still pairs and matches


def test_extra_clip_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    src = item(timeline, "video", 2, make_edit_id(TL, "V1", 0))
    from tests.unit.test_resolve_fake import FakeItem
    timeline.tracks["video"][1].append(FakeItem(timeline, "video", 2, name="stray.mov", mpi=src.mpi,
                                                start=200000, end=200010, src_start=0, src_end=10))
    report = run(layout, timeline, ident)
    assert not report["ok"] and len(report["extra"]) == 1


def test_track_move_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "A1", 0)
    it = item(timeline, "audio", 1, eid)
    timeline.tracks["audio"][0].remove(it)
    timeline.ensure("audio", 3).append(it)
    it.track = 3
    report = run(layout, timeline, ident)
    assert not report["ok"] and (eid, "track") in fields(report)


def test_enabled_state_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 5)
    timeline.SetTrackEnable("video", 3, True)            # V3 (photo originals) must be disabled
    item(timeline, "video", 3, eid).SetClipEnabled(True)
    report = run(layout, timeline, ident)
    assert not report["ok"] and (eid, "enabled") in fields(report)
    other = make_edit_id(TL, "V1", 0)                     # a V2 clip switched off
    item(timeline, "video", 2, other).SetClipEnabled(False)
    assert (other, "enabled") in fields(run(layout, timeline, ident))


def test_clip_fps_mismatch_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 1)
    item(timeline, "video", 2, eid).mpi.fps = 29.97       # Resolve read the 30 fps iPhone file as 29.97
    report = run(layout, timeline, ident)
    assert (eid, "clip_fps") in fields(report)


def test_timeline_rate_and_size_checked(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    timeline.SetSetting("timelineFrameRate", "30")
    report = run(layout, timeline, ident)
    assert not report["ok"]
    assert [m["field"] for m in report["timeline_mismatches"]] == ["timelineFrameRate"]


def test_audio_volume_checked(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "A1", 2)                       # the muted clip
    exp = rt.expected_events(layout, volumes={(eid, "A1"): rt.MUTE_DB}, vfr_rates=VFR_RATE)
    report = rt.verify(timeline, exp, identity=ident.get)
    assert (eid, "audio_volume") in {(m["edit_id"], m["field"]) for r in report["events"] for m in r["mismatches"]}
    item(timeline, "audio", 1, eid).props["AudioVolume"] = rt.MUTE_DB
    assert rt.verify(timeline, exp, identity=ident.get)["ok"]


# --- timecode ---------------------------------------------------------------------------------------------------
def test_start_timecode_normalised_and_reported(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    inp, layout, timeline, ident = imported(tmp_path, tc=tc, report_with_tc=True)
    conv = rt.Conventions(source_frames_include_tc=True)
    report = run(layout, timeline, ident, conventions=conv)
    assert report["ok"], fields(report)
    row = next(t for t in report["timecode"] if t["path"].endswith(ASSETS["a"]["name"]))
    assert row["start_tc"] == "02:35:09;29" and row["source"] == "api"
    assert row["offset_frames"] == rt.tc_to_frames("02:35:09;29", Fraction(30000, 1001)) == 279019
    assert row["applied"] is True


def test_unnormalised_timecode_offset_detected(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    inp, layout, timeline, ident = imported(tmp_path, tc=tc, report_with_tc=True)
    report = run(layout, timeline, ident, conventions=rt.Conventions(source_frames_include_tc=False,
                                                                       tc_end_from_offsets=False))
    assert not report["ok"]
    assert (make_edit_id(TL, "V1", 0), "src_in") in fields(report)


def test_timecode_from_ffprobe_when_api_is_silent(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    inp, layout, timeline, ident = imported(tmp_path, tc=tc, report_with_tc=True)
    # the items already carry the TC in their source frames; now the API shows 00:00:00:00 for the clip
    a_item = next(c for c in timeline.project.pool.all_items if c.path.endswith(ASSETS["a"]["name"]))
    a_item.start_tc = None
    probe = {inp.originals[aid("a")]: "02:35:09;29"}.get
    report = run(layout, timeline, ident, conventions=rt.Conventions(source_frames_include_tc=True), tc_probe=probe)
    assert report["ok"], fields(report)
    row = next(t for t in report["timecode"] if t["path"].endswith(ASSETS["a"]["name"]))
    assert row["source"] == "ffprobe" and row["ffprobe_tc"] == "02:35:09;29"


@pytest.mark.parametrize("tc,rate,frames", [("00:00:00:00", Fraction(30), 0), ("00:00:01:00", Fraction(30), 30),
                                            ("01:00:00:00", Fraction(25), 90000),
                                            ("00:01:00;02", Fraction(30000, 1001), 1800),
                                            ("01:00:00;00", Fraction(30000, 1001), 107892),
                                            ("01:00:00:00", Fraction(30000, 1001), 108000)])
def test_tc_to_frames(tc, rate, frames):
    assert rt.tc_to_frames(tc, rate) == frames


def test_report_files(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    report = run(layout, timeline, ident)
    j, m = rt.write_report(report, tmp_path / "out", "pilot")
    assert j.exists() and m.exists()
    assert "PASS" in m.read_text() and str(Path(j).name).endswith(".json")


def test_rounded_frame_read_cannot_hide_the_shown_frame(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 1)                       # 30 fps clip, src_in 60
    it = item(timeline, "video", 2, eid)
    it.src_time = 59.64 / 30                              # Resolve rounds 59.64 -> 60, but frame 59 is on screen
    report = run(layout, timeline, ident)
    assert (eid, "src_in_time") in fields(report)


def test_subframe_record_position_detected(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 1)
    it = item(timeline, "video", 2, eid)
    it.GetStart = lambda sub=False: it.start + (0.4 if sub else 0)
    assert (eid, "subframe_record") in fields(run(layout, timeline, ident))


def test_unreadable_enabled_state_fails(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    eid = make_edit_id(TL, "V1", 0)
    item(timeline, "video", 2, eid).GetClipEnabled = lambda: None
    assert (eid, "enabled") in fields(run(layout, timeline, ident))


def test_dissolves_diffed(tmp_path):
    inp, layout, timeline, ident = imported(tmp_path)
    assert run(layout, timeline, ident, cuts=layout.cuts)["counts"]["transitions_matched"] == len(layout.cuts)
    t = next(i for i in timeline.tracks["video"][0] if i.type == "transition")
    t.end += 2                                            # a longer dissolve than the EDL says
    report = run(layout, timeline, ident, cuts=layout.cuts)
    assert not report["ok"] and report["transition_mismatches"][0]["track"] == "V1"


def test_drop_frame_only_at_ntsc_rates():
    assert rt.tc_to_frames("00:01:00;00", Fraction(25)) == 1500          # ';' at 25 fps: no frames dropped
    assert rt.timecode_rate(31.579) == 32 and rt.timecode_rate(29.97) == Fraction(30000, 1001)


@pytest.mark.parametrize("tc,frames", [("02:35:09;29", 279019), ("10:00:00;00", 1078920),
                                       ("18:30:12;10", 1996372), ("23:59:59;29", 2589407)])
def test_late_drop_frame_timecode_offsets_with_string_fps(tc, frames):
    row = rt.start_timecode({"File Path": "/x.mp4", "FPS": "29.97", "Start TC": tc})
    assert row["offset_frames"] == frames


def test_timecoded_clip_off_timeline_rate_is_not_silently_trusted(tmp_path):
    tc = {aid("b"): "01:00:00:00"}                       # a 30 fps clip with a start timecode
    inp, layout, timeline, ident = imported(tmp_path, tc=tc)
    report = run(layout, timeline, ident)
    assert (make_edit_id(TL, "V1", 1), "src_in_time") in fields(report)


def test_timecoded_clip_at_timeline_rate_counted_unverified(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    inp, layout, timeline, ident = imported(tmp_path, tc=tc)
    report = run(layout, timeline, ident)
    assert report["ok"] and report["counts"]["src_time_unverified"] >= 1
    assert "not cross-checked" in rt.summary_md(report)


# --- full-film findings (M3 rc1) ------------------------------------------------------------------------------------
def _one(src_in, src_out, *, tl=(0, 150), rate=Fraction(30), path="/m/x.mov", tc="00:00:00:00", fps=30.0,
         frames=900, start=None, end=None, left=None, right=None, t=None):
    e = rt.ExpectedEvent(track="V2", edit_id="edit:t:V1:0000", role="fit", path=path, asset_id="sha256:" + "a" * 64,
                         media_kind="original", still=False, tl_in=tl[0], tl_out=tl[1], src_rate=rate,
                         src_in=Fraction(src_in), src_out=Fraction(src_out), edl_src_in=0, edl_src_out=0,
                         scalar=Fraction(1), enabled=True, audio_volume=None)
    ntsc = Fraction(30000, 1001)
    o = {"track": "V2", "kind": "video", "name": "x.mov [edit:t:V1:0000]", "start": tl[0], "end": tl[1],
         "duration": tl[1] - tl[0], "src_start": start if start is not None else math.floor(src_in),
         "src_end": end if end is not None else math.floor(src_out),
         "src_start_time": t if t is not None else float(Fraction(src_in) / Fraction(fps).limit_denominator(1001)),
         "left_offset": left if left is not None else round(Fraction(src_in) / Fraction(fps).limit_denominator(1001) * ntsc),
         "right_offset": right if right is not None else round((frames - Fraction(src_out)) / Fraction(fps).limit_denominator(1001) * ntsc),
         "clip_enabled": True, "track_enabled": True,
         "clip": {"File Path": path, "FPS": fps, "Start TC": tc, "Frames": str(frames)}}
    info = {"start_frame": 0, "timelineFrameRate": 29.97, "timelineDropFrameTimecode": "0",
            "timelineResolutionWidth": "1920", "timelineResolutionHeight": "1080"}
    return rt.diff([e], {"info": info, "events": [o], "transitions": []}, identity=lambda p: "sha256:" + "a" * 64)


import math  # noqa: E402


def test_timecoded_clip_read_from_offsets_not_the_drifting_frame_read():
    ntsc = Fraction(30000, 1001)
    ok = _one(12007, 12200, tl=(0, 193), rate=ntsc, fps=29.97, tc="15:55:49;14", frames=12246, start=12006, end=12200)
    assert ok["ok"], [m for r in ok["events"] for m in r["mismatches"]]
    bad = _one(12007, 12200, tl=(0, 193), rate=ntsc, fps=29.97, tc="15:55:49;14", frames=12246, left=12006)
    assert ("src_in" in {m["field"] for r in bad["events"] for m in r["mismatches"]})


def test_time_read_anomaly_is_reported_not_trusted():
    r = _one(25, Fraction(36031, 200), tl=(0, 155), frames=1705, t=0.4337666666666667)   # IMG_1965 in rc1
    assert r["ok"] and r["counts"]["src_time_anomalies"] == 1
    assert "anomalies" in rt.summary_md(r)


def test_one_frame_time_disagreement_still_fails():
    r = _one(630, Fraction(40509, 50), tl=(0, 180), frames=1802, t=629.6 / 30)       # sub-frame rounding case
    assert not r["ok"]


def test_exact_ntsc_time_does_not_lose_a_frame():
    ntsc = Fraction(30000, 1001)
    r = _one(52, 145, tl=(0, 93), rate=ntsc, fps=29.97, frames=496, t=1.7350666666666668)   # IMG_1757 in rc1
    assert r["ok"], [m for x in r["events"] for m in x["mismatches"]]


def test_tail_overhang_reported_and_bounded():
    r = _one(1984, Fraction(517021, 250), tl=(0, 84), frames=2068, end=2066, right=-2)    # IMG_2018 in rc1
    assert r["ok"] and r["counts"]["tail_overhangs"] == 1 and r["tail_overhangs"][0]["frames_past_end"] == 2
    bad = _one(1984, Fraction(517021, 250), tl=(0, 84), frames=2068, end=2066, right=-3)
    assert not bad["ok"]
