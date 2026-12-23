"""M3 T13: the Resolve adapter (`interchange.resolve`) against a fake Resolve: rc naming and collisions, existing
projects never touched, settings before any import, the import -> validate -> retry loop for pool items, proxies
linked only where they exist, the OTIO -> OTIO(timecode) -> FCPXML -> AppendToTimeline chain decided by the
read-back diff, audio volume/mute applied through the API, PENDING_MANUAL records, dry run, the pilot subset."""
from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest

from tests.unit.test_otio_export import ASSETS, aid, inputs, synthetic
from tests.unit.test_resolve_fake import FakeResolve, Forbidden
from tests.unit.test_resolve_roundtrip import media_spec
from travelstudio.core.models import make_edit_id
from travelstudio.editorial.validation import check_tracks
from travelstudio.interchange import resolve as R
from travelstudio.interchange import roundtrip as rt

TL = "timeline:t12"
PREFIX = "TravelStudio demo-trip"
EXISTING = ["Existing_Project_1", f"{PREFIX} rc1", f"{PREFIX} rc2", "Existing_Project_2"]


def with_vfr_duration(inp):
    """The synthetic VFR Meta clip: 400 frames over 14 s real (its pts), as the catalog records real durations."""
    assets = dict(inp.assets)
    assets[aid("d")] = assets[aid("d")].model_copy(update={"duration": 14.0})
    return inp.replace(assets=assets)


def plan_for(tmp_path, *, proxies=True, **kw):
    inp = with_vfr_duration(inputs(tmp_path / "cat"))
    if not proxies:
        inp = inp.replace(proxies={})
    ident = {p: a for a, p in inp.originals.items()}
    return R.make_plan(inp, tmp_path / "work", name="Through Their Eyes", source="test", identity=ident.get, **kw)


def fake(plan, projects=EXISTING, tc=None, **flags):
    r = FakeResolve(projects, media_spec(plan.inp, tc))
    for k, v in flags.items():
        setattr(r, k, v)
    return r


def go(r, plan, **kw):
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("busy", lambda: None)
    return R.run_import(r, plan, prefix=PREFIX, **kw)


# --- naming -----------------------------------------------------------------------------------------------------
def test_next_rc_name():
    assert R.next_rc_name([], PREFIX) == f"{PREFIX} rc1"
    names = [f"{PREFIX} rc1", f"{PREFIX} rc3", f"{PREFIX} rc2b", "Other rc9", f"{PREFIX} rc10x", f"{PREFIX}rc4"]
    assert R.next_rc_name(names, PREFIX) == f"{PREFIX} rc4"
    assert R.next_rc_name(["a.b rc1"], "a.b") == "a.b rc2"
    assert R.next_rc_name(["axb rc5"], "a.b") == "a.b rc1"            # the prefix is literal, not a regex


def test_new_project_skips_collisions_and_never_touches_existing(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, create_refuse={f"{PREFIX} rc3"})    # e.g. a project another user just made
    before = {n: (p.settings.copy(), len(p.timelines), p.saved) for n, p in r.pm.projects.items()}
    report = go(r, plan)
    assert report["project"]["name"] == f"{PREFIX} rc4"
    assert r.pm.created == [f"{PREFIX} rc4"]
    for n, (settings, ntl, saved) in before.items():
        p = r.pm.projects[n]
        assert (p.settings, len(p.timelines), p.saved) == (settings, ntl, saved), n
    assert r.pm.projects[f"{PREFIX} rc4"].saved >= 1


def test_gives_up_after_bounded_collisions(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, create_refuse={f"{PREFIX} rc{n}" for n in range(3, 40)})
    with pytest.raises(R.ResolveError, match="could not create"):
        go(r, plan)
    assert r.pm.created == []


def test_never_calls_destructive_project_api(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    go(r, plan, all_paths=True)                         # Forbidden would propagate if any were called


def test_refuses_while_a_render_runs(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    with pytest.raises(R.ResolveError, match="render"):
        go(r, plan, busy=lambda: "ffmpeg (pid 123)")
    assert r.pm.created == []


# --- settings ---------------------------------------------------------------------------------------------------
def test_settings_before_any_import(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan)
    p = r.pm.projects[report["project"]["name"]]
    assert p.settings["timelineFrameRate"] == "29.97"
    assert p.settings["timelineResolutionWidth"] == "1920" and p.settings["timelineResolutionHeight"] == "1080"
    assert p.settings["timelineDropFrameTimecode"] == "0"
    assert report["settings"]["verified"] is True
    # the settings were already in place when the first media import happened
    assert p.pool.settings_at_first_import["timelineFrameRate"] == "29.97"
    assert p.pool.settings_at_first_import["timelineResolutionWidth"] == "1920"


def test_settings_that_do_not_stick_fail_closed(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, locked_settings={"timelineFrameRate"})
    with pytest.raises(R.ResolveError, match="timelineFrameRate"):
        go(r, plan)
    p = r.pm.projects[r.pm.created[0]]
    assert p.pool.import_calls == []                    # nothing imported into a wrongly configured project


# --- pool import / validate / retry ---------------------------------------------------------------------------------
def test_pool_items_invalid_after_import_are_revalidated(tmp_path):
    plan = plan_for(tmp_path)
    p0 = plan.inp.originals[aid("a")]
    r = fake(plan, invalid_checks={p0: 4})                # empty properties for the first reads after import
    sleeps = []
    report = go(r, plan, sleep=sleeps.append)
    assert report["pool"]["failed"] == {}
    assert sleeps and len(sleeps) <= R.POOL_ROUNDS
    assert report["ok"]


def test_pool_item_missing_from_import_is_reimported(tmp_path):
    plan = plan_for(tmp_path)
    p0 = plan.inp.originals[aid("b")]
    r = fake(plan, drop_first={p0: 1})
    report = go(r, plan)
    p = r.pm.projects[report["project"]["name"]]
    assert sum(1 for c in p.pool.import_calls if p0 in c) == 2
    assert report["pool"]["failed"] == {} and report["ok"]


def test_pool_retry_is_bounded_and_reported(tmp_path):
    plan = plan_for(tmp_path)
    p0 = plan.inp.originals[aid("f")]
    r = fake(plan)
    r.unsupported.add(p0)
    sleeps = []
    report = go(r, plan, sleep=sleeps.append)
    assert p0 in report["pool"]["failed"]
    assert len(sleeps) <= R.POOL_ROUNDS * 2
    assert report["ok"] is False                        # a clip that never imports can never validate
    assert report["method"] is None
    assert all(a["ok"] is not True for a in report["attempts"])


# --- proxies ----------------------------------------------------------------------------------------------------
def test_proxies_linked_only_where_they_exist(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan)
    linked = report["proxies"]
    videos = {plan.inp.originals[a] for a, x in plan.inp.assets.items() if x.rate is not None}
    assert set(linked) == {plan.inp.originals[a] for a in plan.inp.proxies} <= videos
    assert all(v["status"] == "linked" for v in linked.values())
    photo = plan.inp.originals[aid("f")]
    p = r.pm.projects[report["project"]["name"]]
    assert next(c for c in p.pool.all_items if c.path == photo).proxy is None


def test_proxy_link_failure_is_recorded_not_fatal(tmp_path):
    plan = plan_for(tmp_path)
    bad = plan.inp.proxies[aid("a")]
    r = fake(plan, proxy_fail={bad})
    report = go(r, plan)
    assert report["proxies"][plan.inp.originals[aid("a")]]["status"] == "failed"
    assert report["ok"]


# --- import chain -------------------------------------------------------------------------------------------------
def test_otio_first_then_the_resolve_adapted_otio(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan)
    # the plain OTIO carries the VFR clip on the nominal axis + warp: Resolve plays it in real time -> fails
    assert [a["method"] for a in report["attempts"]] == ["otio", "otio_resolve"]
    assert report["attempts"][0]["ok"] is False
    assert report["ok"] and report["method"] == "otio_resolve"
    path, opts = r.timeline_imports[0]
    assert path.endswith(".otio") and opts["importSourceClips"] is False


def test_falls_back_to_fcpxml(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, fail_import={"otio"})                # both OTIO files (plain + adapted) refused
    report = go(r, plan)
    assert [(a["method"], a["imported"]) for a in report["attempts"]][:3] == [
        ("otio", False), ("otio_resolve", False), ("fcpxml", True)]
    assert report["ok"] and report["method"] in ("fcpxml", "append")


def test_falls_back_to_append(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, fail_import={"otio", "fcpxml"})
    report = go(r, plan)
    assert report["ok"], json.dumps(report["attempts"], indent=1)[:3000]
    assert report["method"] == "append"


def test_absolute_timecode_otio_quirk_uses_tc_adjusted_otio(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    plan = plan_for(tmp_path)
    r = fake(plan, tc=tc, otio_absolute_tc=True)
    report = go(r, plan)
    first = report["attempts"][0]
    assert first["method"] == "otio" and first["imported"] and first["ok"] is False
    assert report["method"] == "otio_resolve" and report["ok"]
    tl_names = [t.name for t in r.pm.projects[report["project"]["name"]].timelines]
    assert any(n.endswith("FAILED") for n in tl_names)             # the failed attempt stays, clearly named
    assert report["timecode"]["media_with_start_tc"] == 1


def test_all_fail_reports_failure_and_never_claims_success(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, fail_import={"otio", "fcpxml", "append"})
    report = go(r, plan)
    assert report["ok"] is False and report["method"] is None
    j = json.loads((plan.work_dir / "resolve_import.json").read_text())
    assert j["ok"] is False
    assert "FAIL" in (plan.work_dir / "resolve_import.md").read_text()


def test_all_paths_mode_tries_every_importer(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan, all_paths=True)
    assert [a["method"] for a in report["attempts"]] == ["otio", "otio_resolve", "fcpxml", "append"]
    assert report["method"] == "otio_resolve"
    assert [a["ok"] for a in report["attempts"]] == [False, True, False, True]   # fcpxml: plain-OTIO twin in the fake


# --- audio --------------------------------------------------------------------------------------------------------
def test_mute_and_gain_applied_through_the_api(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan)
    assert report["ok"]
    tl = r.pm.projects[report["project"]["name"]].current_timeline
    muted = make_edit_id(TL, "A1", 2)
    gained = make_edit_id(TL, "A1", 0)
    vol = {e: i.props["AudioVolume"] for i in tl.tracks["audio"][0] for e in [i.name.split("[")[-1][:-1]]}
    assert vol[muted] == rt.MUTE_DB and vol[gained] == -3.0
    applied = {(a["edit_id"], a["what"]) for a in report["audio"]["applied"]}
    assert (muted, "mute") in applied and (gained, "gain") in applied


def test_pending_manual_lists_speech_dips_and_framing(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan)
    kinds = {p["kind"] for p in report["pending_manual"]}
    assert {"speech_dip", "framing.blurred_fill"} <= kinds
    dip = next(p for p in report["pending_manual"] if p["kind"] == "speech_dip")
    assert dip["edit_id"] == make_edit_id(TL, "A1", 0) and dip["depth_db"] == -60.0
    assert dip["record_tc_in"] and dip["instructions"]
    assert all(p["status"] == "PENDING_MANUAL" for p in report["pending_manual"])


def test_speech_dip_overrides_by_asset_and_real_span(tmp_path):
    plan = plan_for(tmp_path)
    a = aid("a")
    overrides = {"ambience_conflict_list": [{"asset_id": a, "src_real_in": "2", "src_real_out": "4",
                                             "gain_db": -18.0, "fade_ms": 120}],
                 "owner_added": [{"asset_id": a, "src_real_in": "7", "src_real_out": "8", "gain_db": -60.0,
                                  "fade_ms": 120, "owner_added": True}]}
    dips = R.speech_dips(plan.layout, overrides)
    assert [(d["depth_db"], d["origin"]) for d in dips] == [(-18.0, "ambience_conflict"), (-60.0, "owner_added")]


# --- dry run ------------------------------------------------------------------------------------------------------
def test_dry_run_creates_nothing(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    out = R.dry_run(r, plan, prefix=PREFIX)
    assert out["next_project"] == f"{PREFIX} rc3"
    assert out["existing_projects"] == len(EXISTING)
    assert out["import_chain"][0] == "otio"
    assert out["counts"]["V2.clips"] >= 1 and out["media"]["videos"] == 5 and out["media"]["stills"] == 1
    assert r.pm.created == [] and r.timeline_imports == []
    assert all(not p.timelines and not p.pool.import_calls for p in r.pm.projects.values())


def test_dry_run_without_resolve_reports_unreachable(tmp_path):
    plan = plan_for(tmp_path)
    out = R.dry_run(None, plan, prefix=PREFIX)
    assert out["resolve"]["reachable"] is False and out["next_project"] is None


# --- pilot subset ---------------------------------------------------------------------------------------------------
def test_pilot_subset_is_contiguous_and_valid():
    tl, decisions, A = synthetic()
    ptl, pdec = R.pilot_decisions(tl, decisions, [0, 1, 2, 5], timeline_id="timeline:m3_pilot_t")
    v1 = sorted((d for d in pdec if d.track == "V1"), key=lambda d: d.seq)
    assert [d.asset_id for d in v1] == [aid("a"), aid("b"), aid("c"), aid("f")]
    assert v1[0].tl_in == 0 and all(a.tl_out == b.tl_in for a, b in zip(v1, v1[1:]))
    assert v1[1].transition_out == "dissolve:10" and v1[2].transition_in == "dissolve:10"   # the pair survives
    a1 = [d for d in pdec if d.track == "A1"]
    assert [d.link_group for d in a1] == ["link:a0"]          # linked audio comes along, shifted with its V event
    assert a1[0].tl_in == v1[0].tl_in and a1[0].tl_out == v1[0].tl_out
    assert check_tracks(ptl, pdec) == []
    assert all(d.timeline_id == "timeline:m3_pilot_t" for d in pdec)


def test_pilot_drops_a_half_dissolve():
    tl, decisions, A = synthetic()
    ptl, pdec = R.pilot_decisions(tl, decisions, [1, 3], timeline_id="timeline:m3_pilot_t")
    v1 = sorted((d for d in pdec if d.track == "V1"), key=lambda d: d.seq)
    assert v1[0].transition_out == "cut" and v1[1].transition_in == "cut"
    assert check_tracks(ptl, pdec) == []


def test_grid_floor_quirk_uses_the_adapted_otio(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, otio_grid_floor=True)                 # 30 / 25 fps starts floored onto the 29.97 grid
    report = go(r, plan, all_paths=True)
    plain = report["attempts"][0]
    assert plain["method"] == "otio" and plain["ok"] is False
    assert any(m["field"] == "src_in" for m in plain["first_mismatches"])
    adapted = report["attempts"][1]
    assert adapted["adapted_clips"] > 0
    fixed = {make_edit_id(TL, "V1", 1), make_edit_id(TL, "V1", 2)}       # the 30 and 25 fps clips
    assert not [m for m in adapted["first_mismatches"] if m["edit_id"] in fixed]
    # the high-rate clips (VFR 31.58, 120 slo-mo) stay off-grid in any OTIO: the explicit-range append wins
    assert report["method"] == "append" and report["ok"]


def test_adapted_otio_shifts_timecode_and_grids_mismatched_starts(tmp_path):
    import opentimelineio as otio
    plan = plan_for(tmp_path)
    a_path = plan.inp.originals[aid("a")]
    out = tmp_path / "x.resolve.otio"
    assert R.resolve_otio(plan.otio_path, out, {a_path: 279019}, Fraction(30000, 1001)) > 0
    tl = otio.adapters.read_from_file(str(out))
    for clip in tl.find_clips():
        meta = clip.metadata["travelstudio"]
        path = ox_url(clip)
        if meta["source_axis"] in ("still", "render"):
            assert "resolve_adapt" not in meta
            continue
        start = clip.source_range.start_time
        if path == a_path:                                 # 29.97 media with a start TC: shifted by the TC
            assert round(start.value_rescaled_to(30000 / 1001)) == 279019 + meta["src_in"]
        elif Fraction(meta["src_rate"]) != Fraction(30000, 1001) and meta["source_axis"] == "nominal_frame_axis":
            v = start.value                                # on the timeline grid, not before the intended frame
            assert abs(v - round(v)) < 1e-6
            assert start.to_seconds() >= meta["src_in"] / float(Fraction(meta["src_rate"])) - 1e-9


def ox_url(clip):
    from travelstudio.interchange.otio_export import url_to_path
    return url_to_path(clip.media_reference.target_url)


def test_clip_rates_set_to_the_nominal_rate_before_import(tmp_path):
    plan = plan_for(tmp_path)
    spec = media_spec(plan.inp)
    b = plan.inp.originals[aid("b")]
    d = plan.inp.originals[aid("d")]
    spec[b]["resolve_fps"] = 29.97                        # Resolve's own guess for a 30 fps iPhone file
    spec[d]["resolve_fps"] = 26.0                         # ... and for a VFR file (its average)
    r = FakeResolve(EXISTING, spec)
    report = go(r, plan)
    assert report["clip_rates"][b]["status"] == "set" and report["clip_rates"][b]["to"] == "30"
    assert report["clip_rates"][d]["axis"] == "VFR real-time"            # 400 frames / 14 s -> 29
    assert report["vfr_axis"][d]["resolve_rate"] == "29"
    assert report["ok"]


def test_clip_rate_refused_fails_validation(tmp_path):
    plan = plan_for(tmp_path)
    spec = media_spec(plan.inp)
    b = plan.inp.originals[aid("b")]
    spec[b]["resolve_fps"] = 29.97
    r = FakeResolve(EXISTING, spec)
    r.fps_locked = True
    report = go(r, plan)
    assert report["clip_rates"][b]["status"] == "failed"
    assert report["ok"] is False                          # the diff sees the wrong clip fps; never claimed


def test_fps_value():
    assert R.fps_value(Fraction(30000, 1001)) == "29.97" and R.fps_value(Fraction(30)) == "30"
    assert R.fps_value(Fraction(600, 19)) == "31.579"


# --- review follow-ups ------------------------------------------------------------------------------------------
def test_untagged_item_names_still_pair_and_mix(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, untagged=True)                        # Resolve names items after the pool clip
    report = go(r, plan)
    assert report["ok"] and report["method"] == "otio_resolve"
    applied = {(a["edit_id"], a["what"]) for a in report["audio"]["applied"]}
    assert (make_edit_id(TL, "A1", 2), "mute") in applied


def test_relinked_timecode_clip_fails_identity(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    plan = plan_for(tmp_path)
    r = fake(plan, tc=tc, relink_tc=True)
    report = go(r, plan, all_paths=True)
    plain = report["attempts"][0]
    assert plain["ok"] is False and any(m["field"] == "identity" for m in plain["first_mismatches"])


def test_nfd_paths_from_resolve_are_recognised(tmp_path):
    plan = plan_for(tmp_path)                             # the synthetic set has 'meta glasses é.mp4'
    r = fake(plan, nfd_paths=True)
    report = go(r, plan)
    assert report["pool"]["failed"] == {}


def test_failed_save_never_claims_success(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, save_fails=True)
    report = go(r, plan)
    assert report["method"] == "otio_resolve" and report["ok"] is False
    assert report["status"] == "validated but NOT saved"


def test_refuses_while_resolve_renders(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, rendering=True)
    r.pm.current = r.pm.projects[EXISTING[0]]
    with pytest.raises(R.ResolveError, match="rendering"):
        go(r, plan)
    assert r.pm.created == []


def test_refuses_to_close_a_users_open_project(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    user = r.pm.projects["Existing_Project_1"]
    user._new_timeline("edit")
    r.pm.current = user
    with pytest.raises(R.ResolveError, match="would close it"):
        go(r, plan)
    assert r.pm.created == []
    report = go(r, plan, allow_switch=True)               # explicit owner choice
    assert report["project"]["switched_from"]["open_project"] == "Existing_Project_1"


def test_empty_scratch_or_untouched_pilot_may_be_switched_from(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, projects=EXISTING + ["New Project 1"])
    r.pm.current = r.pm.projects["New Project 1"]
    assert go(r, plan)["ok"]
    pilot = f"{R.PILOT_PREFIX} rc1"
    r2 = fake(plan, projects=EXISTING + [pilot])
    r2.pm.current = r2.pm.projects[pilot]
    r2.pm.current._new_timeline("Through Their Eyes [otio] FAILED")
    r2.pm.current._new_timeline("Through Their Eyes [append]")
    assert go(r2, plan)["ok"]


def test_full_rc_or_edited_pilot_needs_switch_ok(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    r.pm.current = r.pm.projects[f"{PREFIX} rc2"]          # the owner's manual-work project
    with pytest.raises(R.ResolveError, match="would close it"):
        go(r, plan)
    pilot = f"{R.PILOT_PREFIX} rc1"
    r2 = fake(plan, projects=EXISTING + [pilot])
    r2.pm.current = r2.pm.projects[pilot]
    r2.pm.current._new_timeline("my edit")
    with pytest.raises(R.ResolveError, match="would close it"):
        go(r2, plan)


def test_render_busy_fails_closed(monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise OSError("no pgrep")
    monkeypatch.setattr(subprocess, "run", boom)
    assert "assuming busy" in R.render_busy()

    class P:
        returncode, stdout, stderr = 3, "", "bad"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: P())
    assert "assuming busy" in R.render_busy()


def test_render_started_mid_run_stops_attempts(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, fail_import={"otio"})
    calls = iter([None, None, "ffmpeg (pid 9)"] + ["ffmpeg (pid 9)"] * 5)
    report = go(r, plan, busy=lambda: next(calls))
    assert report["attempts"][-1]["skipped"].startswith("a render started")
    assert report["ok"] is False


def test_missing_video_dissolve_fails_audio_crossfade_pending(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, drop_transitions=True)
    report = go(r, plan, all_paths=True)
    plain = report["attempts"][0]
    assert plain["ok"] is False and plain["transition_mismatches"]
    # append adds video dissolves through the API and leaves audio crossfades to the editor
    assert report["method"] == "append" and report["ok"]


@pytest.mark.parametrize("rate", [Fraction(25), Fraction(24), Fraction(30), Fraction(30000, 1001)])
def test_append_end_gives_exact_record_length(rate):
    tl = Fraction(30000, 1001)
    for s in (0, 7, 101, 630):
        for n in range(1, 400):
            E = R.append_end(Fraction(s), n, rate, tl)
            if E is None:
                assert all(math.floor((e - s) * tl / rate) != n for e in range(s, s + 2 * n + 5))
                continue
            assert math.floor((E - s) * tl / rate) == n
            assert E == s or math.floor((E - 1 - s) * tl / rate) < n        # the smallest such end


# --- rc2 pilot findings -------------------------------------------------------------------------------------------
def test_vfr_keeps_resolves_rate_so_it_is_not_relinked(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan, relink_short=True)                     # a clip too short in Resolve gets relinked (rc2)
    report = go(r, plan)
    assert report["ok"] and report["method"] == "otio_resolve"


def test_vfr_rate_is_set_not_inherited(tmp_path):
    plan = plan_for(tmp_path)
    spec = media_spec(plan.inp)
    d = plan.inp.originals[aid("d")]
    spec[d]["resolve_fps"] = float(Fraction(600, 19))      # a previous run forced the nominal rate (rc2)
    r = FakeResolve(EXISTING, spec)
    report = go(r, plan)
    assert report["clip_rates"][d]["status"] == "set" and report["clip_rates"][d]["to"] == "29"
    assert report["ok"]
    assert R.vfr_rate(361, 13.868333) == 26


def test_dji_end_frame_read_from_offsets(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    plan = plan_for(tmp_path)
    r = fake(plan, tc=tc, tc_end_short=2)                 # GetSourceEndFrame 2 short on DF-TC media (rc2)
    report = go(r, plan)
    assert report["ok"] and report["method"] == "otio_resolve"


def test_dji_end_frame_quirk_fails_without_the_offset_rule(tmp_path):
    tc = {aid("a"): "02:35:09;29"}
    plan = plan_for(tmp_path)
    plan.conventions = rt.Conventions(tc_end_from_offsets=False)
    r = fake(plan, tc=tc, tc_end_short=2)
    report = go(r, plan, all_paths=True)
    adapted = next(a for a in report["attempts"] if a["method"] == "otio_resolve")
    assert adapted["ok"] is False
    assert any(m["field"] == "src_out" for m in adapted["first_mismatches"])


def test_reuse_open_pilot_project(tmp_path):
    plan = plan_for(tmp_path)
    pilot = f"{R.PILOT_PREFIX} rc2"
    r = fake(plan, projects=EXISTING + [pilot])
    r.pm.current = r.pm.projects[pilot]
    first = go(r, plan, reuse_pilot=pilot)
    second = go(r, plan, reuse_pilot=pilot)
    assert r.pm.created == []                             # no project created
    assert first["ok"] and second["ok"] and second["run_tag"] == " #2"
    names = [t.name for t in r.pm.projects[pilot].timelines]
    assert len(names) == len(set(names))
    assert len(r.pm.projects[pilot].pool.all_items) == len(plan.media)   # pool clips reused, not re-imported


def test_reuse_refuses_a_project_that_is_not_the_open_pilot(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    r.pm.current = r.pm.projects["Existing_Project_1"]
    with pytest.raises(R.ResolveError, match="reuse"):
        go(r, plan, reuse_pilot="Existing_Project_1")
    with pytest.raises(R.ResolveError, match="reuse"):
        go(r, plan, reuse_pilot=f"{R.PILOT_PREFIX} rc2")   # not open


def test_render_busy_sees_the_film_render(monkeypatch):
    import subprocess

    class P:
        def __init__(self, out):
            self.returncode, self.stdout, self.stderr = (0 if out else 1), out, ""
    calls = []

    def fake_run(cmd, **k):
        calls.append(cmd)
        return P("4242 python -m travelstudio.render.roughcut --project x" if "-lf" in cmd else "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert "roughcut" in R.render_busy()
    assert ["pgrep", "-lf", "travelstudio.render.roughcut"] in calls


def test_snapped_vfr_rate_fails_instead_of_redefining_the_axis(tmp_path):
    plan = plan_for(tmp_path)
    spec = media_spec(plan.inp)
    d = plan.inp.originals[aid("d")]
    spec[d]["resolve_fps"] = float(Fraction(600, 19))      # polluted by an earlier forced nominal rate
    r = FakeResolve(EXISTING, spec)
    r.snap_fps = True                                     # Resolve snaps "29" to 25 (not an allowed rate)
    report = go(r, plan, all_paths=True)
    assert report["clip_rates"][d]["status"] == "failed"
    assert report["ok"] is False                          # never a self-consistent pass on the wrong axis
    assert all(a["ok"] is not True for a in report["attempts"])


def test_fresh_bin_reimports_into_a_new_bin(tmp_path):
    plan = plan_for(tmp_path)
    pilot = f"{R.PILOT_PREFIX} rc2"
    r = fake(plan, projects=EXISTING + [pilot])
    r.pm.current = r.pm.projects[pilot]
    go(r, plan, reuse_pilot=pilot)
    report = go(r, plan, reuse_pilot=pilot, fresh_bin=True)
    assert report["pool_bin"] == f"{R.POOL_FOLDER} #2" and report["ok"]
    assert len(r.pm.projects[pilot].pool.all_items) == 2 * len(plan.media)
    assert r.pm.created == []


# --- full-film findings (M3 rc1) ------------------------------------------------------------------------------------
def test_stills_imported_one_call_each(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    report = go(r, plan)
    calls = r.pm.projects[report["project"]["name"]].pool.import_calls
    still = plan.inp.originals[aid("f")]
    assert [still] in calls                               # never batched with other stills
    assert all(len(c) == 1 for c in calls if any(plan.media.get(p) == "still" for p in c))


def test_grouped_image_sequence_is_rejected_then_falls_back_to_the_preview(tmp_path):
    plan = plan_for(tmp_path)
    still = plan.inp.originals[aid("f")]
    preview = str(tmp_path / "previews" / "ffff.jpg")
    plan.still_fallbacks = {still: preview}
    spec = media_spec(plan.inp)
    spec[preview] = {"fps": None, "frames": 1}
    r = FakeResolve(EXISTING, spec)
    r.sequence_paths = {still}                            # Resolve hands back 'name[a-b].ext' for this still
    report = go(r, plan)
    assert any("image-sequence" in line for line in report["pool"]["log"])
    fb = report["fallbacks"]
    assert fb and fb[0]["construct"] == "media.still_substitute" and fb[0]["original"] == still
    assert report["ok"]                                   # validated against the stand-in, never silently
    assert any(p["kind"] == "media.still_substitute" for p in report["pending_manual"])
    assert report["pool"]["failed"] == {}


def test_missing_still_without_a_preview_fails(tmp_path):
    plan = plan_for(tmp_path)
    still = plan.inp.originals[aid("f")]
    r = fake(plan)
    r.sequence_paths = {still}
    report = go(r, plan)
    assert report["ok"] is False and still in report["pool"]["failed"]


def test_reuse_accepts_the_open_m3_project_the_adapter_made(tmp_path):
    plan = plan_for(tmp_path)
    r = fake(plan)
    r.pm.current = r.pm.projects[f"{PREFIX} rc2"]
    report = go(r, plan, reuse_pilot=f"{PREFIX} rc2", fresh_bin=True)
    assert report["ok"] and r.pm.created == [] and report["project"]["created"] is False


def test_anomalies_and_tails_become_pending_manual(tmp_path, monkeypatch):
    plan = plan_for(tmp_path)
    r = fake(plan)
    real = rt.diff

    def with_findings(*a, **k):
        res = real(*a, **k)
        res["src_time_anomalies"] = [{"edit_id": "e", "track": "V1", "path": "/x", "frame_read": 25,
                                      "time_shown_frame": 13, "left_offset_frames": "25"}]
        res["tail_overhangs"] = [{"edit_id": "e", "track": "V1", "path": "/x.mov", "frames_past_end": 2,
                                  "exact_src_out": "1", "media_frames": 1}]
        return res
    monkeypatch.setattr(rt, "diff", with_findings)
    report = go(r, plan)
    kinds = {p["kind"] for p in report["pending_manual"]}
    assert {"check.source_time", "check.tail_overhang"} <= kinds
