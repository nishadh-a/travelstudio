"""Resolve adapter (E1 T11) against the fake object model (never drives Resolve).

Lessons encoded: AppendToTimeline endFrame is EXCLUSIVE and contiguity is asserted on the read-back; re-import
(Resolve serves a cached clip for a file replaced at the same path) only in a project with no other timeline;
GetClipList includes Timeline items, which are excluded from link checks; protected projects are never loaded,
saved or deleted, and only adapter-created `_verify_` projects are deleted."""
from pathlib import Path

import numpy as np
import pytest

from tests.unit.vfx.resolve_fakes import FakeTimelineClip, Forbidden, VfxResolve
from travelstudio.vfx import resolve_vfx as RV
from travelstudio.vfx import workspace as W


@pytest.fixture
def media(tmp_path):
    a, b, w = tmp_path / "a.mov", tmp_path / "b.mov", tmp_path / "mix.wav"
    for p in (a, b, w):
        p.write_bytes(b"x")
    return {"a": a, "b": b, "wav": w,
            "spec": {str(a): {"fps": 29.97, "frames": 30}, str(b): {"fps": 29.97, "frames": 30},
                     str(w): {"fps": None, "frames": 60}}}


def _segments(media):
    return [RV.Segment(media["a"], 0, 30, 0), RV.Segment(media["b"], 5, 35, 30)]


def _resolve(media, projects=()):
    return VfxResolve(projects, media["spec"])


NOT_BUSY = lambda: None                                   # noqa: E731


# --- open_isolated ---------------------------------------------------------------------------------------------
def test_open_isolated_refuses_protected():
    r = VfxResolve(["Final_B"])
    with pytest.raises(PermissionError):
        RV.open_isolated(r.GetProjectManager(), "Final_B")
    assert r.pm.loaded == [] and r.pm.created == []


def test_open_isolated_requires_vfx_prefix():
    r = VfxResolve(["Owner Work"])
    with pytest.raises(PermissionError):
        RV.open_isolated(r.GetProjectManager(), "Owner Work")


def test_open_isolated_creates_then_loads():
    r = VfxResolve(["Other"])
    pm = r.GetProjectManager()
    p = RV.open_isolated(pm, "VFX_e1_selftest")
    assert p.GetName() == "VFX_e1_selftest" and pm.created == ["VFX_e1_selftest"]
    pm.current = pm.projects["Other"]
    p2 = RV.open_isolated(pm, "VFX_e1_selftest")
    assert p2 is p and pm.loaded == ["VFX_e1_selftest"] and pm.saved_names == []     # never saves another project


# --- build_timeline --------------------------------------------------------------------------------------------
def test_build_timeline_contiguous_exclusive_end(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    log = RV.build_timeline(proj, "tl", _segments(media), [media["wav"]])
    assert log["total"] == 60
    assert [(p["rec"], p["dur"]) for p in log["placed"]] == [(0, 30), (30, 30)]
    tl = proj.GetCurrentTimeline()
    items = tl.GetItemListInTrack("video", 1)
    assert [i.GetSourceStartFrame() for i in items] == [0, 5]
    assert len(tl.GetItemListInTrack("audio", 1)) == 1


def test_build_timeline_gap_in_placement_raises(media):
    r = _resolve(media)
    r.short_by = 1                                         # the old `b-1` (inclusive end) bug: each item one short
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    with pytest.raises(RV.ResolveError, match="gap|overlap|contig"):
        RV.build_timeline(proj, "tl", _segments(media), [])


def test_build_timeline_plan_gap_raises_before_touching_resolve(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    segs = [RV.Segment(media["a"], 0, 30, 0), RV.Segment(media["b"], 0, 30, 31)]
    with pytest.raises(ValueError, match="gap|overlap"):
        RV.build_timeline(proj, "tl", segs, [])
    assert proj.GetTimelineCount() == 0 and proj.pool.import_calls == []


def test_reimport_with_another_timeline_raises(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    proj.pool.CreateEmptyTimeline("other")
    with pytest.raises(RV.ResolveError, match="other timeline"):
        RV.build_timeline(proj, "tl", _segments(media), [], reimport=True)
    assert proj.pool.deleted == []


def test_reimport_alone_deletes_and_reimports_matching_items(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    old = proj.pool.ImportMedia([str(media["a"])])[0]
    log = RV.build_timeline(proj, "tl", _segments(media), [], reimport=True)
    assert proj.pool.deleted == [old] and log["reimported"] == [str(media["a"])]
    assert proj.GetCurrentTimeline().GetItemListInTrack("video", 1)[0].GetMediaPoolItem() is not old


def test_rebuild_renames_old_timeline_never_deletes(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    RV.build_timeline(proj, "tl", _segments(media), [])
    RV.build_timeline(proj, "tl", _segments(media), [])           # DeleteTimelines would raise Forbidden
    names = [proj.GetTimelineByIndex(i).GetName() for i in range(1, proj.GetTimelineCount() + 1)]
    assert names[-1] == "tl" and names[0].startswith("tl superseded ")


def test_build_timeline_pool_lookup_ignores_timeline_items(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    proj.pool.CreateEmptyTimeline("x")
    assert any(isinstance(c, FakeTimelineClip) for c in proj.pool.GetRootFolder().GetClipList())
    RV.build_timeline(proj, "tl", _segments(media), [])            # a Timeline item has no File Path: no crash


def test_build_timeline_refuses_non_isolated_project(media):
    r = _resolve(media, ["Owner Work"])
    pm = r.GetProjectManager()
    with pytest.raises(PermissionError):
        RV.build_timeline(pm.projects["Owner Work"], "tl", _segments(media), [])


# --- render_range / export -------------------------------------------------------------------------------------
@pytest.fixture
def version_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "root"))
    return W.new_version(W.new_experiment("r", "e"))


def test_render_range_settings_and_verification(media, version_dir):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    RV.build_timeline(proj, "tl", _segments(media), [])
    tl = proj.GetCurrentTimeline()
    out = RV.render_range(proj, tl, version_dir / "renders", "sec", 10, 39, busy=NOT_BUSY,
                          probe=lambda p: {"frames": 30})
    assert out == version_dir / "renders" / "sec.mov" and out.is_file()
    s = proj.rendered[0][1]
    assert proj.format == ("mov", "ProRes422HQ") and s["SelectAllFrames"] is False
    assert s["MarkIn"] == tl.GetStartFrame() + 10 and s["MarkOut"] == tl.GetStartFrame() + 39
    assert s["AudioCodec"] == "lpcm" and s["AudioBitDepth"] == 24 and s["AudioSampleRate"] == 48000


def test_render_range_frame_mismatch_raises(media, version_dir):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    RV.build_timeline(proj, "tl", _segments(media), [])
    with pytest.raises(RV.ResolveError, match="frames"):
        RV.render_range(proj, proj.GetCurrentTimeline(), version_dir / "renders", "all", busy=NOT_BUSY,
                        probe=lambda p: {"frames": 59})


def test_render_range_waits_then_gives_up_when_busy(media, version_dir):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    RV.build_timeline(proj, "tl", _segments(media), [])
    with pytest.raises(RV.ResolveError, match="busy"):
        RV.render_range(proj, proj.GetCurrentTimeline(), version_dir / "renders", "all",
                        busy=lambda: "ffmpeg 123", wait_s=0, sleep=lambda s: None)
    assert proj.rendered == []


def test_render_range_moves_existing_output_aside(media, version_dir):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    RV.build_timeline(proj, "tl", _segments(media), [])
    (version_dir / "renders" / "all.mov").write_bytes(b"OLD")
    seen = []
    r.render_hook = lambda p, s, path: (seen.append(path.exists()), path.write_bytes(b"NEW"))
    RV.render_range(proj, proj.GetCurrentTimeline(), version_dir / "renders", "all", busy=NOT_BUSY,
                    probe=lambda p: {"frames": 60})
    assert seen == [False] and len(list((version_dir.parent / "superseded").iterdir())) == 1


def test_export_drp_moves_existing_aside_and_saves_only_isolated(media, version_dir):
    r = _resolve(media)
    pm = r.GetProjectManager()
    RV.open_isolated(pm, "VFX_t")
    out = version_dir / "projects" / "t.drp"
    out.write_bytes(b"OLD")
    assert RV.export_drp(pm, "VFX_t", out) == out and out.read_bytes() == b"DRP:VFX_t"
    assert pm.saved_names == ["VFX_t"]


# --- verify_drp ------------------------------------------------------------------------------------------------
def _drp_builder(media, offline=False):
    def build(project):
        pool = project.GetMediaPool()
        paths = [str(media["a"]), str(media["b"])]
        items = pool.ImportMedia(paths)
        tl = pool.CreateEmptyTimeline("tl")                         # also adds a Timeline-type pool item
        project.SetCurrentTimeline(tl)
        pool.AppendToTimeline([{"mediaPoolItem": items[0], "startFrame": 0, "endFrame": 30, "trackIndex": 1,
                                "recordFrame": tl.GetStartFrame(), "mediaType": 1},
                               {"mediaPoolItem": items[1], "startFrame": 0, "endFrame": 30, "trackIndex": 1,
                                "recordFrame": tl.GetStartFrame() + 30, "mediaType": 1}])
        if offline:
            items[1].path = str(Path(media["b"]).with_name("gone.mov"))
    return build


def _verify(r, drp, out_dir, **kw):
    vid = kw.pop("vid", lambda p, first=None, count=None: np.full((count or 60, 4, 4, 3), 0.5))
    aud = kw.pop("aud", lambda p, ss=None, t=None: np.zeros(1000, np.float32))
    return RV.verify_drp(r.GetProjectManager(), drp, "tl", out_dir / "ref.mov", (0, 59), out_dir=out_dir,
                         busy=NOT_BUSY, probe=lambda p: {"frames": 60, "fps": "30000/1001"},
                         read_video=vid, read_audio=aud, stamp="20250324T000000", **kw)


@pytest.fixture
def drp_setup(media, version_dir):
    r = _resolve(media, ["VFX_t"])
    r.pm.current = r.pm.projects["VFX_t"]
    drp = version_dir / "projects" / "edit.drp"
    drp.write_bytes(b"DRP")
    r.drps[str(drp)] = _drp_builder(media)
    return r, drp, version_dir / "review"


def test_verify_drp_ok_ignores_timeline_items_and_deletes_only_temp(drp_setup):
    r, drp, out_dir = drp_setup
    res = _verify(r, drp, out_dir)
    assert res["ok"], res
    assert res["clips"] == 2 and res["offline"] == []               # the Timeline-type item is not "offline"
    assert res["project"] == "edit_verify_20250324T000000" and "_verify_" in res["project"]
    assert r.pm.deleted == [res["project"]] and res["deleted"] is True
    assert r.pm.current.name == "VFX_t" and res["restored"] == "VFX_t"
    assert res["min_psnr"] == 99.0 and res["max_abs_diff"] == 0.0


def test_verify_drp_reports_offline_media(drp_setup, media):
    r, drp, out_dir = drp_setup
    r.drps[str(drp)] = _drp_builder(media, offline=True)
    res = _verify(r, drp, out_dir)
    assert res["ok"] is False and res["offline"] == ["gone.mov"]
    assert r.pm.deleted == [res["project"]]                         # cleaned up anyway


def test_verify_drp_picture_difference_fails(drp_setup):
    r, drp, out_dir = drp_setup
    calls = []

    def vid(p, first=None, count=None):
        calls.append(Path(p).name)
        return np.full((60, 4, 4, 3), 0.5 if Path(p).name == "ref.mov" else 0.6)
    res = _verify(r, drp, out_dir, vid=vid)
    assert res["ok"] is False and res["min_psnr"] < 60


def test_verify_drp_never_deletes_a_preexisting_project(drp_setup):
    r, drp, out_dir = drp_setup
    r.pm.CreateProject("edit_verify_20250324T000000")
    r.pm.current = r.pm.projects["VFX_t"]
    with pytest.raises(RV.ResolveError, match="exists"):
        _verify(r, drp, out_dir)
    assert r.pm.deleted == []


def test_verify_drp_with_protected_current_project_does_not_load_it_back(drp_setup):
    r, drp, out_dir = drp_setup
    r.pm.projects["Final_B"] = type(r.pm.projects["VFX_t"])(r, "Final_B")
    r.pm.current = r.pm.projects["Final_B"]
    res = _verify(r, drp, out_dir)                                  # LoadProject("Final_B") would be Forbidden
    assert res["restored"] == RV.FALLBACK_PROJECT and r.pm.deleted == [res["project"]]
    assert "Final_B" not in r.pm.loaded and "Final_B" not in r.pm.saved_names


def test_verify_drp_cleans_up_when_timeline_missing(drp_setup):
    r, drp, out_dir = drp_setup
    with pytest.raises(RV.ResolveError, match="timeline"):
        RV.verify_drp(r.GetProjectManager(), drp, "nope", out_dir / "ref.mov", None, out_dir=out_dir,
                      busy=NOT_BUSY, probe=lambda p: {"frames": 60, "fps": "30000/1001"},
                      read_video=lambda *a, **k: None, read_audio=lambda *a, **k: None, stamp="20250324T000001")
    assert r.pm.deleted == ["edit_verify_20250324T000001"]


def test_fake_forbids_deleting_non_verify_projects():
    # VFX_* may be deleted only through delete_isolated (the adapter guard is tested below); anything else never
    r = VfxResolve(["Owner Work"])
    with pytest.raises(Forbidden):
        r.GetProjectManager().DeleteProject("Owner Work")


def test_delete_guard_in_adapter():
    with pytest.raises(PermissionError):
        RV._delete_verify_project(VfxResolve(["VFX_t"]).GetProjectManager(), "VFX_t", created={"VFX_t"})
    with pytest.raises(PermissionError):
        RV._delete_verify_project(VfxResolve(["a_verify_1"]).GetProjectManager(), "a_verify_1", created=set())


# --- review findings 5 and 9 ------------------------------------------------------------------------------------
USER_VERIFY = "client_verify_20250101T120000"                      # a USER project that merely looks like ours


def test_render_range_requires_an_isolated_project(media, version_dir):
    r = _resolve(media, ["Owner Work", USER_VERIFY])
    pm = r.GetProjectManager()
    for name in ("Owner Work", USER_VERIFY):
        proj = pm.projects[name]
        with pytest.raises(PermissionError):
            RV.render_range(proj, None, version_dir / "renders", "x", busy=NOT_BUSY, probe=lambda p: {"frames": 1})
        assert proj.rendered == [] and proj.jobs == {}


def test_configure_and_build_refuse_user_verify_lookalikes(media):
    r = _resolve(media, [USER_VERIFY])
    proj = r.GetProjectManager().projects[USER_VERIFY]
    with pytest.raises(PermissionError):
        RV.configure_isolated(proj, 64, 64)
    with pytest.raises(PermissionError):
        RV.build_timeline(proj, "tl", _segments(media), [])


def test_export_drp_never_saves_a_user_verify_lookalike(media, version_dir):
    r = _resolve(media, [USER_VERIFY])
    pm = r.GetProjectManager()
    pm.current = pm.projects[USER_VERIFY]
    RV.export_drp(pm, USER_VERIFY, version_dir / "projects" / "u.drp")
    assert pm.saved_names == []


def test_verify_tag_is_exact():
    assert RV.VERIFY_RE.fullmatch("edit_verify_20250324T000000")
    for bad in ("edit_verify_X1", "edit_verify_20250324T000000_copy", "_verify_20250324T000000", "edit_verify_"):
        assert not RV.VERIFY_RE.fullmatch(bad)
    with pytest.raises(PermissionError):
        RV._delete_verify_project(VfxResolve(["edit_verify_X1"]).GetProjectManager(), "edit_verify_X1",
                                  created={"edit_verify_X1"})


def test_verify_drp_refuses_a_malformed_stamp_before_importing(drp_setup):
    r, drp, out_dir = drp_setup
    with pytest.raises(ValueError):
        RV.verify_drp(
            r.GetProjectManager(), drp, "tl", out_dir / "ref.mov", None, out_dir=out_dir, busy=NOT_BUSY,
            probe=lambda p: {"frames": 60}, read_video=lambda *a, **k: None, read_audio=lambda *a, **k: None,
            stamp="X1")
    assert r.pm.deleted == [] and "edit_verify_X1" not in r.pm.projects


def test_build_timeline_raises_when_addtrack_fails(media):
    r = _resolve(media)
    proj = RV.open_isolated(r.GetProjectManager(), "VFX_t")
    make = proj.pool.CreateEmptyTimeline

    def broken(name):
        tl = make(name)
        tl.AddTrack = lambda kind, sub=None: False                 # Resolve refused: the count never grows
        return tl
    proj.pool.CreateEmptyTimeline = broken
    with pytest.raises(RV.ResolveError, match="AddTrack"):
        RV.build_timeline(proj, "tl", _segments(media), [media["wav"], media["wav"]])


# --- delete_isolated: a self-test / experiment cleans up its own VFX_* project ----------------------------------
def test_delete_isolated_switches_away_then_deletes():
    r = VfxResolve(["Other"])
    pm = r.GetProjectManager()
    RV.open_isolated(pm, "VFX_e1_selftest_x")
    assert RV.delete_isolated(pm, "VFX_e1_selftest_x", switch_to="Other") is True
    assert pm.deleted == ["VFX_e1_selftest_x"] and pm.current.name == "Other" and pm.saved_names == []


def test_delete_isolated_refuses_non_vfx_and_protected():
    r = VfxResolve(["Owner Work", "Final_B"])
    pm = r.GetProjectManager()
    for name in ("Owner Work", "Final_B", "VFX"):
        with pytest.raises(PermissionError):
            RV.delete_isolated(pm, name)
    assert pm.deleted == []


def test_delete_isolated_never_loads_a_protected_project_to_switch_away():
    r = VfxResolve(["Final_B"])
    pm = r.GetProjectManager()
    RV.open_isolated(pm, "VFX_e1_selftest_y")
    assert RV.delete_isolated(pm, "VFX_e1_selftest_y", switch_to="Final_B") is True
    assert "Final_B" not in pm.loaded and pm.current.name == RV.FALLBACK_PROJECT


# --- 2025-03-24 reel 2: rejected-version clips left in the pool, and a master post-processed outside Resolve -----
def test_verify_drp_allowed_offline_names_only(media, version_dir):
    r = _resolve(media, ["VFX_t"]); r.pm.current = r.pm.projects["VFX_t"]
    drp = version_dir / "projects" / "edit.drp"; drp.write_bytes(b"DRP")
    r.drps[str(drp)] = _drp_builder(media, offline=True)
    out_dir = version_dir / "review"
    off = _verify(r, drp, out_dir)["offline"]
    assert off
    res = RV.verify_drp(r.GetProjectManager(), drp, "tl", out_dir / "ref.mov", (0, 59), out_dir=out_dir,
                        busy=NOT_BUSY, probe=lambda p: {"frames": 60, "fps": "30000/1001"},
                        read_video=lambda p, first=None, count=None: np.full((count or 60, 4, 4, 3), 0.5),
                        read_audio=lambda p, ss=None, t=None: np.zeros(1000, np.float32),
                        stamp="20250324T000009", allowed_offline=off)
    assert res["ok"] and res["offline"] == off and res["offline_allowed"] == off
    res2 = RV.verify_drp(r.GetProjectManager(), drp, "tl", out_dir / "ref.mov", (0, 59), out_dir=out_dir,
                         busy=NOT_BUSY, probe=lambda p: {"frames": 60, "fps": "30000/1001"},
                         read_video=lambda p, first=None, count=None: np.full((count or 60, 4, 4, 3), 0.5),
                         read_audio=lambda p, ss=None, t=None: np.zeros(1000, np.float32),
                         stamp="20250324T000010", allowed_offline=["something_else.mov"])
    assert res2["ok"] is False


def test_verify_drp_audio_unchecked_is_recorded_not_silent(drp_setup):
    r, drp, out_dir = drp_setup
    loud = lambda p, ss=None, t=None: np.full(1000, 0.9 if ss is not None else 0.5, np.float32)   # master gain differs
    assert _verify(r, drp, out_dir, aud=loud)["ok"] is False
    res = RV.verify_drp(r.GetProjectManager(), drp, "tl", out_dir / "ref.mov", (0, 59), out_dir=out_dir,
                        busy=NOT_BUSY, probe=lambda p: {"frames": 60, "fps": "30000/1001"},
                        read_video=lambda p, first=None, count=None: np.full((count or 60, 4, 4, 3), 0.5),
                        read_audio=loud, stamp="20250324T000011",
                        audio_unchecked="master loudness-processed outside Resolve (master.py)")
    assert res["ok"] and res["max_abs_diff"] is None
    assert res["audio_unchecked"] == "master loudness-processed outside Resolve (master.py)"
