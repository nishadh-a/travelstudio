"""Preflight (E1 T14): catalog shortlist + measured facts + risk checklist; never renders, never calls the cloud."""
import hashlib
import json
from datetime import datetime, timezone

import pytest

from travelstudio.catalog import db
from travelstudio.core.models import (Analysis, AssetKind, AssetStatus, MediaAsset, ModelRun, SemanticPayload, Shot,
                                      TechnicalPayload, make_shot_id)
from travelstudio.vfx import preflight as PF

RUN = ModelRun(provider="local", model="t", created_at=datetime(2025, 3, 15, tzinfo=timezone.utc))


def _asset(conn, n, name, frames=300, w=1080, h=1920, rate="30", status=AssetStatus.OK):
    aid = "sha256:" + f"{n:016x}" + "0" * 48
    db.upsert_asset(conn, MediaAsset(asset_id=aid, paths=[f"/raw/{name}"], size=1, kind=AssetKind.VIDEO, format="mp4",
                                     rate=rate, frame_count=frames, duration=frames / 30, width=w, height=h,
                                     status=status))
    return aid


def _shot(conn, aid, a, b, desc, subjects, motion=None, semantic=True, rate="30"):
    s = Shot(shot_id=make_shot_id(aid, a), asset_id=aid, index=0, src_in=a, src_out=b, rate=rate,
             boundary_method="scdet", recipe_version="shots@1")
    db.replace_shots(conn, aid, db.shots_for(conn, aid) + [s])
    tech = TechnicalPayload(sample_frames=[a], has_audio=True, motion_mean=motion, sharpness=12.5, exposure_mean=110.0)
    rows = [("technical", "L0", tech)]
    if semantic:
        rows.append(("semantic", "L2", SemanticPayload(description=desc, subjects=subjects, narrative_relevance=0.5)))
    for kind, level, p in rows:
        db.put_analysis(conn, Analysis(analysis_id=f"{s.shot_id}|{kind}", shot_id=s.shot_id, asset_id=aid, level=level,
                                       kind=kind, payload=p, confidence=1.0, provenance=RUN, recipe_version="t@1"))
    return s.shot_id


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "catalog").mkdir(parents=True)
    conn = db.connect(root / "catalog" / "catalog.db")
    a1 = _asset(conn, 1, "IMG_0001.MOV")
    a2 = _asset(conn, 2, "DJI_0002.MP4", frames=900, w=3840, h=2160, rate="30000/1001")
    a3 = _asset(conn, 3, "IMG_0003.MOV")
    a4 = _asset(conn, 4, "IMG_0004.MOV", status=AssetStatus.EXCLUDED)
    ids = {
        "falls": _shot(conn, a1, 30, 120, "A tall waterfall pours into a green gorge", ["waterfall", "gorge"], 0.4),
        "ferry": _shot(conn, a2, 0, 600, "The ferry crossing the harbour at dusk", ["ferry", "harbour"], 3.2,
                       rate="30000/1001"),
        "market": _shot(conn, a3, 0, 300, "Night market food stall", ["food"], 1.0),
        "excl": _shot(conn, a4, 0, 300, "Another waterfall", ["waterfall"], 0.5),
    }
    conn.close()
    return root, ids


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_ranks_matching_shots(project, tmp_path):
    root, ids = project
    rep = PF.preflight("waterfall harbour ferry", root, out_dir=tmp_path / "pf")
    order = [c["shot_id"] for c in rep["shortlist"]]
    assert order[0] == ids["ferry"]                              # 2 terms
    assert ids["falls"] in order and ids["market"] not in order
    falls = next(c for c in rep["shortlist"] if c["shot_id"] == ids["falls"])
    assert falls["file"] == "IMG_0001.MOV" and falls["matched"] == ["waterfall"]
    assert falls["facts"]["motion_mean"] == 0.4 and falls["facts"]["resolution"] == [1080, 1920]


def test_handles_from_asset_duration(project, tmp_path):
    root, ids = project
    rep = PF.preflight("waterfall", root, out_dir=tmp_path / "pf")
    falls = next(c for c in rep["shortlist"] if c["shot_id"] == ids["falls"])
    assert falls["handles"] == {"before_frames": 30, "after_frames": 180, "before_s": 1.0, "after_s": 6.0,
                                "basis": "catalog_shot"}
    assert falls["src_in_tc"] == "00:00:01:00" and falls["src_out_tc"] == "00:00:04:00"


def test_risks_and_not_assessed(project, tmp_path):
    root, ids = project
    rep = PF.preflight("waterfall harbour ferry", root, out_dir=tmp_path / "pf")
    pair = next(p for p in rep["pairs"] if p["a"] == ids["falls"] and p["b"] == ids["ferry"])
    kinds = {r["risk"] for r in pair["risks"]}
    assert {"camera_motion_mismatch", "resolution_mismatch", "fps_mismatch"} <= kinds
    assert pair["not_assessed"] == "E2 (camera solve / depth / segmentation)"
    assert pair["complexity"] in {"M", "L"} and pair["strategies"]
    assert pair["proof_required"].startswith("3-5 s composite")
    excl = next(c for c in rep["shortlist"] if c["shot_id"] == ids["excl"])
    assert any(r["risk"] == "excluded_or_unprocessed" for r in excl["risks"])
    md = (tmp_path / "pf" / "PREFLIGHT.md").read_text()
    assert "not_assessed" in md and "IMG_0001.MOV" in md
    assert json.loads((tmp_path / "pf" / "preflight.json").read_text())["not_assessed"]


def test_short_handles_and_unknown_motion(tmp_path):
    root = tmp_path / "p"
    (root / "catalog").mkdir(parents=True)
    conn = db.connect(root / "catalog" / "catalog.db")
    a = _asset(conn, 9, "IMG_9.MOV", frames=100)
    b = _asset(conn, 8, "IMG_8.MOV", frames=100)
    sa = _shot(conn, a, 0, 90, "harbour lights", ["harbour"], None)
    sb = _shot(conn, b, 10, 100, "harbour boats", ["harbour"], 1.0)
    conn.close()
    rep = PF.preflight("harbour", root, out_dir=tmp_path / "pf")
    pair = next(p for p in rep["pairs"] if p["a"] == sa and p["b"] == sb)
    r = {x["risk"]: x for x in pair["risks"]}
    assert "short_handles" in r
    assert r["camera_motion"]["status"] == "unknown"


def test_must_include_reported(project, tmp_path):
    root, _ = project
    rep = PF.preflight("waterfall", root, must_include=["ferry", "volcano"], out_dir=tmp_path / "pf")
    assert rep["must_include_missing"] == ["volcano"]


def test_catalog_untouched_and_no_network(project, tmp_path, monkeypatch):
    root, _ = project
    def boom(*a, **k):
        raise AssertionError("network")
    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr("subprocess.run", boom)                   # never renders / launches anything
    cat = root / "catalog" / "catalog.db"
    before = _sha(cat)
    PF.preflight("waterfall harbour", root, out_dir=tmp_path / "pf")
    assert _sha(cat) == before


def test_refuses_existing_report(project, tmp_path):
    root, _ = project
    PF.preflight("waterfall", root, out_dir=tmp_path / "pf")
    with pytest.raises(FileExistsError):
        PF.preflight("waterfall", root, out_dir=tmp_path / "pf")


def test_tokens():
    assert PF.tokens("The Waterfalls, and a HARBOUR!") == {"waterfall", "harbour"}


def test_shortlist_covers_both_sides_of_the_brief(tmp_path):
    root = tmp_path / "p"
    (root / "catalog").mkdir(parents=True)
    conn = db.connect(root / "catalog" / "catalog.db")
    harb = [_shot(conn, _asset(conn, 20 + i, f"H{i}.MOV"), 0, 90, "big harbour ferry water", ["harbour"], 1.0)
            for i in range(5)]
    falls = _shot(conn, _asset(conn, 40, "F.MOV"), 0, 90, "Shifen waterfall", ["waterfall"], 1.0)
    conn.close()
    rep = PF.preflight("tall waterfall to big harbour ferry water", root, out_dir=tmp_path / "pf", top=3)
    ids = [c["shot_id"] for c in rep["shortlist"]]
    assert falls in ids and len(ids) == 3 and set(ids) - {falls} <= set(harb)


# --- E2-C: handles are never a fabricated 0 ---------------------------------------------------------------------
def test_whole_clip_shot_handles_are_unknown_not_zero(project, tmp_path):
    root, ids = project
    rep = PF.preflight("harbour ferry waterfall", root, out_dir=tmp_path / "pf")
    ferry = next(c for c in rep["shortlist"] if c["shot_id"] == ids["ferry"])          # 0..600 of 900: NOT whole clip
    assert ferry["handles"]["after_frames"] == 300 and ferry["handles"]["basis"] == "catalog_shot"
    market_root = tmp_path / "m"; (market_root / "catalog").mkdir(parents=True)
    conn = db.connect(market_root / "catalog" / "catalog.db")
    a = _asset(conn, 5, "IMG_5.MOV", frames=300); b = _asset(conn, 6, "IMG_6.MOV", frames=300)
    sa = _shot(conn, a, 0, 300, "harbour night", ["harbour"], 1.0)                    # whole clip
    sb = _shot(conn, b, 0, 300, "harbour day", ["harbour"], 1.0)
    conn.close()
    rep = PF.preflight("harbour", market_root, out_dir=tmp_path / "pf2")
    c = next(x for x in rep["shortlist"] if x["shot_id"] == sa)
    assert c["handles"]["before_s"] is None and c["handles"]["after_s"] is None
    assert c["handles"]["basis"] == "unknown" and "whole-clip" in c["handles"]["reason"]
    pair = next(p for p in rep["pairs"] if p["a"] == sa and p["b"] == sb)
    sh = next(r for r in pair["risks"] if r["risk"] == "short_handles")
    assert sh["status"] == "unknown" and "0.0" not in sh["detail"]
    # an explicit range gives measured handles
    rep = PF.preflight("harbour", market_root, out_dir=tmp_path / "pf3", ranges={"IMG_5.MOV": [60, 240]})
    c = next(x for x in rep["shortlist"] if x["shot_id"] == sa)
    assert c["handles"] == {"before_frames": 60, "after_frames": 60, "before_s": 2.0, "after_s": 2.0, "basis": "explicit_range"}
    assert c["src_in"] == 60 and c["range_basis"] == "explicit_range"
    with pytest.raises(ValueError, match="outside the asset"):
        PF.preflight("harbour", market_root, out_dir=tmp_path / "pf4", ranges={"IMG_5.MOV": [0, 999]})


def test_unknown_frame_count_gives_unknown_after_handle():
    from fractions import Fraction
    h = PF._handles(10, 50, None, Fraction(30), "catalog_shot")
    assert h["before_frames"] == 10 and h["after_frames"] is None and h["basis"] == "unknown"


def test_scene_evidence_unavailable_source_is_not_assessed(project, tmp_path):
    root, ids = project                                       # catalog paths are fake (/raw/...): nothing to analyse
    rep = PF.preflight("waterfall harbour ferry", root, out_dir=tmp_path / "pf", scene=True)
    pooled = [c for c in rep["shortlist"] if "scene" in c]
    assert pooled and all(c["scene"]["camera"]["status"] == "not_assessed" for c in pooled)
    assert "source unavailable" in pooled[0]["scene"]["camera"]["reason"]
    assert rep["scene_analysis"] is True and rep["not_assessed"]["depth"]


def test_scene_evidence_on_synthetic_footage(tmp_path):
    """Two real (synthetic) clips: A pans fast, B pans slowly the other way -> measured camera_motion_mismatch."""
    from travelstudio.vfx.scene.artifacts import SceneCache
    from tests.unit.vfx.scene.conftest import make_video
    va = make_video(tmp_path / "A.mp4", n=60, pan=4.0, seed=1); vb = make_video(tmp_path / "B.mp4", n=60, pan=-0.5, seed=2)
    root = tmp_path / "p"; (root / "catalog").mkdir(parents=True)
    conn = db.connect(root / "catalog" / "catalog.db")
    ids = []
    for n_, v in ((11, va), (12, vb)):
        aid = "sha256:" + f"{n_:016x}" + "0" * 48
        db.upsert_asset(conn, MediaAsset(asset_id=aid, paths=[str(v)], size=1, kind=AssetKind.VIDEO, format="mp4",
                                         rate="30000/1001", frame_count=60, duration=2, width=320, height=240, status=AssetStatus.OK))
        ids.append(_shot(conn, aid, 0, 60, "harbour pan", ["harbour"], 1.0, rate="30000/1001"))
    conn.close()
    rep = PF.preflight("harbour", root, out_dir=tmp_path / "pf", scene=True, scene_cache=SceneCache(tmp_path / "cache"))
    a = next(c for c in rep["shortlist"] if c["shot_id"] == ids[0])
    ev = a["scene"]["camera"]
    assert ev["status"] == "assessed"
    w = ev["windows"]["whole"]
    assert w["verified"] and w["motion"]["sum_dx_px"] < -150 and "pans right" in w["motion"]["dominant"]
    assert w["calibration"]["status"] in ("unknown", "inconclusive")
    assert any("lens calibration" in x for x in w["geometric_warnings"])
    pair = next(p for p in rep["pairs"] if p["a"] == ids[0] and p["b"] == ids[1])
    cm = next(r for r in pair["risks"] if r["risk"].startswith("camera_motion"))
    assert cm["risk"] == "camera_motion_mismatch" and cm["basis"].startswith("measured")
    assert "camera motion measured" in pair["not_assessed"]
    md = (tmp_path / "pf" / "PREFLIGHT.md").read_text()
    assert "Measured camera evidence" in md and "(verified)" in md
    rep2 = PF.preflight("harbour", root, out_dir=tmp_path / "pf2", scene=True, scene_cache=SceneCache(tmp_path / "cache"))
    assert next(c for c in rep2["shortlist"] if c["shot_id"] == ids[0])["scene"]["camera"]["windows"]["whole"]["cache_hit"]


def test_motion_wording_depends_on_camera_model():
    from travelstudio.vfx.scene import trajectory as T
    from travelstudio.vfx.scene.preflight_scene import motion_summary
    fr = [{"t": t, "dx": -2.0, "dy": 0.0, "rot_deg": 0.0, "scale": 1.0, "h_inlier_ratio": 0.9, "tracks": 300} for t in range(1, 20)]
    rows = T.rows_from_report(fr, 0, 20, 1.0, 120)
    assert "camera pans right" in motion_summary(rows, rotation_only=True)["dominant"]
    m = motion_summary(rows, rotation_only=False)["dominant"]
    assert "pans" not in m and "NOT rotation-only" in m
    assert motion_summary([rows[0]])["dominant"].startswith("unknown")


def test_join_speed_requires_valid_frames_at_the_cut():
    from travelstudio.vfx.scene import trajectory as T
    from travelstudio.vfx.scene.preflight_scene import edge_speed
    fr = [{"t": t, "dx": 1.0, "dy": 0.0, "rot_deg": 0.0, "scale": 1.0, "h_inlier_ratio": 0.9, "tracks": 300} for t in range(1, 40)]
    rows = T.rows_from_report(fr, 0, 40, 1.0, 120)
    assert edge_speed(rows, "tail")["frames"] == [25, 39] and edge_speed(rows, "head")["frames"] == [1, 15]
    fr[-1]["dx"] = None                                             # the LAST frame failed: no join estimate
    assert edge_speed(T.rows_from_report(fr, 0, 40, 1.0, 120), "tail") is None
