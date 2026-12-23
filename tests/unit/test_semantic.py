import json

import pytest

from travelstudio.analysis.pipeline import analyze
from travelstudio.analysis.semantic import to_analysis
from travelstudio.catalog import db
from travelstudio.core.models import ModelRun, Shot, make_shot_id
from travelstudio.core.project import ProjectPaths, load_config, save_config
from travelstudio.inference.types import Payload, Result
from tests.unit.test_analyze_pipeline import fake_whisper, ingested  # noqa: F401  (fixture re-export)

pytestmark = pytest.mark.usefixtures("fake_whisper")


def set_inference(root, **kw):
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    for k, v in kw.items():
        setattr(cfg.inference, k, v)
    save_config(paths.config, cfg)


def l2_rows(root):
    conn = db.connect(ProjectPaths(root).db)
    return conn, [db.get_analysis(conn, s.shot_id, "semantic") for s in db.all_shots(conn)]


def test_a5_local_provider_full_then_all_cache_hits(tmp_path, media):
    root = ingested(tmp_path, media)
    set_inference(root, provider="local")
    rep = analyze(root, l2="full")
    conn, rows = l2_rows(root)
    done = [r for r in rows if r is not None]
    assert done and all(r.status == "ok" for r in done) and rep.l2["by_status"] == {"ok": len(done)}
    for r in done:
        sal = db.get_analysis(conn, r.shot_id, "salience").payload
        assert set(r.payload.evidence_frames) <= set(sal.candidate_frames) and r.evidence
    assert db.cost_total(conn) == 0.0
    rep2 = analyze(root, l2="full", l2_refresh=True)              # refresh re-sends: all served by the cache
    assert rep2.l2["cache_hits"] == rep2.l2["shots"] == len(done) and rep2.jobs_executed == 0
    rep3 = analyze(root, l2="full")                                # default: ok rows are pinned, nothing re-sent
    assert rep3.l2["pinned"] == len(done) and rep3.l2["cache_hits"] == rep3.l2["calls"] == 0


def test_a12_provider_swap_by_config_only(tmp_path, media):
    root = ingested(tmp_path, media)
    analyze(root, l2="full")                                   # default provider: null
    _, rows = l2_rows(root)
    assert {r.status for r in rows if r} == {"unavailable"}
    set_inference(root, provider="local")
    analyze(root, l2="full")
    _, rows = l2_rows(root)
    assert {r.status for r in rows if r} == {"ok"}


class Failing:
    def send(self, request, timeout):
        raise AssertionError("network must not be called")


def test_a15_gemini_configured_but_privacy_off_blocks_everything(tmp_path, media):
    root = ingested(tmp_path, media)
    set_inference(root, provider="gemini", model="gemini-test", price_input_per_mtok=0.3, price_output_per_mtok=2.5)
    rep = analyze(root, l2="full", transport=Failing())
    conn, rows = l2_rows(root)
    done = [r for r in rows if r]
    assert done and {r.status for r in done} == {"blocked_privacy"}
    assert len(db.audits(conn)) == len(done) and all(a["decision"] == "deny" for a in db.audits(conn))
    assert rep.l2["calls"] == 0 and db.cost_total(conn) == 0.0


def test_dry_run_estimate_and_sample_page_without_network(tmp_path, media):
    root = ingested(tmp_path, media)
    set_inference(root, provider="gemini", model="gemini-test", price_input_per_mtok=0.3, price_output_per_mtok=2.5)
    rep = analyze(root, l2="dry-run", transport=Failing())
    est = rep.l2
    paths = ProjectPaths(root)
    assert est["images"] >= est["shots"] > 0 and est["cost_usd"] > 0 and est["cap_usd"] == 5.0
    assert (paths.reviews / "l2_dryrun.html").exists()
    assert json.loads((paths.manifests / "l2_estimate.json").read_text())["images"] == est["images"]
    assert sum(est["face_status"].values()) == est["shots"]
    assert set(est["decisions_now"]) <= {"allow", "deny"} and est["decisions_now"].get("allow", 0) == 0


def test_dry_run_without_prices_reports_tokens_only(tmp_path, media):
    root = ingested(tmp_path, media)
    est = analyze(root, l2="dry-run").l2
    assert est["cost_usd"] is None and est["tokens_in"] > 0


def test_invalid_evidence_zeroes_confidence():
    aid = "sha256:" + "ee" * 32
    s = Shot(shot_id=make_shot_id(aid, 0), asset_id=aid, index=0, src_in=0, src_out=60, rate="30",
             boundary_method="whole_clip", recipe_version="shots@1")
    p = Payload(asset_id=aid, shot_id=s.shot_id, kind="frames", mime="image/jpeg", parts=(), frame_refs=(10, 20),
                face_status="none")
    from datetime import datetime, timezone
    run = ModelRun(provider="x", model="y", created_at=datetime.now(timezone.utc))
    data = {"description": "d", "location_candidate": None, "location_evidence": None, "subjects": [], "actions": [],
            "expressions": [], "emotional_beat": None, "narrative_relevance": 0.5, "composition": None,
            "confidence": 0.9, "evidence_frames": [99]}
    a = to_analysis(s, p, Result("ok", data, run))
    assert a.confidence == 0.0 and "invalid_or_missing_evidence" in a.payload.flags and a.payload.evidence_frames == []


def test_switch_decision_matches_check_switches():
    from travelstudio.core.config import Privacy
    from travelstudio.inference.policy import switch_decision
    assert not switch_decision(Privacy(), "frames", "none").allowed
    assert switch_decision(Privacy(cloud_vision=True), "frames", "none").allowed
    assert not switch_decision(Privacy(cloud_vision=True), "frames", "uncertain").allowed
    assert switch_decision(Privacy(cloud_vision=True, cloud_faces=True), "frames", "present").allowed
    assert not switch_decision(Privacy(cloud_vision=True, cloud_faces=True), "segment", "none").allowed


def test_dry_run_predicts_cp2_allow_and_bounds_output_tokens(tmp_path, media):
    root = ingested(tmp_path, media)
    est = analyze(root, l2="dry-run").l2
    cfg = load_config(ProjectPaths(root).config)
    assert est["decisions_cp2_proposal"] == {"allow": est["shots"]}           # stub payloads are not "empty parts"
    assert est["tokens_out"] == est["shots"] * 2 * cfg.inference.expected_output_tokens


def _semantic_case(evidence):
    from datetime import datetime, timezone
    aid = "sha256:" + "ee" * 32
    s = Shot(shot_id=make_shot_id(aid, 0), asset_id=aid, index=0, src_in=0, src_out=60, rate="30",
             boundary_method="whole_clip", recipe_version="shots@1")
    p = Payload(asset_id=aid, shot_id=s.shot_id, kind="frames", mime="image/jpeg", parts=(), frame_refs=(10, 20),
                face_status="none")
    run = ModelRun(provider="x", model="y", created_at=datetime.now(timezone.utc))
    data = {"description": "d", "location_candidate": None, "location_evidence": None, "subjects": [], "actions": [],
            "expressions": [], "emotional_beat": None, "narrative_relevance": 0.5, "composition": None,
            "confidence": 0.9, "evidence_frames": evidence}
    return to_analysis(s, p, Result("ok", data, run))


def test_duplicate_evidence_frames_deduplicated_in_order():
    a = _semantic_case([20, 10, 20, 10])
    assert a.payload.evidence_frames == [20, 10] and [e.frame for e in a.evidence] == [20, 10]
    assert a.confidence == 0.9 and "invalid_or_missing_evidence" not in a.payload.flags


def test_sample_dir_cleared_of_stale_jpgs_only(tmp_path, media):
    root = ingested(tmp_path, media)
    d = ProjectPaths(root).reviews / "l2_samples"
    d.mkdir(parents=True, exist_ok=True)
    (d / "stale_0.jpg").write_bytes(b"old")
    (d / "keep.txt").write_text("not ours")
    analyze(root, l2="dry-run")
    assert not (d / "stale_0.jpg").exists() and (d / "keep.txt").exists() and list(d.glob("*.jpg"))
    est = json.loads((ProjectPaths(root).manifests / "l2_estimate.json").read_text())
    assert "byte-level" in est["decisions_note"]
