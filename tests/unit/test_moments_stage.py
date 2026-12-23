"""moments@1 job stage + CLI: idempotent, stale rows replaced, recipe change invalidates only moments."""
from datetime import datetime, timezone

from typer.testing import CliRunner

from tests.unit.test_analyze_pipeline import fake_whisper, ingested  # noqa: F401
from travelstudio.analysis import moments as M
from travelstudio.analysis.pipeline import analyze
from travelstudio.catalog import db
from travelstudio.cli.main import app
from travelstudio.core.models import ModelRun, Moment, make_moment_id
from travelstudio.core.project import ProjectPaths


def _rows(conn):
    return {r["moment_id"]: r["data"] for r in conn.execute("SELECT moment_id, data FROM moments")}


def _jobs(conn, stage):
    return {(r["job_key"], r["recipe_version"]): r["inputs_hash"] for r in
            conn.execute("SELECT job_key, recipe_version, inputs_hash FROM jobs WHERE stage=?", (stage,))}


def test_stage_idempotent_stale_replaced_recipe_change_only_moments(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    analyze(root)
    rep = M.run_moments(root)
    assert rep["failed"] == 0 and rep["executed"] == rep["shots"] > 0
    conn = db.connect(ProjectPaths(root).db)
    shots = [s for a in db.all_assets(conn) for s in db.shots_for(conn, a.asset_id)
             if db.get_analysis(conn, s.shot_id, "technical")]
    first = _rows(conn)
    assert first and {m.shot_id for m in db.all_moments(conn)} == {s.shot_id for s in shots}
    for m in db.all_moments(conn):
        assert m.provenance.provider == "local" and m.provenance.model == "moments_rules"
        assert len(m.provenance.input_hashes) >= 3 and m.recipe_version == M.RECIPE.id == "moments@3"
    assert rep["by_kind"] and rep["mean_len_s"] > 0 and "by_length" in rep

    again = M.run_moments(root)                                   # idempotent, byte-identical
    assert again["executed"] == 0 and _rows(conn) == first

    # an owner moment survives; a stale rules moment of the shot is replaced on re-run
    s = shots[0]
    run = ModelRun(provider="owner", model="hand", created_at=datetime(2025, 3, 20, tzinfo=timezone.utc))
    owner = Moment(moment_id=make_moment_id(s.asset_id, s.src_in, s.src_in + 1, "owner"), shot_id=s.shot_id,
                   asset_id=s.asset_id, src_in=s.src_in, src_out=s.src_in + 1, rate=s.rate, kind="other",
                   salience=0.1, source="owner", provenance=run, recipe_version="owner")
    stale = owner.model_copy(update={"moment_id": make_moment_id(s.asset_id, s.src_in, s.src_in + 2, "rules"),
                                     "src_out": s.src_in + 2, "source": "rules"})
    db.put_moment(conn, owner)
    db.put_moment(conn, stale)
    analyses = {r["analysis_id"]: r["data"] for r in conn.execute("SELECT analysis_id, data FROM analyses")}
    sig_jobs = _jobs(conn, "signals")
    new = M.MomentRecipe(id="moments@test", floor_score=0.3)
    rep3 = M.run_moments(root, recipe=new)
    assert rep3["executed"] == rep3["shots"] and rep3["signals"]["executed"] == 0
    ids = set(_rows(conn))
    assert owner.moment_id in ids and stale.moment_id not in ids
    assert {m.recipe_version for m in db.all_moments(conn) if m.source == "rules"} == {"moments@test"}
    assert {r["analysis_id"]: r["data"] for r in conn.execute("SELECT analysis_id, data FROM analyses")} == analyses
    assert _jobs(conn, "signals") == sig_jobs

    rep4 = M.run_moments(root)                       # back to the default: its job is done but the rows were replaced
    assert rep4["executed"] == rep4["shots"]
    assert {k: v for k, v in _rows(conn).items() if k != owner.moment_id} == first


def test_cli_moments(tmp_path, media, fake_whisper, monkeypatch):
    root = ingested(tmp_path, media)
    analyze(root)
    r = CliRunner().invoke(app, ["moments", "--project", str(root)])
    assert r.exit_code == 0, r.output
    assert "moments:" in r.output and "by kind" in r.output and "shots >= 20 s with >= 2 moments" in r.output
    assert "recipe: moments@3" in r.output
    r1 = CliRunner().invoke(app, ["moments", "--project", str(root), "--recipe", "moments@1"])
    assert r1.exit_code == 0 and "recipe: moments@1" in r1.output
    assert CliRunner().invoke(app, ["moments", "--project", str(root), "--recipe", "bogus"]).exit_code == 1


def _semantic(s, desc, when):
    from travelstudio.core.models import Analysis, SemanticPayload
    return Analysis(analysis_id=f"{s.shot_id}:semantic", shot_id=s.shot_id, asset_id=s.asset_id, level="L2",
                    kind="semantic", payload=SemanticPayload(description=desc, evidence_frames=[s.src_in]),
                    confidence=0.8, provenance=ModelRun(provider="fake", model="gem", created_at=when),
                    recipe_version="semantic@2")


def test_semantic_change_reruns_only_that_shots_moments_and_created_at_is_input_epoch(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    analyze(root)
    conn = db.connect(ProjectPaths(root).db)
    shots = [s for a in db.all_assets(conn) for s in db.shots_for(conn, a.asset_id)
             if db.get_analysis(conn, s.shot_id, "technical")]
    s = shots[0]
    late = datetime(2031, 1, 1, tzinfo=timezone.utc)
    db.put_analysis(conn, _semantic(s, "first", late))
    M.run_moments(root)
    ms = db.moments_for_shot(conn, s.shot_id)
    assert ms and all(m.provenance.created_at == late for m in ms)           # latest input, not technical's
    other = {r["moment_id"]: r["data"] for r in conn.execute("SELECT moment_id, data FROM moments WHERE shot_id!=?",
                                                             (s.shot_id,))}
    analyses = {r["analysis_id"]: r["data"] for r in conn.execute("SELECT analysis_id, data FROM analyses")}
    db.put_analysis(conn, _semantic(s, "second", late))
    analyses[f"{s.shot_id}:semantic"] = db.get_analysis(conn, s.shot_id, "semantic").model_dump_json()
    rep = M.run_moments(root)
    assert rep["executed"] == 1 and rep["signals"]["executed"] == 0
    assert all(m.description == "second" or "second" in (m.description or "") for m in db.moments_for_shot(conn, s.shot_id))
    assert {r["moment_id"]: r["data"] for r in conn.execute("SELECT moment_id, data FROM moments WHERE shot_id!=?",
                                                            (s.shot_id,))} == other
    assert {r["analysis_id"]: r["data"] for r in conn.execute("SELECT analysis_id, data FROM analyses")} == analyses


def test_shot_losing_technical_or_signals_loses_its_rules_moments(tmp_path, media, fake_whisper):
    from travelstudio.analysis.signals import artifact_path
    root = ingested(tmp_path, media)
    analyze(root)
    M.run_moments(root)
    paths = ProjectPaths(root)
    conn = db.connect(paths.db)
    shots = [s for a in db.all_assets(conn) for s in db.shots_for(conn, a.asset_id) if db.moments_for_shot(conn, s.shot_id)]
    assert len(shots) >= 2
    a, b = shots[0], shots[1]
    conn.execute("DELETE FROM analyses WHERE shot_id=? AND kind='technical'", (a.shot_id,))
    rep = M.run_moments(root)
    assert db.moments_for_shot(conn, a.shot_id) == [] and rep["dropped_stale"] >= 1
    artifact_path(paths, b.shot_id).unlink()
    import travelstudio.analysis.signals as S
    orig = S.run_signals
    S.run_signals = lambda root, log=None: {"executed": 0, "skipped": 0, "failed": 0, "shots": 0}
    try:
        M.run_moments(root)
    finally:
        S.run_signals = orig
    assert db.moments_for_shot(conn, b.shot_id) == []
    msgs = [r["message"] for r in conn.execute("SELECT message FROM error_events WHERE stage='moments'")]
    assert any(a.shot_id in m for m in msgs) and any(b.shot_id in m for m in msgs)
