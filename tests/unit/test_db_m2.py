from datetime import datetime, timezone

import numpy as np

from travelstudio.catalog import db
from travelstudio.core.models import Analysis, ModelRun, Shot, ShotRelationship, TechnicalPayload, make_shot_id

AID = "sha256:" + "cd" * 32
RUN = ModelRun(provider="local", model="opencv", created_at=datetime(2025, 3, 20, tzinfo=timezone.utc))


def shot(i, a, b):
    return Shot(shot_id=make_shot_id(AID, a), asset_id=AID, index=i, src_in=a, src_out=b, rate="30",
                boundary_method="scdet", recipe_version="shots@1")


def tech(s):
    return Analysis(analysis_id=f"{s.shot_id}|technical", shot_id=s.shot_id, asset_id=AID, level="L0",
                    kind="technical", payload=TechnicalPayload(sample_frames=[s.src_in], has_audio=False),
                    confidence=1.0, provenance=RUN, recipe_version="visual@1")


def test_current_version_tables(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    assert db.current_version(conn) == db.DB_VERSION
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"shots", "analyses", "relationships", "embeddings", "upload_audit", "cost_ledger"} <= names


def test_replace_shots_drops_stale_analyses(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    s1, s2 = shot(0, 0, 30), shot(1, 30, 60)
    db.replace_shots(conn, AID, [s1, s2])
    db.put_analysis(conn, tech(s2))
    s3 = shot(1, 40, 60)
    db.replace_shots(conn, AID, [shot(0, 0, 40), s3])
    assert [s.src_in for s in db.shots_for(conn, AID)] == [0, 40]
    assert db.get_analysis(conn, s2.shot_id, "technical") is None


def test_changed_shot_same_id_drops_derived_rows(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    s = shot(0, 0, 30)
    db.replace_shots(conn, AID, [s])
    db.put_analysis(conn, tech(s))
    db.replace_shots(conn, AID, [shot(0, 0, 40)])          # same shot_id (src_in), new src_out
    assert db.get_analysis(conn, s.shot_id, "technical") is None
    db.put_analysis(conn, tech(s))
    db.replace_shots(conn, AID, [shot(0, 0, 40)])          # unchanged: derived rows kept
    assert db.get_analysis(conn, s.shot_id, "technical") is not None


def test_analysis_roundtrip_and_listing(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    s = shot(0, 0, 30)
    db.replace_shots(conn, AID, [s])
    db.put_analysis(conn, tech(s))
    assert db.get_analysis(conn, s.shot_id, "technical") == tech(s)
    assert len(db.analyses_for(conn, s.shot_id)) == 1


def test_relationships_embeddings_audit_ledger(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    r = ShotRelationship(a="x", b="y", kind="visual_similarity", score=0.5, directional=False,
                         method="hist_phash", version="1")
    db.put_relationship(conn, r)
    db.put_relationship(conn, r)                      # upsert, not duplicate
    assert db.relationships(conn, shot_id="x") == [r]
    v = np.arange(4, dtype=np.float32)
    db.put_embedding(conn, "x", "hist_phash", "1", v)
    assert np.array_equal(db.embeddings(conn, "hist_phash", "1")["x"], v)
    db.add_audit(conn, "x", "ph", "upload_policy@1", "deny", "cloud_vision disabled", "none", "gemini", "semantic@1", 3, 1200)
    a = db.audits(conn)[0]
    assert a["decision"] == "deny" and a["provider"] == "gemini" and a["purpose"] == "semantic@1" and a["n_parts"] == 3
    real = tmp_path / "thumb.jpg"
    real.write_bytes(b"jpegbytes")
    assert db.record_media_view(conn, "anthropic", "QC orientation", ["/p/thumb1.jpg", str(real)]) == 2
    rows = db.audits(conn)
    assert rows[-2]["provider"] == "anthropic" and rows[-2]["payload_hash"] == "/p/thumb1.jpg" and rows[-2]["n_bytes"] == 0
    import hashlib
    assert rows[-1]["payload_hash"] == "sha256:" + hashlib.sha256(b"jpegbytes").hexdigest()
    assert rows[-1]["n_bytes"] == 9 and str(real) in rows[-1]["reason"]
    db.add_cost(conn, "gemini", "m", "semantic@1", "x", 1000, 100, 0.01)
    db.add_cost(conn, "gemini", "m", "semantic@1", "y", 1000, 100, 0.02)
    assert abs(db.cost_total(conn) - 0.03) < 1e-9


def test_m2_migration_rerunnable_after_version_reset(tmp_path):
    import sqlite3
    p = tmp_path / "c.db"
    conn = db.connect(p)
    s = shot(0, 0, 30)
    db.replace_shots(conn, AID, [s])
    conn.close()
    raw = sqlite3.connect(p)
    raw.execute("UPDATE meta SET value='1' WHERE key='db_version'")
    raw.commit()
    raw.close()
    conn = db.connect(p)  # tables/indexes already exist; must not raise or lose data
    assert db.current_version(conn) == db.DB_VERSION
    assert [x.shot_id for x in db.shots_for(conn, AID)] == [s.shot_id]
