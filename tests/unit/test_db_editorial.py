"""M3 T7: migration 6 (editorial tables) + repository functions + A3 deterministic rows."""
import sqlite3
from datetime import datetime, timezone
from fractions import Fraction

import pytest

from travelstudio.catalog import db
from travelstudio.core.models import (CreativeRecipe, EditDecision, FramingRecipe, ProxyRecord, RenderSegment,
                                      ReviewDecision, Timeline, make_edit_id, make_segment_key)
from travelstudio.editorial.conform import default_conform_policy

AID = "sha256:" + "ab" * 32
TL = "timeline:cp4-a"
TABLES = {"recipes", "edit_decisions", "timelines", "review_decisions", "render_segments"}


def _tables(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _indexes(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}


def _v5_db(path, monkeypatch):
    """A catalog exactly as released before T7 (db_version 5), with an edit proxy row in it."""
    with monkeypatch.context() as m:
        m.setattr(db, "MIGRATIONS", {k: v for k, v in db.MIGRATIONS.items() if k <= 5})
        m.setattr(db, "DB_VERSION", 5)
        conn = db.connect(path)
        assert db.current_version(conn) == 5 and not (TABLES & _tables(conn))
        db.put_proxy(conn, ProxyRecord(asset_id=AID, method="generated", path="/p/a.mp4", recipe_version="proxy@2"),
                     role="edit")
        conn.close()


def test_db_version_is_6():
    assert db.DB_VERSION == 6 == max(db.MIGRATIONS)


def test_fresh_db_has_editorial_tables(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    assert db.current_version(conn) == 6
    assert TABLES <= _tables(conn)
    assert {"idx_edit_decisions_timeline", "idx_edit_decisions_asset", "idx_recipes_kind", "idx_reviews_gate",
            "idx_render_segments_timeline"} <= _indexes(conn)


def test_v5_db_migrates_and_keeps_rows(tmp_path, monkeypatch):
    p = tmp_path / "v5.db"
    _v5_db(p, monkeypatch)
    conn = db.connect(p)
    assert db.current_version(conn) == 6 and TABLES <= _tables(conn)
    assert db.get_proxy(conn, AID, role="edit").path == "/p/a.mp4"
    assert db.migrate(conn) == 6                                    # idempotent
    conn.close()
    raw = sqlite3.connect(p)                                        # re-runnable after a version reset
    raw.execute("UPDATE meta SET value='5' WHERE key='db_version'")
    raw.commit()
    raw.close()
    conn = db.connect(p)
    assert db.current_version(conn) == 6 and TABLES <= _tables(conn)


def _fr():
    return FramingRecipe()


def _decisions():
    fr = _fr()
    out = []
    for i in range(3):
        out.append(EditDecision(
            edit_id=make_edit_id(TL, "V1", i), timeline_id=TL, seq=i, track="V1", asset_id=AID, src_rate="30",
            src_in=300 * i, src_out=300 * (i + 1), src_real_in=Fraction(10 * i), src_real_out=Fraction(10 * (i + 1)),
            tl_in=300 * i, tl_out=300 * (i + 1), audio_sync_required=bool(i % 2), framing_recipe_id=fr.recipe_id,
            framing_recipe_digest=fr.digest(), audio_role="location", decision_source="planner",
            rationale=f"beat {i}"))
    return out


def _populate(conn):
    db.put_recipe(conn, CreativeRecipe.from_framing(_fr(), source="default"))
    db.put_recipe(conn, default_conform_policy())
    db.put_timeline(conn, Timeline(timeline_id=TL, name="A", decision_source="planner"))
    db.replace_edit_decisions(conn, TL, list(reversed(_decisions())))


def test_repo_roundtrip(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    _populate(conn)
    fr = _fr()
    got = db.get_recipe(conn, fr.digest())
    assert got.kind == "framing" and got.as_framing() == fr
    pol = default_conform_policy()
    assert db.get_recipe(conn, pol.digest()) == pol
    assert [r.kind for r in db.list_recipes(conn)] == ["conform_policy", "framing"]
    assert [r.kind for r in db.list_recipes(conn, kind="framing")] == ["framing"]
    assert db.get_timeline(conn, TL).name == "A" and [t.timeline_id for t in db.list_timelines(conn)] == [TL]
    decs = db.edit_decisions_for(conn, TL)
    assert decs == _decisions()
    assert db.get_edit_decision(conn, decs[1].edit_id) == decs[1]
    assert db.edit_decisions_for(conn, TL, track="A1") == []
    # replace drops what is no longer in the edit
    db.replace_edit_decisions(conn, TL, _decisions()[:1])
    assert len(db.edit_decisions_for(conn, TL)) == 1


def test_replace_refuses_foreign_or_unknown_timeline(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    with pytest.raises(ValueError, match="unknown timeline"):
        db.replace_edit_decisions(conn, TL, _decisions())
    db.put_timeline(conn, Timeline(timeline_id="timeline:other", name="B", decision_source="planner"))
    with pytest.raises(ValueError, match="timeline"):
        db.replace_edit_decisions(conn, "timeline:other", _decisions())
    assert db.edit_decisions_for(conn, "timeline:other") == []


def test_recipes_are_content_addressed_and_immutable(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    pol = default_conform_policy()
    assert db.put_recipe(conn, pol) == pol.digest()
    db.put_recipe(conn, pol.model_copy(update={"source": "owner"}))     # same content: first row kept
    assert db.get_recipe(conn, pol.digest()).source == "default"
    assert len(db.list_recipes(conn)) == 1


def test_reviews_append_only_and_latest(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    t0 = datetime(2025, 3, 21, 10, tzinfo=timezone.utc)
    r0 = ReviewDecision(review_id="review:cp4:1", gate="cp4", subject_id="dirs:1", choice="select:a", created_at=t0)
    r1 = ReviewDecision(review_id="review:cp4:2", gate="cp4", subject_id="dirs:1", choice="select:b",
                        notes="more scenery", created_at=t0.replace(hour=11))
    r2 = ReviewDecision(review_id="review:cp4:3", gate="cp4", subject_id="dirs:2", choice="reject",
                        created_at=t0.replace(hour=12))
    db.put_review(conn, r1)
    db.put_review(conn, r0)
    db.put_review(conn, r2)
    with pytest.raises(ValueError, match="exists"):
        db.put_review(conn, r0.model_copy(update={"choice": "select:c"}))
    assert db.reviews(conn, "cp4") == [r0, r1, r2]
    assert db.latest_review(conn, "cp4", "dirs:1") == r1
    assert db.latest_review(conn, "cp4", "dirs:2") == r2
    assert db.latest_review(conn, "cp5", "dirs:1") is None


def test_render_segments(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    inputs = {"edit": make_edit_id(TL, "V1", 0), "framing": _fr().digest(), "frames": 300}
    s = RenderSegment(segment_key=make_segment_key(inputs), timeline_id=TL, edit_id=inputs["edit"], frames=300,
                      fps="30000/1001", path="render_cache/seg.mp4", inputs=inputs)
    db.put_render_segment(conn, s)
    assert db.get_render_segment(conn, s.segment_key) == s
    assert db.get_render_segment(conn, "f" * 64) is None
    assert db.render_segments_for(conn, TL) == [s]


def _dump(conn):
    out = {}
    for t in sorted(TABLES):
        out[t] = [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1")]
    return out


def test_a3_same_inputs_identical_rows(tmp_path):
    c1, c2 = db.connect(tmp_path / "1.db"), db.connect(tmp_path / "2.db")
    _populate(c1)
    _populate(c2)
    _populate(c2)                                  # re-running is a no-op on the rows
    assert _dump(c1) == _dump(c2) and _dump(c1)["edit_decisions"]
