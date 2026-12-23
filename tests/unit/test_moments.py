from datetime import datetime, timezone

import pytest

from travelstudio.catalog import db
from travelstudio.core.models import Evidence, ModelRun, Moment, SCHEMA_VERSIONS, Shot, make_moment_id, make_shot_id

AID = "sha256:" + "ef" * 32
RUN = ModelRun(provider="local", model="rules", created_at=datetime(2025, 3, 20, tzinfo=timezone.utc))


def shot(a, b, idx=0):
    return Shot(shot_id=make_shot_id(AID, a), asset_id=AID, index=idx, src_in=a, src_out=b, rate="30",
                boundary_method="scdet", recipe_version="shots@1")


def moment(a, b, shot_in=0, **kw):
    d = dict(moment_id=make_moment_id(AID, a, b, kw.get("source", "rules")), shot_id=make_shot_id(AID, shot_in), asset_id=AID, src_in=a,
             src_out=b, rate="30", kind="reaction", salience=0.5, source="rules", provenance=RUN,
             recipe_version="moments@1")
    d.update(kw)
    return Moment(**d)


def test_moment_id_and_defaults():
    m = moment(10, 40, evidence=[Evidence(frame=12, t=0.4)])
    assert m.moment_id == "moment:efefefefefefefef:000010:000040:rules"
    assert m.parent_relation == "within" and m.description is None
    assert SCHEMA_VERSIONS["Moment"] == "1.1.0"


def test_moment_validators():
    with pytest.raises(ValueError):
        moment(10, 10, moment_id="moment:efefefefefefefef:000010:000010:rules")
    with pytest.raises(ValueError):                         # id must match asset/in/out
        moment(10, 40, moment_id=make_moment_id(AID, 10, 41, "rules"))
    with pytest.raises(ValueError):
        moment(10, 40, salience=1.5)
    with pytest.raises(ValueError):
        moment(10, 40, kind="bogus")
    with pytest.raises(ValueError):
        moment(10, 40, description="x" * 401)


def test_migration_4_creates_moments_table_rerunnable(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    assert db.current_version(conn) == db.DB_VERSION >= 4       # later migrations (M3: 5) stack on top
    conn.execute("UPDATE meta SET value='3' WHERE key='db_version'")
    assert db.migrate(conn) == db.DB_VERSION
    cols = {r[1] for r in conn.execute("PRAGMA table_info(moments)")}
    assert {"moment_id", "shot_id", "asset_id", "src_in", "src_out", "kind", "salience", "data"} <= cols


def test_put_and_query_moments(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100), shot(100, 200, 1)])
    m1, m2, m3 = moment(50, 80), moment(10, 20), moment(120, 150, shot_in=100)
    for m in (m1, m2, m3):
        db.put_moment(conn, m)
    db.put_moment(conn, m1)                                  # idempotent
    assert [m.moment_id for m in db.moments_for_shot(conn, make_shot_id(AID, 0))] == [m2.moment_id, m1.moment_id]
    assert [m.moment_id for m in db.moments_for_asset(conn, AID)] == [m2.moment_id, m1.moment_id, m3.moment_id]
    assert len(db.all_moments(conn)) == 3


def test_put_moment_must_lie_inside_parent_shot(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100)])
    with pytest.raises(ValueError):
        db.put_moment(conn, moment(90, 110))                 # exceeds shot
    with pytest.raises(ValueError):                          # unknown shot
        db.put_moment(conn, moment(120, 130, shot_in=100))


def test_replace_shots_drops_moments_of_stale_or_changed_shots(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100), shot(100, 200, 1)])
    keep, changed = moment(120, 150, shot_in=100), moment(10, 20)
    db.put_moment(conn, keep)
    db.put_moment(conn, changed)
    db.replace_shots(conn, AID, [shot(0, 90), shot(100, 200, 1)])   # first shot's span changed
    assert [m.moment_id for m in db.all_moments(conn)] == [keep.moment_id]
    db.replace_shots(conn, AID, [shot(0, 90)])                      # second shot gone
    assert db.all_moments(conn) == []


def test_spans_cut_validator():
    s1, s2 = make_shot_id(AID, 0), make_shot_id(AID, 100)
    m = moment(90, 110, parent_relation="spans_cut", end_shot_id=s2)
    assert m.end_shot_id == s2
    with pytest.raises(ValueError):
        moment(90, 110, parent_relation="spans_cut")                          # needs end_shot_id
    with pytest.raises(ValueError):
        moment(90, 110, parent_relation="spans_cut", end_shot_id=s1)          # must differ
    with pytest.raises(ValueError):
        moment(10, 20, end_shot_id=s2)                                        # within forbids it


def test_spans_cut_stored_across_contiguous_shots_only(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100), shot(100, 200, 1), shot(200, 300, 2)])
    s = make_shot_id
    ok = moment(90, 110, parent_relation="spans_cut", end_shot_id=s(AID, 100))
    db.put_moment(conn, ok)
    db.put_moment(conn, moment(90, 250, parent_relation="spans_cut", end_shot_id=s(AID, 200)))   # three shots
    with pytest.raises(ValueError):                                           # exceeds union
        db.put_moment(conn, moment(90, 210, parent_relation="spans_cut", end_shot_id=s(AID, 100)))
    db.replace_shots(conn, AID, [shot(0, 100), shot(100, 150, 1), shot(200, 300, 2)])
    assert db.all_moments(conn) == []                                         # second shot changed -> dropped


def test_spans_cut_requires_contiguity(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100), shot(150, 200, 1)])            # gap
    with pytest.raises(ValueError):
        db.put_moment(conn, moment(90, 160, parent_relation="spans_cut", end_shot_id=make_shot_id(AID, 150)))


def test_rules_and_model_moments_coexist(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100)])
    a, b = moment(10, 20, source="rules"), moment(10, 20, source="model")
    assert a.moment_id != b.moment_id
    db.put_moment(conn, a)
    db.put_moment(conn, b)
    assert len(db.moments_for_shot(conn, make_shot_id(AID, 0))) == 2


def test_moments_in_range(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.replace_shots(conn, AID, [shot(0, 100)])
    for a, b in ((10, 20), (30, 50), (60, 90)):
        db.put_moment(conn, moment(a, b))
    assert [m.src_in for m in db.moments_in_range(conn, AID, 20, 60)] == [30]      # [20,60): touching edges excluded
    assert [m.src_in for m in db.moments_in_range(conn, AID, 15, 61)] == [10, 30, 60]
    assert db.moments_in_range(conn, AID, 90, 100) == []
