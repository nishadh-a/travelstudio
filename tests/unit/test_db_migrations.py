import sqlite3

import pytest

from travelstudio.catalog import db


def _cols(conn, table):
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def test_fresh_db_is_current(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    assert db.current_version(conn) == db.DB_VERSION
    assert "inputs_hash" in _cols(conn, "jobs")


def test_v1_db_migrates_and_keeps_rows(tmp_path):
    p = tmp_path / "old.db"
    raw = sqlite3.connect(p)
    raw.executescript(db.SCHEMA_SQL)
    raw.execute("INSERT INTO meta(key, value) VALUES ('db_version', '1')")
    raw.execute("INSERT INTO jobs(stage, job_key, recipe_version, status) VALUES ('proxy','k','proxy@1','done')")
    raw.commit()
    raw.close()
    conn = db.connect(p)
    assert db.current_version(conn) == db.DB_VERSION
    row = conn.execute("SELECT status, inputs_hash FROM jobs WHERE job_key='k'").fetchone()
    assert row["status"] == "done" and row["inputs_hash"] is None


def test_migrate_is_idempotent(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    assert db.migrate(conn) == db.DB_VERSION
    assert db.migrate(conn) == db.DB_VERSION


def test_newer_catalog_is_refused(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    conn.execute("UPDATE meta SET value='99' WHERE key='db_version'")
    with pytest.raises(RuntimeError, match="newer"):
        db.migrate(conn)


def test_migration_rerunnable_after_version_reset(tmp_path):
    p = tmp_path / "c.db"
    db.connect(p).close()
    raw = sqlite3.connect(p)
    raw.execute("UPDATE meta SET value='1' WHERE key='db_version'")
    raw.commit()
    raw.close()
    conn = db.connect(p)  # column already exists; must not raise
    assert db.current_version(conn) == db.DB_VERSION


def _race_worker(path, barrier, q):
    try:
        barrier.wait(timeout=30)
        db.connect(path).close()
        q.put(None)
    except BaseException as exc:  # reported to the parent
        import traceback
        q.put(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


@pytest.mark.parametrize("round_", range(5))
def test_concurrent_connects_migrate_once(tmp_path, round_):
    import multiprocessing as mp
    p = tmp_path / "c.db"
    raw = sqlite3.connect(p)
    raw.execute("PRAGMA journal_mode=WAL")  # real catalogs are already WAL; the rollback->WAL switch itself races
    raw.executescript(db.SCHEMA_SQL)
    raw.execute("INSERT INTO meta(key, value) VALUES ('db_version', '1')")
    raw.commit()
    raw.close()
    n = 4
    ctx = mp.get_context("spawn")
    barrier, q = ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=_race_worker, args=(str(p), barrier, q)) for _ in range(n)]
    for pr in procs:
        pr.start()
    errors = [q.get(timeout=60) for _ in procs]
    for pr in procs:
        pr.join(timeout=30)
    assert errors == [None] * n
    assert db.current_version(db.connect(p)) == db.DB_VERSION
