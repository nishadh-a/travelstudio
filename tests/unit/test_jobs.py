import subprocess
import sys

import pytest

from travelstudio.catalog import db
from travelstudio.core.jobs import JobRunner


def test_idempotent_run(tmp_path):
    r = JobRunner(db.connect(tmp_path / "c.db"))
    calls = []
    out1 = r.run("s", "k", "v1", lambda: calls.append(1) or {"n": 1})
    out2 = r.run("s", "k", "v1", lambda: calls.append(1) or {"n": 2})
    assert (out1.status, out2.status) == ("done", "skipped")
    assert out2.outputs == {"n": 1} and calls == [1]
    assert r.run("s", "k", "v2", lambda: {"n": 3}).status == "done"   # new recipe version re-runs


def test_failure_recorded_then_retried(tmp_path):
    r = JobRunner(db.connect(tmp_path / "c.db"))

    def boom():
        raise ValueError("bad input")

    out = r.run("s", "k", "v", boom)
    assert out.status == "failed" and "bad input" in out.error
    assert r.run("s", "k", "v", lambda: {"ok": True}).status == "done"


def test_recover_interrupted(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    conn.execute("INSERT INTO jobs(stage, job_key, recipe_version, status, pid) VALUES ('s','k','v','running',?)",
                 (p.pid,))
    r = JobRunner(conn)
    assert r.recover_interrupted() == 1
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "interrupted"
    assert r.run("s", "k", "v", lambda: {}).status == "done"


def test_run_many_parallel(tmp_path):
    r = JobRunner(db.connect(tmp_path / "c.db"))
    items = [(str(i), (lambda i=i: {"i": i})) for i in range(5)]
    outs = r.run_many("s", "v", items, workers=2)
    assert sorted(o.outputs["i"] for o in outs) == [0, 1, 2, 3, 4]
    assert all(o.status == "skipped" for o in r.run_many("s", "v", items, workers=2))
    assert r.executed == 5 and r.skipped == 5


def test_live_other_pid_not_interrupted(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    p = subprocess.Popen(["sleep", "5"])
    try:
        conn.execute("INSERT INTO jobs(stage, job_key, recipe_version, status, pid) VALUES ('s','k','v','running',?)",
                     (p.pid,))
        assert JobRunner(conn).recover_interrupted() == 0
        assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "running"
    finally:
        p.terminate()
        p.wait()


def test_run_many_duplicate_keys(tmp_path):
    r = JobRunner(db.connect(tmp_path / "c.db"))
    with pytest.raises(ValueError, match="duplicate"):
        r.run_many("s", "v", [("a", lambda: {}), ("a", lambda: {})], workers=2)


def test_run_many_failure_isolated(tmp_path):
    r = JobRunner(db.connect(tmp_path / "c.db"))

    def boom():
        raise ValueError("bad input")

    outs = {o.key: o for o in r.run_many("s", "v", [("a", lambda: {"a": 1}), ("b", boom), ("c", lambda: {})], workers=2)}
    assert outs["b"].status == "failed" and "bad input" in outs["b"].error and "Traceback" in outs["b"].error
    assert outs["a"].status == outs["c"].status == "done"
