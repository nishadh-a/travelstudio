from travelstudio.catalog import db
from travelstudio.core.jobs import JobRunner, inputs_hash


def _runner(tmp_path):
    return JobRunner(db.connect(tmp_path / "c.db"))


def test_inputs_hash_is_stable_and_order_sensitive():
    assert inputs_hash("a", {"x": 1}) == inputs_hash("a", {"x": 1})
    assert inputs_hash("a", "b") != inputs_hash("b", "a")


def test_same_hash_skips_changed_hash_reruns(tmp_path):
    r = _runner(tmp_path)
    calls = []
    fn = lambda: calls.append(1) or {"v": len(calls)}
    assert r.run("s", "k", "1", fn, inputs_hash="h1").status == "done"
    assert r.run("s", "k", "1", fn, inputs_hash="h1").status == "skipped"
    assert r.run("s", "k", "1", fn, inputs_hash="h2").status == "done"
    assert len(calls) == 2


def test_legacy_row_without_hash_is_adopted_once(tmp_path):
    r = _runner(tmp_path)
    r.run("s", "k", "1", lambda: {"v": 1})                       # legacy: no hash recorded
    assert r.run("s", "k", "1", lambda: {"v": 2}, inputs_hash="h").status == "skipped"
    row = r.conn.execute("SELECT inputs_hash FROM jobs WHERE job_key='k'").fetchone()
    assert row["inputs_hash"] == "h"
    assert r.run("s", "k", "1", lambda: {"v": 3}, inputs_hash="h-new").status == "done"


def test_run_many_uses_per_key_hashes(tmp_path):
    r = _runner(tmp_path)
    items = [("a", lambda: {"x": 1}), ("b", lambda: {"x": 2})]
    r.run_many("s", "1", items, workers=2, inputs_hashes={"a": "1", "b": "1"})
    out = r.run_many("s", "1", items, workers=2, inputs_hashes={"a": "1", "b": "CHANGED"})
    status = {o.key: o.status for o in out}
    assert status == {"a": "skipped", "b": "done"}
