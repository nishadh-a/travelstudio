"""E2-C read-only inspection commands: vfx scene show / verify / size (never write, never delete)."""
import json
import os
import time

from typer.testing import CliRunner

from travelstudio.cli.vfx import vfx_app
from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import producers as P
from travelstudio.vfx.scene.artifacts import SceneCache

from .conftest import make_video


def _tree(root):
    return sorted((str(p.relative_to(root)), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file())


def test_show_verify_size_are_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    v = make_video(tmp_path / "c.mp4", n=12, pan=1.0)
    art, _ = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320))
    cache = SceneCache(); before = _tree(cache.root)
    r = CliRunner().invoke(vfx_app, ["scene", "show", art.key[:10]])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["verify"]["ok"] and out["manifest"]["key"] == art.key and "drifted" in out["camera_now"]
    r = CliRunner().invoke(vfx_app, ["scene", "verify"])
    assert r.exit_code == 0 and json.loads(r.output)["ok"] == 1
    r = CliRunner().invoke(vfx_app, ["scene", "size"])
    assert r.exit_code == 0 and json.loads(r.output)["kinds"]["camera"]["entries"] == 1
    assert _tree(cache.root) == before                                   # nothing written, moved or deleted
    d = cache.entry_dir("camera", art.key); os.chmod(d / "report.json", 0o644); (d / "report.json").write_text("{}")
    r = CliRunner().invoke(vfx_app, ["scene", "verify", art.key[:10]])
    assert r.exit_code == 1 and "corrupted" in r.output and d.exists()   # reported, NOT quarantined
    r = CliRunner().invoke(vfx_app, ["scene", "show", "zzzz"])
    assert r.exit_code == 1 and "0 cache entries" in r.output


def test_retention_plan_is_a_read_only_dry_run(tmp_path, monkeypatch):
    import json as _j
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    v = make_video(tmp_path / "c.mp4", n=12, pan=1.0)
    a1, _ = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320))
    a2, _ = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320, fb_max=0.5))     # same analyzer name: a newer version
    cache = SceneCache()
    legacy = cache.root / "camera" / "ab" / ("ab" + "0" * 62); legacy.mkdir(parents=True)
    (legacy / "artifact.json").write_text(_j.dumps({"schema": "scene_artifact@1"}))
    (cache.root / "PINS.json").write_text(_j.dumps({a1.key: "approved Reel X dependency"}))
    before = _tree(cache.root)
    plan = cache.retention_plan(now=time.time() + 200 * 86400)
    cls = {i["key"]: i["class"] for i in plan["items"] if "key" in i}
    assert cls[a1.key] == "protected" and cls[legacy.name] == "legacy"
    assert cls[a2.key] in ("reproducible", "failed_or_superseded")
    assert not any(i["would_be_eligible"] for i in plan["items"] if i["class"] in ("protected", "legacy"))
    assert plan["dry_run"] and plan["deletes"] == 0 and _tree(cache.root) == before
    r = CliRunner().invoke(vfx_app, ["scene", "retention-plan"])
    assert r.exit_code == 0 and json.loads(r.output)["deletes"] == 0 and _tree(cache.root) == before


def test_retention_semantics_pins_first_cap_and_locks(tmp_path, monkeypatch):
    import fcntl, json as _j
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    v = make_video(tmp_path / "c.mp4", n=12, pan=1.0)
    a1, _ = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320))
    cache = SceneCache()
    d = cache.entry_dir("camera", a1.key); os.chmod(d / "report.json", 0o644); (d / "report.json").write_text("{}")   # broken
    (cache.root / "PINS.json").write_text(_j.dumps({a1.key: "approved dependency"}))
    plan = cache.retention_plan(now=time.time() + 400 * 86400)
    it = next(i for i in plan["items"] if i.get("key") == a1.key)
    assert it["class"] == "protected" and it["valid"] is False and not it["would_be_eligible"]      # pin wins over "invalid"
    (cache.root / "PINS.json").unlink()
    a2, _ = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320, fb_max=0.4))
    plan = cache.retention_plan(now=time.time() + 400 * 86400)                                      # tiny cache: under the cap
    assert not any(i["would_be_eligible"] for i in plan["items"] if i["class"] == "reproducible") and not plan["over_soft_cap"]
    monkeypatch.setitem(SceneCache.RETENTION_PROPOSAL, "reproducible_soft_cap_gb", 0)
    plan = cache.retention_plan(now=time.time() + 400 * 86400)
    assert plan["over_soft_cap"] and any(i["would_be_eligible"] for i in plan["items"] if i["class"] == "reproducible")
    key = "e" * 64; tmpd = cache.root / f".tmp-{key}-abcd1234"; tmpd.mkdir(); (tmpd / "x").write_text("x")
    (cache.root / ".locks").mkdir(exist_ok=True); lf = open(cache.root / ".locks" / f"{key}.lock", "w"); fcntl.flock(lf, fcntl.LOCK_EX)
    try:
        plan = cache.retention_plan(now=time.time() + 2 * 86400)
        t = next(i for i in plan["items"] if i["entry"] == str(tmpd))
        assert t["locked"] is True and t["would_be_eligible"] is False                               # a running job's tmp
    finally:
        fcntl.flock(lf, fcntl.LOCK_UN); lf.close()
    assert next(i for i in cache.retention_plan(now=time.time() + 2 * 86400)["items"] if i["entry"] == str(tmpd))["would_be_eligible"]


def test_retention_never_offers_a_live_jobs_snapshot(tmp_path, monkeypatch):
    from travelstudio.vfx.scene import artifacts as A2, source as S2
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    v = make_video(tmp_path / "c.mp4", n=12, pan=1.0)
    cache = SceneCache(); src = S2.probe(v, catalog=None); seen = {}

    def produce(tmp, snap):                          # while the job runs, the planner must see the snapshot as locked
        plan = cache.retention_plan(now=time.time() + 3 * 86400)
        seen["snap"] = [i for i in plan["items"] if "/.snapshots/" in i["entry"]]
        (tmp / "run.json").write_text("{}"); (tmp / "masks").mkdir()
        for i in range(10): (tmp / "masks" / f"f_{i}.png").write_text(str(i))
        return {"outputs": [("masks", "masks", "png"), ("run.json", "runner_log", "json")], "performance": {"runtime_s": 0}}
    cache.get_or_create("mask", src, S2.validate_range(src, 0, 10), A2.AnalyzerRef(name="d", version="1"), produce)
    assert seen["snap"] and all(i["locked"] and not i["would_be_eligible"] for i in seen["snap"])
    assert cache.stale_snapshots() == []
