import shutil

from travelstudio.catalog import db
from travelstudio.core.config import ExcludeRule
from travelstudio.core.models import AssetKind, AssetStatus
from travelstudio.core.project import ProjectPaths, create_project, load_config, save_config
from travelstudio.ingest.pipeline import ingest, resolve_proxy_path


def _project(tmp_path, media, name="p1"):
    inp = tmp_path / f"in_{name}"
    shutil.copytree(media["_dir"], inp)
    root = create_project(name=name, slug=name, inputs=[inp], projects_root=tmp_path / "projects")
    cfg = load_config(ProjectPaths(root).config)
    cfg.scan_settle_seconds = 0   # fixture files were written moments ago
    save_config(ProjectPaths(root).config, cfg)
    return root, inp


def test_ingest_end_to_end_and_idempotent(tmp_path, media):
    root, inp = _project(tmp_path, media)
    rep = ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    assets = {a.paths[0].split("/")[-1]: a for a in db.all_assets(conn)}
    assert assets["DJI_20000101000000_0300_D.MP4"].status is AssetStatus.ERROR
    assert assets["DJI_20250313110519_0137_D.LRF"].kind is AssetKind.SIDECAR
    dji = assets["DJI_20250313110519_0137_D.MP4"]
    assert db.get_proxy(conn, dji.asset_id).method == "lrf_reuse"
    assert db.get_proxy(conn, assets["DJI_20250313110600_0138_D.MP4"].asset_id).method == "generated"
    iph = db.get_proxy(conn, assets["IMG_0001.MOV"].asset_id)
    assert iph.method == "generated" and iph.transform == "hlg2sdr@1"
    assert db.thumbnails_for(conn, dji.asset_id).keys() == {"start", "mid", "end"}
    assert (ProjectPaths(root).reviews / "contact_sheet.html").exists()
    assert (ProjectPaths(root).manifests / "ingest_report.json").exists()
    assert rep.jobs_failed == 0 and any("no decodable video stream" in e for e in rep.errors)

    again = ingest(root)                                   # A2-style: nothing re-done
    assert again.jobs_executed == 0 and again.new_assets == 0


def test_exclusion_skips_proxy(tmp_path, media):
    root, _ = _project(tmp_path, media, "p2")
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.exclude.append(ExcludeRule(name_glob="081A*", reason="test exclusion"))
    save_config(paths.config, cfg)
    ingest(root)
    conn = db.connect(paths.db)
    canon = next(a for a in db.all_assets(conn) if a.paths[0].endswith("081A0001.MP4"))
    assert canon.status is AssetStatus.EXCLUDED and db.get_proxy(conn, canon.asset_id) is None


def test_relink_after_move(tmp_path, media):
    root, inp = _project(tmp_path, media, "p3")
    ingest(root)
    moved = inp.with_name("moved")
    inp.rename(moved)
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.inputs = [str(moved)]
    save_config(paths.config, cfg)
    rep = ingest(root)
    assert rep.relinked > 0 and rep.jobs_executed == 0 and rep.new_assets == 0
    conn = db.connect(paths.db)
    dji = next(a for a in db.all_assets(conn) if a.paths[0].endswith("0137_D.MP4"))
    assert dji.paths[0].startswith(str(moved)) and dji.status is AssetStatus.OK
    assert resolve_proxy_path(conn, db.get_proxy(conn, dji.asset_id)).exists()


def test_offline_when_source_missing(tmp_path, media):
    root, inp = _project(tmp_path, media, "p4")
    ingest(root)
    shutil.rmtree(inp)
    inp.mkdir()
    rep = ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    assert rep.offline > 0
    assert all(a.status in (AssetStatus.OFFLINE, AssetStatus.ERROR) for a in db.all_assets(conn))


def test_ingest_refuses_when_lock_held(tmp_path, media):
    import subprocess
    import sys
    import time

    import pytest

    root, _ = _project(tmp_path, media, "p5")
    lock = root / "catalog" / ".lock"
    code = ("import fcntl,sys,time;fh=open(sys.argv[1],'a+');fcntl.flock(fh.fileno(),fcntl.LOCK_EX);"
            "print('held',flush=True);time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        with pytest.raises(RuntimeError):
            ingest(root)
    finally:
        proc.kill()
        proc.wait()


def test_hash_failure_isolated(tmp_path, media, monkeypatch):
    from travelstudio.ingest import pipeline
    root, _ = _project(tmp_path, media, "p6")
    real = pipeline.sha256_file

    def flaky(p, *a, **k):
        if p.name == "IMG_0002.JPG":
            raise OSError("disk read error")
        return real(p, *a, **k)

    monkeypatch.setattr(pipeline, "sha256_file", flaky)
    rep = ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    names = {a.paths[0].split("/")[-1] for a in db.all_assets(conn)}
    assert "IMG_0002.JPG" not in names and "IMG_0001.MOV" in names
    assert any(e.stage == "hash" and "disk read error" in e.message for e in db.errors(conn))
    assert any(e.startswith("hash:") for e in rep.errors)


def test_exiftool_batch_failure_retries_per_file(tmp_path, media, monkeypatch):
    from travelstudio.ingest import pipeline
    root, _ = _project(tmp_path, media, "p7")
    real = pipeline.run_exiftool_batch
    calls = []

    def flaky(paths, exiftool, *a, **k):
        calls.append(len(paths))
        if len(paths) > 1 or paths[0].name == "IMG_0002.JPG":
            raise pipeline.ToolError("boom")
        return real(paths, exiftool, *a, **k)

    monkeypatch.setattr(pipeline, "run_exiftool_batch", flaky)
    rep = ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    names = {a.paths[0].split("/")[-1] for a in db.all_assets(conn)}
    assert "IMG_0002.JPG" in names and "IMG_0001.MOV" in names
    assert calls[0] > 1 and 1 in calls
    assert any(e.stage == "exiftool" and e.path.endswith("IMG_0002.JPG") for e in db.errors(conn))
    assert rep.jobs_failed == 0


def test_report_errors_are_per_run(tmp_path, media):
    root, _ = _project(tmp_path, media, "p8")
    first = ingest(root)
    assert first.errors and first.errors_total == len(first.errors)
    again = ingest(root)
    assert again.errors == [] and again.errors_total == first.errors_total


def test_relink_reports_zero_offline_assets(tmp_path, media):
    root, inp = _project(tmp_path, media, "p9")
    ingest(root)
    moved = inp.with_name("moved9")
    inp.rename(moved)
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.inputs = [str(moved)]
    save_config(paths.config, cfg)
    rep = ingest(root)
    assert rep.offline == 0 and rep.offline_paths > 0


def test_offline_ai_named_returns_excluded_without_proxy(tmp_path, media):
    root, inp = _project(tmp_path, media, "p10")
    from tests.conftest import make_clip
    make_clip(inp / "x_generated_video.mp4", size="640x360", rate="25", seconds=1)
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.include.append("x_generated*")
    save_config(paths.config, cfg)
    ingest(root)
    conn = db.connect(paths.db)
    ai = next(a for a in db.all_assets(conn) if a.paths[0].endswith("x_generated_video.mp4"))
    assert ai.status is AssetStatus.OK
    # go offline, drop the include override, then come back online
    f = inp / "x_generated_video.mp4"
    f.rename(inp.parent / "x_generated_video.mp4")
    ingest(root)
    conn = db.connect(paths.db)
    assert db.get_asset(conn, ai.asset_id).status is AssetStatus.OFFLINE
    cfg = load_config(paths.config)
    cfg.include = []
    save_config(paths.config, cfg)
    (inp.parent / "x_generated_video.mp4").rename(f)
    ingest(root)
    conn = db.connect(paths.db)
    assert db.get_asset(conn, ai.asset_id).status is AssetStatus.EXCLUDED


def test_ingest_rejects_overlap_in_hand_edited_config(tmp_path, media):
    import pytest
    root, inp = _project(tmp_path, media, "ov")
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.inputs = [str(root / "proxies")]
    save_config(paths.config, cfg)
    with pytest.raises(ValueError, match="overlap"):
        ingest(root)
    cfg.inputs = [str(tmp_path)]   # project root inside the input root
    save_config(paths.config, cfg)
    with pytest.raises(ValueError, match="overlap"):
        ingest(root)


def test_unsettled_file_keeps_state_not_offline(tmp_path, media):
    import os
    import time
    root, inp = _project(tmp_path, media, "us")
    old = time.time() - 3600
    for p in inp.rglob("*"):
        if p.is_file():
            os.utime(p, (old, old))   # independent of how recently the session fixture was built
    ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    n_assets = len(db.all_assets(conn))
    f = inp / "IMG_0002.JPG"
    now = time.time()
    os.utime(f, (now, now))
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.scan_settle_seconds = 60
    save_config(paths.config, cfg)
    rep = ingest(root)
    assert rep.unsettled == 1 and rep.offline_paths == 0 and rep.new_assets == 0
    assets = db.all_assets(conn)
    assert len(assets) == n_assets and not any(a.status is AssetStatus.OFFLINE for a in assets)
    cfg.scan_settle_seconds = 0
    save_config(paths.config, cfg)
    rep = ingest(root)
    assert rep.unsettled == 0 and rep.offline_paths == 0 and rep.new_assets == 0
    assert db.path_record(conn, str(f))["mtime_ns"] == f.stat().st_mtime_ns   # re-hashed/recorded normally


def test_stale_proxy_inputs_hash_reruns_only_that_job(tmp_path, media):
    root, _ = _project(tmp_path, media)
    ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    key = conn.execute("SELECT job_key FROM jobs WHERE stage='proxy' AND status='done' LIMIT 1").fetchone()[0]
    conn.execute("UPDATE jobs SET inputs_hash='stale' WHERE stage='proxy' AND job_key=?", (key,))
    rep = ingest(root)
    assert rep.jobs_executed == 1 and rep.jobs_failed == 0
    assert ingest(root).jobs_executed == 0
