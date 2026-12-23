import shutil

from typer.testing import CliRunner

from travelstudio.cli.main import app

runner = CliRunner()


def test_project_create_and_ingest(tmp_path, media, monkeypatch):
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    inp = tmp_path / "in"
    shutil.copytree(media["_dir"], inp)
    r = runner.invoke(app, ["project", "create", "--name", "CLI Test", "--slug", "cli-test", "--input", str(inp)])
    assert r.exit_code == 0, r.output
    cfg_path = tmp_path / "projects" / "cli-test" / "project.yaml"
    cfg_path.write_text(cfg_path.read_text() + "scan_settle_seconds: 0\n")   # fixture files are brand new
    r = runner.invoke(app, ["ingest", "--project", "cli-test"])
    assert r.exit_code == 0, r.output
    assert "assets" in r.output and "contact sheet" in r.output


def test_doctor_json():
    r = runner.invoke(app, ["doctor", "--json"])
    assert r.exit_code == 0 and '"area"' in r.output


def test_ingest_unknown_project_exits_1(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    for ref in ("does-not-exist", "Bad Slug!", str(tmp_path / "nowhere")):
        r = runner.invoke(app, ["ingest", "--project", ref])
        assert r.exit_code == 1, (ref, r.output)
        assert "Traceback" not in r.output
        assert r.exception is None or isinstance(r.exception, SystemExit)


def test_project_create_errors_exit_1(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    inp = tmp_path / "in"
    inp.mkdir()
    base = ["project", "create", "--name", "X"]
    assert runner.invoke(app, base + ["--slug", "dup-one", "--input", str(inp)]).exit_code == 0
    for args in (["--slug", "dup-one", "--input", str(inp)],
                 ["--slug", "Bad Slug!", "--input", str(inp)],
                 ["--slug", "ok-slug", "--input", str(tmp_path / "missing")]):
        r = runner.invoke(app, base + args)
        assert r.exit_code == 1, (args, r.output)
        assert "error:" in r.output and "Traceback" not in r.output
        assert r.exception is None or isinstance(r.exception, SystemExit)


def test_ingest_failed_jobs_exit_2(tmp_path, monkeypatch):
    from travelstudio.ingest import pipeline
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setattr(pipeline, "ingest", lambda root, log=None: pipeline.IngestReport(jobs_failed=1, errors=["boom"]))
    r = runner.invoke(app, ["ingest", "--project", "some-proj"])
    assert r.exit_code == 2, r.output
    assert "contact sheet" in r.output


def test_audit_view_records_inspections(tmp_path, monkeypatch):
    from travelstudio.catalog import db
    from travelstudio.core.project import ProjectPaths
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    inp = tmp_path / "in"
    inp.mkdir()
    r = runner.invoke(app, ["project", "create", "--name", "Audit", "--slug", "audit", "--input", str(inp)])
    assert r.exit_code == 0, r.output
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"a")
    b.write_bytes(b"bb")
    r = runner.invoke(app, ["audit-view", "--project", "audit", "--provider", "anthropic",
                            "--purpose", "review thumbnails", str(a), str(b)])
    assert r.exit_code == 0, r.output
    rows = db.audits(db.connect(ProjectPaths(tmp_path / "projects" / "audit").db))
    assert len(rows) == 2 and all(row["provider"] == "anthropic" for row in rows)


def test_audit_view_missing_file_exits_1_records_nothing(tmp_path, monkeypatch):
    from travelstudio.catalog import db
    from travelstudio.core.project import ProjectPaths
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    inp = tmp_path / "in"
    inp.mkdir()
    assert runner.invoke(app, ["project", "create", "--name", "Audit", "--slug", "audit", "--input", str(inp)]).exit_code == 0
    a = tmp_path / "a.jpg"
    a.write_bytes(b"a")
    r = runner.invoke(app, ["audit-view", "--project", "audit", "--provider", "anthropic", "--purpose", "x",
                            str(a), str(tmp_path / "missing.jpg")])
    assert r.exit_code == 1 and "missing.jpg" in r.output
    assert db.audits(db.connect(ProjectPaths(tmp_path / "projects" / "audit").db)) == []



