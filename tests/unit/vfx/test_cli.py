"""`travelstudio vfx ...` (E1 T16): thin JSON-printing wrappers. Fakes only: no app, no network."""
import json
import os

import pytest
from typer.testing import CliRunner

from tests.conftest import make_clip
from travelstudio.cli.main import app
from travelstudio.vfx import compare as C
from travelstudio.vfx import doctor as D
from travelstudio.vfx import protect
from travelstudio.vfx import review as R

runner = CliRunner()


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    return tmp_path


def _json(res):
    return json.loads(res.stdout)


class P:
    def __init__(self, rc=1, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def test_vfx_doctor_fake_runner(root, monkeypatch):
    calls = []

    def fake_run(cmd, timeout):
        calls.append(cmd)
        return P(1)

    def no_resolve():
        raise RuntimeError("no resolve")
    monkeypatch.setattr(D, "default_run", fake_run)
    monkeypatch.setattr(D, "_resolve_connect", no_resolve)
    monkeypatch.setattr(D, "_ae_plist_version", lambda: "25.1")
    res = runner.invoke(app, ["vfx", "doctor"])
    assert res.exit_code == 0, res.output
    d = _json(res)
    assert set(d) >= {"blender", "aftereffects", "resolve", "ffmpeg", "hardware"}
    assert d["resolve"]["ok"] is False and calls


def test_protect_check_tampered_exits_1(root):
    d = root / "pkg"
    d.mkdir()
    (d / "f.txt").write_text("frozen")
    protect.freeze(d, "approved")
    ok = runner.invoke(app, ["vfx", "protect", "check", str(d)])
    assert ok.exit_code == 0 and _json(ok)["ok"] is True
    os.chmod(d, 0o755)
    os.chmod(d / "f.txt", 0o644)
    (d / "f.txt").write_text("tampered")
    bad = runner.invoke(app, ["vfx", "protect", "check", str(d)])
    assert bad.exit_code == 1 and _json(bad)["mismatched"] == ["f.txt"]
    lst = runner.invoke(app, ["vfx", "protect", "list"])
    assert lst.exit_code == 0 and any(e["path"] == str(d.resolve()) for e in _json(lst)["paths"])


def test_protect_add_and_bad_reason(root):
    p = root / "raw"
    p.mkdir()
    assert runner.invoke(app, ["vfx", "protect", "add", str(p), "--reason", "originals"]).exit_code == 0
    assert protect.is_protected(p / "x.mov")
    bad = runner.invoke(app, ["vfx", "protect", "add", str(p), "--reason", "nope"])
    assert bad.exit_code == 1 and "error" in _json(bad)


def test_compare_without_review_never_calls_review(root, monkeypatch):
    seen = {}

    def fake_run_compare(a, b, out, **kw):
        seen.update(kw)
        return {"review": None, "out": str(out)}

    def boom(*a, **k):
        raise AssertionError("review.call must not run without --review")
    monkeypatch.setattr(R, "call", boom)
    monkeypatch.setattr(C, "run_compare", fake_run_compare)
    res = runner.invoke(app, ["vfx", "compare", "a.mp4", "b.mp4", "--window", "0.5,1.0", "--out", str(root / "c")])
    assert res.exit_code == 0, res.output
    assert seen["review"] is False and seen["window"] == (0.5, 1.0)
    res2 = runner.invoke(app, ["vfx", "compare", "a.mp4", "b.mp4", "--window", "0.5,1.0", "--out", str(root / "d"),
                               "--review"])
    assert res2.exit_code == 0 and seen["review"] is True


def test_compare_real_without_review(root, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network")
    monkeypatch.setattr(R, "call", boom)
    monkeypatch.setattr("urllib.request.urlopen", boom)
    a = make_clip(root / "a.mp4", size="64x96", seconds=2)
    b = make_clip(root / "b.mp4", size="64x96", seconds=2)
    res = runner.invoke(app, ["vfx", "compare", str(a), str(b), "--window", "0.5,1.0", "--out", str(root / "c"),
                              "--height", "48", "--seed", "3"])
    assert res.exit_code == 0, res.output
    assert _json(res)["review"] is None and (root / "c" / "COMPARE.md").is_file()


def test_bad_window_exits_1(root):
    res = runner.invoke(app, ["vfx", "compare", "a", "b", "--window", "nope", "--out", str(root / "c")])
    assert res.exit_code == 1 and "error" in _json(res)


def test_review_spent(root):
    res = runner.invoke(app, ["vfx", "review", "spent"])
    assert res.exit_code == 0
    assert _json(res) == {"spent_usd": 0.0, "remaining_usd": 3.0, "budget_usd": 3.0, "ledger": str(R.ledger_path())}


def test_experiment_version_promote_rollback(root):
    from travelstudio.vfx.manifest import AppInfo, Approval, FileRef, RenderManifest
    from travelstudio.vfx import workspace as W
    res = runner.invoke(app, ["vfx", "experiment", "new", "e1_demo", "e1_water"])
    assert res.exit_code == 0, res.output
    exp = _json(res)["path"]
    v = runner.invoke(app, ["vfx", "version", "new", exp])
    assert v.exit_code == 0 and _json(v)["path"].endswith("v001")
    vdir = __import__("pathlib").Path(_json(v)["path"])
    out = vdir / "renders" / "r.mov"
    out.write_bytes(b"render")
    W.mark_complete(vdir, RenderManifest(app=AppInfo(name="ffmpeg", version="8"), outputs=[FileRef.of(out)],
                                         complete=True))
    appr = root / "approval.json"
    appr.write_text(Approval(decision="approve_a", assets=[FileRef.of(out)]).model_dump_json())
    pr = runner.invoke(app, ["vfx", "promote", str(vdir), "--approval", str(appr)])
    assert pr.exit_code == 0, pr.output
    rb = runner.invoke(app, ["vfx", "rollback", exp, "1"])
    assert rb.exit_code == 0 and _json(rb)["path"].endswith("approved/1")
    bad = runner.invoke(app, ["vfx", "rollback", exp, "7"])
    assert bad.exit_code == 1


def test_verify_exit_codes(root):
    pkg = root / "pkg"
    pkg.mkdir()
    (pkg / "README.md").write_text("x")
    (pkg / "package.json").write_text(json.dumps({"required": ["README.md"]}))
    ok = runner.invoke(app, ["vfx", "verify", str(pkg), "--out", str(root / "v1")])
    assert ok.exit_code == 0, ok.output
    assert _json(ok)["ok"] is True
    (pkg / "package.json").write_text(json.dumps({"required": ["missing.txt"]}))
    bad = runner.invoke(app, ["vfx", "verify", str(pkg), "--out", str(root / "v2")])
    assert bad.exit_code == 1 and _json(bad)["ok"] is False


def test_preflight_cli(root, monkeypatch):
    from travelstudio.vfx import preflight as PF
    got = {}

    def fake(brief, project_root, **kw):
        got.update(brief=brief, root=project_root, **kw)
        return {"shortlist": [], "pairs": []}
    monkeypatch.setattr(PF, "preflight", fake)
    proj = root / "proj"
    proj.mkdir()
    (proj / "project.yaml").write_text("name: x\nslug: x\n")
    res = runner.invoke(app, ["vfx", "preflight", "--brief", "waterfall to harbour", "--project", str(proj),
                              "--must-include", "ferry"])
    assert res.exit_code == 0, res.output
    assert got["brief"] == "waterfall to harbour" and got["must_include"] == ["ferry"]
