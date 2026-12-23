import json
import os
import shutil

import pytest

from travelstudio.vfx import protect as P
from travelstudio.vfx import workspace as W
from travelstudio.vfx.manifest import AppInfo, Approval, ExperimentRecord, FileRef, RenderManifest


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    yield tmp_path
    for x in [tmp_path, *tmp_path.rglob("*")]:          # promoted dirs are read-only
        if not x.is_symlink():
            os.chmod(x, 0o755 if x.is_dir() else 0o644)


def _manifest(complete=True):
    return RenderManifest(app=AppInfo(name="blender", version="5.2.3", device="METAL:Apple M4 Max"), complete=complete)


def _rendered_version(exp):
    v = W.new_version(exp)
    out = v / "renders" / "hero.mov"; out.write_bytes(b"hero v1")
    m = _manifest()
    m.outputs = [FileRef.of(out, role="render")]                         # promotion binds to the manifest's refs
    W.mark_complete(v, m)
    return v, out


def test_new_experiment_layout_and_record(root):
    exp = W.new_experiment("reel04", "t2_3_portal")
    assert exp == W.vfx_root() / "reel04" / "experiments" / "t2_3_portal"
    rec = ExperimentRecord.model_validate_json((exp / "experiment.json").read_text())
    assert rec.reel == "reel04" and rec.experiment_id == "t2_3_portal"
    assert (exp / "superseded").is_dir() and (exp / "approved").is_dir()
    (exp / "experiment.json").write_text(rec.model_copy(update={"method": "kept"}).model_dump_json())
    assert W.new_experiment("reel04", "t2_3_portal") == exp                 # idempotent, never overwrites the record
    assert json.loads((exp / "experiment.json").read_text())["method"] == "kept"


@pytest.mark.parametrize("bad", ["..", "../x", "a/b", "", ".hidden", "a b"])
def test_new_experiment_rejects_unsafe_names(root, bad):
    with pytest.raises(ValueError):
        W.new_experiment(bad, "ok")
    with pytest.raises(ValueError):
        W.new_experiment("reel04", bad)


def test_new_version_increments_without_collision(root):
    exp = W.new_experiment("reel04", "e1")
    v1, v2 = W.new_version(exp), W.new_version(exp)
    assert (v1.name, v2.name) == ("v001", "v002")
    assert (v1 / ".partial").exists()
    assert all((v1 / s).is_dir() for s in ("projects", "renders", "review", "manifest"))
    shutil.rmtree(v1)
    assert W.new_version(exp).name == "v003"
    shutil.rmtree(exp / "v003"); shutil.rmtree(exp / "v002")
    assert W.new_version(exp).name == "v004"                                # the record remembers v002/v003 too
    assert ExperimentRecord.model_validate_json((exp / "experiment.json").read_text()).versions[-1] == "v004"


def test_mark_complete_requires_complete_manifest(root):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    with pytest.raises(ValueError):
        W.mark_complete(v, _manifest(complete=False))
    assert (v / ".partial").exists()
    W.mark_complete(v, _manifest())
    assert not (v / ".partial").exists()
    assert RenderManifest.model_validate_json((v / "manifest" / "render.json").read_text()).complete


def test_safe_output_moves_existing_aside(root):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    out = v / "renders" / "hero.mov"; out.write_bytes(b"first take")
    assert W.safe_output(out) == out and not out.exists()
    moved = list((exp / "superseded").iterdir())
    assert len(moved) == 1 and moved[0].read_bytes() == b"first take"
    assert moved[0].name.startswith("hero.") and moved[0].suffix == ".mov"
    out.write_bytes(b"second take")
    W.safe_output(out)                                                     # a second move never clobbers the first
    assert sorted(p.read_bytes() for p in (exp / "superseded").iterdir()) == [b"first take", b"second take"]
    fresh = v / "renders" / "new.mov"
    assert W.safe_output(fresh) == fresh                                   # a free path is returned untouched


def test_safe_output_refuses_protected(root):
    d = root / "final"; d.mkdir(); (d / "a.mov").write_bytes(b"x")
    P.add_path(d, "frozen_final")
    with pytest.raises(PermissionError):
        W.safe_output(d / "a.mov")
    with pytest.raises(PermissionError):
        W.safe_output(d / "not_yet.mov")
    assert (d / "a.mov").read_bytes() == b"x"


def test_safe_output_outside_an_experiment_refuses(root):
    f = root / "loose.mov"; f.write_bytes(b"x")
    with pytest.raises(ValueError):
        W.safe_output(f)
    assert f.read_bytes() == b"x"


def test_promote_refuses_partial(root):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    out = v / "renders" / "hero.mov"; out.write_bytes(b"x")
    with pytest.raises(W.PromotionError, match="partial"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))


def test_promote_refuses_incomplete_manifest(root):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    out = v / "renders" / "hero.mov"; out.write_bytes(b"x")
    (v / ".partial").unlink()                                              # someone removed the marker by hand
    (v / "manifest" / "render.json").write_text(_manifest(complete=False).model_dump_json())
    with pytest.raises(W.PromotionError, match="complete"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))


def test_promote_refuses_changed_asset(root):
    exp = W.new_experiment("reel04", "e1")
    v, out = _rendered_version(exp)
    ap = Approval(decision="approve_a", assets=[FileRef.of(out)])
    out.write_bytes(b"re-rendered after approval")
    with pytest.raises(W.PromotionError, match="mismatch"):
        W.promote(v, ap)
    assert not any((exp / "approved").iterdir())


def test_promote_refuses_asset_outside_version(root):
    exp = W.new_experiment("reel04", "e1")
    v, _ = _rendered_version(exp)
    other = root / "elsewhere.mov"; other.write_bytes(b"x")
    with pytest.raises(W.PromotionError, match="outside"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(other)]))


def test_promote_success_and_rollback(root):
    exp = W.new_experiment("reel04", "e1")
    v1, out1 = _rendered_version(exp)
    a1 = W.promote(v1, Approval(decision="approve_a", assets=[FileRef.of(out1)]))
    assert a1 == exp / "approved" / "1"
    assert not os.access(a1 / "renders" / "hero.mov", os.W_OK) and not os.access(a1, os.W_OK)
    assert (a1 / "renders" / "hero.mov").read_bytes() == b"hero v1"
    assert P.is_protected(a1) and P.check_frozen(a1)["ok"]
    assert Approval.model_validate_json((a1 / "approval.json").read_text()).decision == "approve_a"
    cur = json.loads((exp / "approved" / "CURRENT.json").read_text())
    assert cur["n"] == 1 and cur["path"] == str(a1)

    v2, out2 = _rendered_version(exp)
    a2 = W.promote(v2, Approval(decision="approve_b", assets=[FileRef.of(out2)]))
    assert a2.name == "2" and json.loads((exp / "approved" / "CURRENT.json").read_text())["n"] == 2

    W.rollback(exp, 1)
    assert json.loads((exp / "approved" / "CURRENT.json").read_text())["n"] == 1
    assert a2.is_dir() and (a2 / "renders" / "hero.mov").exists()          # nothing deleted
    hist = [json.loads(l) for l in (exp / "approved" / "HISTORY.jsonl").read_text().splitlines()]
    assert [(h["op"], h["n"]) for h in hist] == [("promote", 1), ("promote", 2), ("rollback", 1)]
    rec = ExperimentRecord.model_validate_json((exp / "experiment.json").read_text())
    assert rec.status == "approved" and [h.decision for h in rec.human] == ["approve_a", "approve_b"]
    with pytest.raises(W.PromotionError):
        W.rollback(exp, 7)


def test_rollback_refuses_tampered_package(root):
    exp = W.new_experiment("reel04", "e1")
    v1, out1 = _rendered_version(exp)
    a1 = W.promote(v1, Approval(decision="approve_a", assets=[FileRef.of(out1)]))
    os.chmod(a1, 0o755); os.chmod(a1 / "renders", 0o755); os.chmod(a1 / "renders" / "hero.mov", 0o644)
    (a1 / "renders" / "hero.mov").write_bytes(b"tampered")
    with pytest.raises(W.PromotionError, match="frozen"):
        W.rollback(exp, 1)


# --- review findings 3, 10, 6 -----------------------------------------------------------------------------------
def test_safe_output_refuses_ancestor_of_a_frozen_approval(root):
    exp = W.new_experiment("reel04", "e1")
    v, out = _rendered_version(exp)
    a1 = W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    with pytest.raises(PermissionError):
        W.safe_output(exp / "approved")
    with pytest.raises(PermissionError):
        W.safe_output(exp)
    assert a1.is_dir() and P.check_frozen(a1)["ok"]


def test_safe_output_refuses_ancestor_of_any_registered_path(root):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    keep = v / "renders" / "plates" / "keep"; keep.mkdir(parents=True)
    P.add_path(keep, "approved_dependency")
    with pytest.raises(PermissionError):
        W.safe_output(v / "renders" / "plates")
    with pytest.raises(PermissionError):
        W.safe_output(v / "RENDERS" / "Plates")                        # case variant (APFS)
    assert keep.is_dir()


@pytest.mark.parametrize("rel", ["experiment.json", "approved", "approved/CURRENT.json", "approved/HISTORY.jsonl",
                                 "superseded", "superseded/old.mov", "v001/manifest", "v001/manifest/render.json",
                                 "v001", "."])
def test_safe_output_refuses_experiment_control_paths(root, rel):
    exp = W.new_experiment("reel04", "e1")
    v, _ = _rendered_version(exp)
    (exp / "approved" / "CURRENT.json").write_text("{}")
    (exp / "approved" / "HISTORY.jsonl").write_text("")
    (exp / "superseded" / "old.mov").write_bytes(b"o")
    target = exp / rel
    with pytest.raises(PermissionError):
        W.safe_output(target)
    assert target.exists()


def _racer(monkeypatch, name, make):
    """Patch os.<name> so that, on its first call, an intruder appears at the destination first."""
    import os as _os
    real = getattr(_os, name)
    state = {"done": False}

    def wrapped(src, dst, *a, **kw):
        if not state["done"]:
            state["done"] = True
            make(dst)
        return real(src, dst, *a, **kw)
    monkeypatch.setattr(W.os, name, wrapped)


def test_safe_output_file_never_clobbers_a_racing_destination(root, monkeypatch):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    out = v / "renders" / "hero.mov"; out.write_bytes(b"mine")
    intr = lambda dst: open(dst, "wb").write(b"intruder")  # noqa: E731
    _racer(monkeypatch, "rename", intr)
    _racer(monkeypatch, "link", intr)
    assert W.safe_output(out) == out and not out.exists()
    got = sorted(p.read_bytes() for p in (exp / "superseded").iterdir())
    assert got == [b"intruder", b"mine"]


def test_safe_output_dir_never_clobbers_a_racing_destination(root, monkeypatch):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    d = v / "renders" / "seq"; d.mkdir(); (d / "0001.png").write_bytes(b"mine")

    def intr(dst):
        os.makedirs(dst, exist_ok=True)
        (Path(dst) / "intruder.png").write_bytes(b"intruder")
    from pathlib import Path
    _racer(monkeypatch, "rename", intr)
    assert W.safe_output(d) == d and not d.exists()
    moved = sorted(p.relative_to(exp / "superseded").as_posix() for p in (exp / "superseded").rglob("*.png"))
    assert len(moved) == 2 and any(m.endswith("/intruder.png") for m in moved)
    assert any(m.endswith("/0001.png") for m in moved)


def test_promote_reverifies_every_manifest_ref_inside_the_version(root):
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    out = v / "renders" / "hero.mov"; out.write_bytes(b"hero")
    proj = v / "projects" / "scene.blend"; proj.write_bytes(b"blend v1")
    m = _manifest()
    m.outputs = [FileRef.of(out, role="render")]
    m.project = FileRef.of(proj, role="project")
    W.mark_complete(v, m)
    proj.write_bytes(b"blend edited after the render")              # NOT an approved asset, but in the manifest
    with pytest.raises(W.PromotionError, match="scene.blend"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    assert not any((exp / "approved").iterdir())


def test_promote_reverifies_sequences(root):
    from travelstudio.vfx.manifest import DirRef
    exp = W.new_experiment("reel04", "e1")
    v = W.new_version(exp)
    seq = v / "renders" / "air"; seq.mkdir()
    for i in range(3):
        (seq / f"{i:04d}.png").write_bytes(b"f%d" % i)
    m = _manifest()
    m.sequences = [DirRef.of(seq)]
    W.mark_complete(v, m)
    ap = Approval(decision="approve_a", assets=[DirRef.of(seq)])     # a DirRef can be approved
    (seq / "0001.png").write_bytes(b"changed")
    with pytest.raises(W.PromotionError, match="air"):
        W.promote(v, ap)
    (seq / "0001.png").write_bytes(b"f1")
    a = W.promote(v, ap)
    assert (a / "renders" / "air" / "0002.png").read_bytes() == b"f2"


def test_promote_requires_approved_assets_to_be_in_the_manifest(root):
    exp = W.new_experiment("reel04", "e1")
    v, out = _rendered_version(exp)
    extra = v / "renders" / "other.mov"; extra.write_bytes(b"not rendered by the manifest")
    with pytest.raises(W.PromotionError, match="not in the manifest"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(extra)]))


def test_approval_schema_accepts_dirref():
    from travelstudio.vfx.manifest import DirRef
    ap = Approval(decision="approve_a", assets=[DirRef(path="/x", files=2, digest="d")])
    back = Approval.model_validate_json(ap.model_dump_json())
    assert isinstance(back.assets[0], DirRef)
    assert isinstance(Approval.model_validate_json(Approval(decision="approve_a", assets=[
        FileRef(path="/y", sha256="s", bytes=1)]).model_dump_json()).assets[0], FileRef)
