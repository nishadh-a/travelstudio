import hashlib
import json
import os

import pytest
from pydantic import ValidationError

from travelstudio.vfx import manifest as M


def test_fileref_hashes(tmp_path):
    f = tmp_path / "a.bin"; f.write_bytes(b"hello vfx")
    r = M.FileRef.of(f, role="render")
    assert r.sha256 == hashlib.sha256(b"hello vfx").hexdigest() and r.bytes == 9 and r.role == "render"
    assert r.path == str(f.resolve())


def test_dirref_is_order_independent(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"; a.mkdir(); b.mkdir()
    for n in ("f0002.png", "f0001.png", "f0003.png"):
        (a / n).write_bytes(n.encode())
    for n in ("f0003.png", "f0001.png", "f0002.png"):
        (b / n).write_bytes(n.encode())
    os.utime(a / "f0001.png", (1, 1))
    ra, rb = M.DirRef.of(a), M.DirRef.of(b)
    assert ra.files == rb.files == 3 and ra.digest == rb.digest
    (b / "f0003.png").write_bytes(b"changed")
    assert M.DirRef.of(b).digest != ra.digest


def test_approval_roundtrip(tmp_path):
    f = tmp_path / "x.mov"; f.write_bytes(b"x")
    a = M.Approval(decision="approve_a", assets=[M.FileRef.of(f)], note="hero A")
    assert M.Approval.model_validate_json(a.model_dump_json()) == a


def test_approval_requires_assets_and_known_decision():
    with pytest.raises(ValidationError):
        M.Approval(decision="approve_a", assets=[])                 # approving nothing would let promote() pass trivially
    with pytest.raises(ValidationError):
        M.Approval(decision="looks_fine", assets=[M.FileRef(path="/x", sha256="0" * 64, bytes=1)])


def test_render_manifest_rejects_unknown_app():
    with pytest.raises(ValidationError):
        M.RenderManifest(app={"name": "maya", "version": "2026"})
    m = M.RenderManifest(app={"name": "blender", "version": "5.2.3", "device": "METAL:Apple M4 Max"})
    assert m.complete is False and m.schema_version == M.SCHEMA_VERSION


def test_experiment_record_defaults():
    e = M.ExperimentRecord(reel="reel04", experiment_id="t2_3_portal")
    assert e.status == "draft" and e.versions == [] and e.kind == "experiment"
    assert M.ExperimentRecord.model_validate_json(e.model_dump_json()) == e


def test_schema_export():
    assert "complete" in M.RenderManifest.model_json_schema()["properties"]


def test_repo_schema_goldens_match(tmp_path):
    for name, text in M.schema_texts().items():
        assert (M.REPO_SCHEMAS / f"{name}.json").read_text() == text, f"regenerate schemas/{name}.json"
    M.export_schemas(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Approval.json", "ExperimentRecord.json",
                                                         "RenderManifest.json"]
    assert json.loads((tmp_path / "Approval.json").read_text())["properties"]["kind"]["const"] == "approval"
