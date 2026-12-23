import json
import os

import pytest

from travelstudio.vfx import protect as P


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    return tmp_path


def _unfreeze(d):
    for x in [d, *d.rglob("*")]:
        os.chmod(x, 0o755 if x.is_dir() else 0o644)


def test_is_protected_inside_and_outside(root):
    d = root / "final"; d.mkdir(); (d / "a.mov").write_bytes(b"x")
    P.add_path(d, "frozen_final")
    assert P.is_protected(d / "a.mov")
    assert P.is_protected(d / "new_file_that_does_not_exist.mp4")   # writes INTO a protected dir are protected
    assert P.is_protected(d / "new_sub" / "deeper" / "x.mp4")        # nested, not yet existing
    assert P.is_protected(root / "elsewhere" / ".." / "final" / "a.mov")  # '..' normalised
    assert not P.is_protected(root / "elsewhere.mov")
    assert not P.is_protected(root / "final_sibling" / "x")          # prefix trap: /final vs /final_sibling


def test_resolve_project_protected(root):
    assert not P.resolve_project_protected("Final_B")
    d = P.load()
    d["resolve_projects"].append("Final_B")
    P._save(d)
    assert P.resolve_project_protected("Final_B")
    assert not P.resolve_project_protected("VFX_scratch_e1")


def test_add_path_rejects_unknown_reason(root):
    with pytest.raises(ValueError):
        P.add_path(root, "because")


def test_freeze_and_check(root):
    d = root / "pkg"; d.mkdir(); (d / "f.txt").write_text("hello")
    rep = P.freeze(d, "frozen_final")
    assert rep["files"] == 1 and (d / "SHA256SUMS").exists()
    assert not os.access(d / "f.txt", os.W_OK)
    assert not os.access(d, os.W_OK)
    assert P.is_protected(d / "f.txt")
    assert P.check_frozen(d)["ok"] is True
    os.chmod(d, 0o755); os.chmod(d / "f.txt", 0o644); (d / "f.txt").write_text("tampered")
    res = P.check_frozen(d)
    assert res["ok"] is False and res["mismatched"] == ["f.txt"]
    _unfreeze(d)


def test_check_frozen_reports_missing_and_extra(root):
    d = root / "pkg2"; (d / "sub").mkdir(parents=True)
    (d / "a.txt").write_text("a"); (d / "sub" / "b.txt").write_text("b")
    P.freeze(d, "frozen_final")
    _unfreeze(d)
    (d / "sub" / "b.txt").unlink(); (d / "new.txt").write_text("n")
    res = P.check_frozen(d)
    assert res["ok"] is False and res["missing"] == ["sub/b.txt"] and res["extra"] == ["new.txt"]


def test_registry_survives_reload(root):
    d = root / "z"; d.mkdir()
    P.add_path(d, "originals")
    P.add_path(d, "originals")   # idempotent
    data = json.loads((P.registry_path()).read_text())
    assert data["schema_version"] == 1 and data["paths"][0]["reason"] == "originals"
    assert len(data["paths"]) == 1
    assert data["resolve_projects"] == []


def test_unsupported_schema_version_refused(root):
    P.registry_path().write_text(json.dumps({"schema_version": 2, "paths": []}))
    with pytest.raises(ValueError):
        P.load()


def test_check_frozen_accepts_dot_slash_sums(root):
    """Real FINAL packages were checksummed with `find . | shasum`, which writes ./path lines."""
    import hashlib
    d = root / "pkg2"; (d / "sub").mkdir(parents=True); (d / "sub" / "f.txt").write_text("hi")
    h = hashlib.sha256(b"hi").hexdigest()
    (d / "SHA256SUMS").write_text(f"{h}  ./sub/f.txt\n")
    res = P.check_frozen(d)
    assert res["ok"] is True, res


# --- review findings 2 and 8 ------------------------------------------------------------------------------------
def test_is_protected_is_case_insensitive(root):
    d = root / "Proj" / "FINAL"; d.mkdir(parents=True)
    P.add_path(d, "frozen_final")
    assert P.is_protected(root / "proj" / "final" / "a.mov")
    assert P.is_protected(root / "PROJ" / "Final")
    assert not P.is_protected(root / "proj" / "final_sibling")


def test_is_protected_nfc_vs_nfd(root):
    import unicodedata
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", nfc)
    P.add_path(root / nfc / "FINAL", "frozen_final")
    assert P.is_protected(root / nfd / "FINAL" / "x")
    P.add_path(root / nfd / "final", "frozen_final")          # the same dir in another spelling is not re-added
    assert len(P.load()["paths"]) == 1


def test_contains_protected_detects_ancestors(root):
    d = root / "a" / "b" / "FINAL"
    P.add_path(d, "frozen_final")
    assert P.contains_protected(root / "a")
    assert P.contains_protected(root / "A" / "B")
    assert P.contains_protected(d)
    assert not P.contains_protected(root / "a" / "c")
    assert not P.contains_protected(d / "inner")              # inside is is_protected, not an ancestor


def test_add_path_concurrent_writers_lose_nothing(root, monkeypatch):
    import threading
    import time as _t
    real_load = P.load

    def slow_load():
        d = real_load()
        _t.sleep(0.02)                                        # widen the read-modify-write window
        return d
    monkeypatch.setattr(P, "load", slow_load)
    ts = [threading.Thread(target=P.add_path, args=(root / f"d{i}", "approved")) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(real_load()["paths"]) == 8


def test_save_uses_a_unique_temp_name(root, monkeypatch):
    srcs = []
    real = os.replace
    monkeypatch.setattr(P.os, "replace", lambda a, b: (srcs.append(str(a)), real(a, b)))
    P.add_path(root / "x", "approved")
    P.add_path(root / "y", "approved")
    assert len(srcs) == 2 and srcs[0] != srcs[1]
    assert not list(P.registry_path().parent.glob("*.tmp*"))
