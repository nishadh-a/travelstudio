"""Verify (E1 T15): package verification on the DELIVERED copy, with fake adapters (no app is launched)."""
import hashlib
import json

import numpy as np
import pytest

from travelstudio.vfx import verify as V

RNG = np.random.default_rng(0)
MOVING = RNG.integers(20, 235, size=(10, 8, 8, 3), dtype=np.uint8)   # no black, no frozen frames


def _sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def pkg(tmp_path):
    d = tmp_path / "delivered"
    (d / "projects").mkdir(parents=True)
    (d / "projects" / "hero.blend").write_bytes(b"blend")
    (d / "projects" / "comp.aep").write_bytes(b"aep")
    (d / "projects" / "edit.drp").write_bytes(b"drp")
    (d / "master.mov").write_bytes(b"mov")
    (d / "README.md").write_text("x")
    return d


def fake_probe(video_s=5.0, audio_s=5.0, w=1080, h=1920, fps="30000/1001", frames=150, tags=None):
    return lambda path: {"width": w, "height": h, "fps": fps, "frames": frames, "video_s": video_s,
                         "audio_s": audio_s, "tags": tags or {"format": {}, "streams": [{}]}}


def blender_ok(per=None, ident=(0, 64), within=()):
    def run(entry, pkg_dir, work):
        frames = list(ident) + list(within)
        return {"ok": True, "per_frame_db": per or {f: 99.0 for f in frames}, "bit_identical": list(ident),
                "within_tolerance": list(within), "failed": [], "tolerance_db": entry.get("tolerance_db", 60)}
    return run


def _verify(pkg, spec, tmp_path, runners=None, available=None, probe=None, decode=None):
    return V.verify_package(pkg, spec, runners=runners or {}, available=available or (lambda app: None),
                            probe=probe or fake_probe(), decode=decode or (lambda path, p: MOVING),
                            out_dir=tmp_path / "verify_out")


def test_missing_required_file_fails(pkg, tmp_path):
    res = _verify(pkg, {"required": ["README.md", "projects/missing.aep"]}, tmp_path)
    assert res["ok"] is False
    assert res["required"]["missing"] == ["projects/missing.aep"]


def test_skipped_app_is_never_ok(pkg, tmp_path):
    spec = {"required": ["README.md"],
            "aftereffects": [{"aep": "projects/comp.aep", "comps": ["hero"], "references": {"hero": "ref.mov"}}]}
    res = _verify(pkg, spec, tmp_path, available=lambda app: "aftereffects not running" if app == "aftereffects"
                  else None, runners={"aftereffects": lambda *a: pytest.fail("must not run")})
    assert res["ok"] is False
    assert res["skipped"] == ["aftereffects[0]: skipped: aftereffects not running"]
    assert res["apps"]["aftereffects"][0]["status"] == "skipped"


def test_blender_72db_is_within_tolerance(pkg, tmp_path):
    spec = {"blender": [{"blend": "projects/hero.blend", "frames": [0, 74], "reference_dir": str(tmp_path),
                         "tolerance_db": 60}]}
    res = _verify(pkg, spec, tmp_path, runners={"blender": blender_ok(per={0: 99.0, 74: 72.0}, ident=(0,),
                                                                      within=(74,))})
    e = res["apps"]["blender"][0]
    assert e["status"] == "within_tolerance" and res["ok"] is True
    assert res["classification"]["within_tolerance"] == ["blender[0]"]


def test_blender_bit_identical_and_failed(pkg, tmp_path):
    spec = {"blender": [{"blend": "projects/hero.blend", "frames": [0, 64], "reference_dir": str(tmp_path)}]}
    res = _verify(pkg, spec, tmp_path, runners={"blender": blender_ok()})
    assert res["apps"]["blender"][0]["status"] == "bit_identical" and res["ok"]

    def bad(entry, pkg_dir, work):
        return {"ok": False, "per_frame_db": {0: 31.0}, "bit_identical": [], "within_tolerance": [], "failed": [0]}
    res2 = V.verify_package(pkg, spec, runners={"blender": bad}, available=lambda a: None, probe=fake_probe(),
                            decode=lambda p, q: MOVING, out_dir=tmp_path / "v2")
    assert res2["apps"]["blender"][0]["status"] == "failed" and res2["ok"] is False


def test_runner_exception_is_failed(pkg, tmp_path):
    def boom(entry, pkg_dir, work):
        raise RuntimeError("Blender exit 1")
    spec = {"blender": [{"blend": "projects/hero.blend", "frames": [0], "reference_dir": str(tmp_path)}]}
    res = _verify(pkg, spec, tmp_path, runners={"blender": boom})
    assert res["apps"]["blender"][0]["status"] == "failed" and "Blender exit 1" in res["apps"]["blender"][0]["error"]


def test_project_outside_delivered_copy_fails(pkg, tmp_path):
    outside = tmp_path / "working.blend"
    outside.write_bytes(b"w")
    spec = {"blender": [{"blend": str(outside), "frames": [0], "reference_dir": str(tmp_path)}]}
    res = _verify(pkg, spec, tmp_path, runners={"blender": blender_ok(ident=(0,))})
    assert res["apps"]["blender"][0]["status"] == "failed"
    assert "delivered copy" in res["apps"]["blender"][0]["error"]


def test_ae_and_resolve_classification(pkg, tmp_path):
    def ae(entry, pkg_dir, work):
        return {"ok": False, "missing": ["old_v6.png"], "identical_frames": 140, "frames": 140,
                "comps": {"hero": {"ok": True, "identical_frames": 140, "frames": [140, 140]}},
                "previous": "/w.aep", "reopened": "/w.aep"}

    def rs(entry, pkg_dir, work):
        return {"ok": True, "min_psnr": 99.0, "max_abs_diff": 0.0, "offline": [], "frames": [140, 140]}
    spec = {"aftereffects": [{"aep": "projects/comp.aep", "comps": ["hero"], "references": {"hero": "r.mov"},
                              "allowed_missing": ["old_v6.png"]}],
            "resolve": [{"drp": "projects/edit.drp", "timeline": "t", "reference": "master.mov", "section": [77, 216]}]}
    res = _verify(pkg, spec, tmp_path, runners={"aftereffects": ae, "resolve": rs})
    assert res["apps"]["aftereffects"][0]["status"] == "bit_identical"
    assert res["apps"]["resolve"][0]["status"] == "bit_identical"
    assert res["ok"] is True
    spec["aftereffects"][0]["allowed_missing"] = []                # undocumented missing footage fails
    res2 = V.verify_package(pkg, spec, runners={"aftereffects": ae, "resolve": rs}, available=lambda a: None,
                            probe=fake_probe(), decode=lambda p, q: MOVING, out_dir=tmp_path / "v3")
    assert res2["apps"]["aftereffects"][0]["status"] == "failed"


def test_resolve_within_tolerance():
    assert V.classify_resolve({"ok": True, "min_psnr": 72.0, "max_abs_diff": 1e-5}) == "within_tolerance"
    assert V.classify_resolve({"ok": False, "min_psnr": 99.0, "max_abs_diff": 0.0}) == "failed"


def test_output_audio_half_second_short_fails(pkg, tmp_path):
    spec = {"outputs": [{"path": "master.mov", "w": 1080, "h": 1920, "fps": "30000/1001", "frames": 150,
                         "audio": True}]}
    res = _verify(pkg, spec, tmp_path, probe=fake_probe(video_s=5.0, audio_s=4.5))
    assert res["ok"] is False
    assert any("audio" in p for p in res["outputs"][0]["problems"])
    ok = _verify(pkg, spec, tmp_path / "b", probe=fake_probe(video_s=5.0, audio_s=5.02))
    assert ok["outputs"][0]["ok"] is True and ok["ok"] is True


def test_output_format_black_frozen_location(pkg, tmp_path):
    spec = {"outputs": [{"path": "master.mov", "w": 1080, "h": 1920, "fps": "30000/1001", "frames": 150}]}
    black = MOVING.copy()
    black[3] = 0
    frozen = MOVING.copy()
    frozen[5] = frozen[4]
    for probe, decode, word in ((fake_probe(w=720), None, "size"), (fake_probe(frames=149), None, "frames"),
                                (fake_probe(fps="25/1"), None, "fps"), (None, lambda p, q: black, "black"),
                                (None, lambda p, q: frozen, "frozen"),
                                (fake_probe(tags={"format": {"location": "+22/"}, "streams": []}), None, "location")):
        res = _verify(pkg, spec, tmp_path / word, probe=probe, decode=decode)
        assert res["ok"] is False, word
        assert any(word in p for p in res["outputs"][0]["problems"]), (word, res["outputs"][0]["problems"])


def test_original_hash_mismatch_fails(pkg, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "IMG_1.MOV").write_bytes(b"original")
    good = {"originals": [{"path": str(raw / "IMG_1.MOV"), "sha256": "sha256:" + _sha(b"original")}]}
    assert _verify(pkg, good, tmp_path / "g")["ok"] is True
    bad = {"originals": [{"path": str(raw / "IMG_1.MOV"), "sha256": _sha(b"changed")}]}
    res = _verify(pkg, bad, tmp_path / "b")
    assert res["ok"] is False and res["originals"]["mismatched"] == [str(raw / "IMG_1.MOV")]


def test_sha256sums_checked(pkg, tmp_path):
    (pkg / "SHA256SUMS").write_text(f"{_sha(b'mov')}  master.mov\n{_sha(b'x')}  README.md\n"
                                    f"{_sha(b'blend')}  projects/hero.blend\n{_sha(b'aep')}  projects/comp.aep\n"
                                    f"{_sha(b'drp')}  projects/edit.drp\n")
    assert _verify(pkg, {"required": ["README.md"]}, tmp_path / "a")["sums"]["ok"] is True
    (pkg / "README.md").write_text("tampered")
    res = _verify(pkg, {"required": ["README.md"]}, tmp_path / "b")
    assert res["sums"]["ok"] is False and res["ok"] is False


def test_empty_spec_is_not_ok(pkg, tmp_path):
    assert _verify(pkg, {}, tmp_path)["ok"] is False


def test_reads_package_json_and_writes_outside_package(pkg, tmp_path):
    (pkg / "package.json").write_text(json.dumps({"required": ["README.md"]}))
    before = sorted(p.name for p in pkg.rglob("*"))
    res = V.verify_package(pkg, runners={}, available=lambda a: None, probe=fake_probe(), decode=lambda p, q: MOVING,
                           out_dir=tmp_path / "vo")
    assert res["ok"] is True
    assert (tmp_path / "vo" / "VERIFY.json").is_file() and (tmp_path / "vo" / "VERIFY.md").is_file()
    assert sorted(p.name for p in pkg.rglob("*")) == before
    with pytest.raises(PermissionError):
        V.verify_package(pkg, runners={}, available=lambda a: None, out_dir=pkg / "verify")


def test_ae_runner_passes_the_entry_output_template(tmp_path, monkeypatch):
    # reel 2's reference is ProRes 4444 + alpha ("High Quality with Alpha"); the default 422 template measured
    # 41 dB / 0 identical frames purely from the codec (2025-03-24). The spec names the delivered template.
    from travelstudio.vfx import aftereffects
    seen = {}
    monkeypatch.setattr(aftereffects, "reopen_check", lambda aep, comps, refs, out, **kw: seen.update(kw) or {})
    entry = {"_project": tmp_path / "x.aep", "comps": ["c"], "references": {"c": "r.mov"},
             "template_re": "High Quality with Alpha"}
    V._run_ae(entry, tmp_path, tmp_path / "w")
    assert seen["template_re"] == "High Quality with Alpha"
    seen.clear()
    V._run_ae({k: v for k, v in entry.items() if k != "template_re"}, tmp_path, tmp_path / "w")
    assert "template_re" not in seen                                   # default template unchanged
