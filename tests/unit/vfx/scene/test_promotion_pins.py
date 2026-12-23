"""E2-D: promotion records + protects every scene-cache dependency; a bad dependency refuses the promotion."""
import json
import os
from pathlib import Path

import pytest

from travelstudio.vfx import protect
from travelstudio.vfx import workspace as W
from travelstudio.vfx.manifest import AppInfo, Approval, FileRef, RenderManifest
from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import producers as P
from travelstudio.vfx.scene import prototype_pin as PP
from travelstudio.vfx.scene.artifacts import CacheError, SceneCache

from .conftest import make_video


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    yield tmp_path
    for x in [tmp_path, *tmp_path.rglob("*")]:
        if not x.is_symlink():
            os.chmod(x, 0o755 if x.is_dir() else 0o644)


def _version_with_dep(tmp_path):
    v_ = make_video(tmp_path / "c.mp4", n=12, pan=1.0)
    art, _ = P.produce_camera(v_, 0, 12, params=CAM.Params(long_edge=320))
    exp = W.new_experiment("reel99", "e2d_pins"); v = W.new_version(exp)
    out = v / "renders" / "comp.mov"; out.write_bytes(b"render")
    PP.record_scene_deps(v, [{"kind": "camera", "key": art.key, "purpose": "pin camera motion"}])      # declared BEFORE completion
    m = RenderManifest(app=AppInfo(name="aftereffects", version="25"), complete=True); m.outputs = [FileRef.of(out, role="render")]
    W.mark_complete(v, m)
    return exp, v, out, art


def test_promotion_pins_and_protects_scene_deps(env):
    exp, v, out, art = _version_with_dep(env)
    a = W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    c = SceneCache(); e = c.entry_dir("camera", art.key)
    pins = json.loads((c.root / "PINS.json").read_text())
    assert pins[art.key]["approved"] == [str(a)] and pins[art.key]["kind"] == "camera"
    assert protect.is_protected(e) and not os.access(e, os.W_OK) and not os.access(e / "report.json", os.W_OK)
    assert c.load("camera", art.key) is not None                          # still a valid, readable cache entry
    with pytest.raises(CacheError, match="protected"):
        c.quarantine(e, "test")                                            # never moved
    plan = c.retention_plan(now=__import__("time").time() + 999 * 86400)
    it = next(i for i in plan["items"] if i.get("key") == art.key)
    assert it["class"] == "protected" and not it["would_be_eligible"]


def test_promotion_refused_when_a_scene_dep_is_corrupt_or_missing(env):
    exp, v, out, art = _version_with_dep(env)
    c = SceneCache(); e = c.entry_dir("camera", art.key)
    os.chmod(e / "report.json", 0o644); (e / "report.json").write_text("{}")
    with pytest.raises(W.PromotionError, match="failed verification"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    assert not any((exp / "approved").glob("[0-9]*")) and not (c.root / "PINS.json").exists()
    v2 = W.new_version(exp); out2 = v2 / "renders" / "comp.mov"; out2.write_bytes(b"render2")
    m = RenderManifest(app=AppInfo(name="aftereffects", version="25"), complete=True); m.outputs = [FileRef.of(out2, role="render")]
    PP.record_scene_deps(v2, [{"kind": "mask", "key": "f" * 64, "purpose": "matte"}])
    W.mark_complete(v2, m)
    with pytest.raises(W.PromotionError, match="missing"):
        W.promote(v2, Approval(decision="approve_a", assets=[FileRef.of(out2)]))
    assert not any((exp / "approved").glob("[0-9]*"))


def test_plan_pin_none_and_corner_keys(env):
    import numpy as np
    v_ = make_video(env / "p.mp4", n=30, pan=1.5)
    quad = np.float64([[100, 80], [160, 80], [160, 140], [100, 140]])
    p = PP.plan_pin(v_, 0, 30, quad, 2, 20)
    assert p["scene_deps"][0]["kind"] == "camera"
    if p["model"] != "none":
        keys = PP.corner_pin_keys(p, quad, [100, 80])
        assert len(keys) == 20 and np.allclose(keys[0], [[0, 0], [60, 0], [0, 60], [60, 60]], atol=1e-6)
    with pytest.raises(ValueError):
        PP.corner_pin_keys({"model": "none", "transforms": None, "reasons": ["x"]}, quad, [0, 0])
    with pytest.raises(ValueError, match="outside the analysed range"):
        PP.plan_pin(v_, 0, 30, quad, 25, 10)


def _plain_version(exp, name=b"r"):
    v = W.new_version(exp); out = v / "renders" / "comp.mov"; out.write_bytes(name)
    m = RenderManifest(app=AppInfo(name="aftereffects", version="25"), complete=True); m.outputs = [FileRef.of(out, role="render")]
    return v, out, m


def test_deps_written_after_completion_or_undeclared_are_refused(env):
    exp, v, out, art = _version_with_dep(env)
    PP.record_scene_deps(v, [{"kind": "camera", "key": "a" * 64, "purpose": "late"}])             # changed after completion
    with pytest.raises(W.PromotionError, match="not bound|hash mismatch"):            # either guard refuses
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    v3, out3, m3 = _plain_version(exp, b"r3")
    (v3 / "projects" / "keys.json").write_text(json.dumps({"camera_artifact": art.key}))           # uses the artifact...
    W.mark_complete(v3, m3)                                                                        # ...but declares nothing
    with pytest.raises(W.PromotionError, match="does not declare"):
        W.promote(v3, Approval(decision="approve_a", assets=[FileRef.of(out3)]))
    assert not any((exp / "approved").glob("[0-9]*"))
    v4, out4, m4 = _plain_version(exp, b"r4")                                                       # no cache use at all: fine
    W.mark_complete(v4, m4)
    assert W.promote(v4, Approval(decision="approve_a", assets=[FileRef.of(out4)])).name == "1"


def test_failure_while_protecting_leaves_no_visible_approval(env, monkeypatch):
    exp, v, out, art = _version_with_dep(env)
    real = os.rename
    def boom(a, b):
        if "/approved/" in str(b):
            raise OSError("disk full")
        return real(a, b)
    monkeypatch.setattr(W.os, "rename", boom)
    with pytest.raises(OSError):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    monkeypatch.setattr(W.os, "rename", real)
    assert not any((exp / "approved").glob("[0-9]*")) and not list((exp / "approved").glob(".incoming*"))
    c = SceneCache(); pins = json.loads((c.root / "PINS.json").read_text())
    assert list(pins[art.key]["status"].values()) == ["aborted"] and pins[art.key]["approved"] == []
    assert protect.is_protected(c.entry_dir("camera", art.key))                                    # stays protected (fail-safe)
    a = W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))                     # a retry succeeds
    pins = json.loads((c.root / "PINS.json").read_text())
    assert pins[art.key]["approved"] == [str(a)] and pins[art.key]["status"][str(a)] == "approved"


def test_structured_reference_to_a_missing_entry_is_refused(env):
    exp = W.new_experiment("reel99", "e2d_pins2")
    v, out, m = _plain_version(exp, b"r5")
    (v / "inputs").mkdir(exist_ok=True)
    (v / "inputs" / "plan.json").write_text(json.dumps({"camera_artifact": "c" * 64}))        # no such cache entry
    W.mark_complete(v, m)
    with pytest.raises(W.PromotionError, match="does not declare"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    v2, out2, m2 = _plain_version(exp, b"r6")
    (v2 / "inputs").mkdir(exist_ok=True)
    (v2 / "inputs" / "plan.json").write_text(json.dumps({"camera_artifact": "c" * 64}))
    PP.record_scene_deps(v2, [{"kind": "camera", "key": "c" * 64, "purpose": "x"}])          # declared, but missing
    W.mark_complete(v2, m2)
    with pytest.raises(W.PromotionError, match="missing"):
        W.promote(v2, Approval(decision="approve_a", assets=[FileRef.of(out2)]))
    assert not any((exp / "approved").glob("[0-9]*"))


def test_pin_finalisation_failure_rolls_back_the_approval(env, monkeypatch):
    from travelstudio.vfx.scene import pins as PINS
    exp, v, out, art = _version_with_dep(env)
    real = PINS._write_pins; calls = {"n": 0}
    def flaky(cache, update):
        calls["n"] += 1
        if calls["n"] == 2:                                          # 1 = pending, 2 = approved -> fail here
            raise OSError("pin store unavailable")
        return real(cache, update)                                   # the approval rename never happens
    monkeypatch.setattr(PINS, "_write_pins", flaky)
    with pytest.raises(OSError):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    monkeypatch.setattr(PINS, "_write_pins", real)
    assert not any((exp / "approved").glob("[0-9]*")) and not list((exp / "approved").glob(".incoming*"))
    assert not (exp / "approved" / "CURRENT.json").exists()
    c = SceneCache(); pins = json.loads((c.root / "PINS.json").read_text())
    assert pins[art.key]["approved"] == [] and list(pins[art.key]["status"].values()) == ["aborted"]
    assert protect.is_protected(c.entry_dir("camera", art.key))
    a = W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    assert json.loads((c.root / "PINS.json").read_text())[art.key]["approved"] == [str(a)]


def test_rename_failure_after_finalisation_leaves_no_visible_approval_and_no_approved_pin(env, monkeypatch):
    exp, v, out, art = _version_with_dep(env)
    real = os.rename
    def boom(a, b):
        if "/approved/" in str(b) and ".incoming" not in str(b):
            raise OSError("rename failed")
        return real(a, b)
    monkeypatch.setattr(W.os, "rename", boom)
    with pytest.raises(OSError):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    monkeypatch.setattr(W.os, "rename", real)
    c = SceneCache(); pins = json.loads((c.root / "PINS.json").read_text())
    assert not any((exp / "approved").glob("[0-9]*")) and pins[art.key]["approved"] == []        # finalised, then withdrawn
    assert list(pins[art.key]["status"].values()) == ["aborted"]


def test_reference_introduced_only_in_the_staged_copy_is_refused(env, monkeypatch):
    exp, v, out, art = _version_with_dep(env)
    real = W.shutil.copytree
    def sneaky(src, dst, *a, **k):
        r = real(src, dst, *a, **k)
        if Path(dst).name.startswith(".incoming"):                      # only the staged root (copytree recurses)
            (Path(dst) / "projects" / "late.json").write_text(json.dumps({"mask_key": "d" * 64}))
        return r
    monkeypatch.setattr(W.shutil, "copytree", sneaky)
    with pytest.raises(W.PromotionError, match="staged copy references undeclared"):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    assert not any((exp / "approved").glob("[0-9]*")) and not list((exp / "approved").glob(".incoming*"))


def test_seal_failure_leaves_no_visible_or_unfrozen_approval(env, monkeypatch):
    exp, v, out, art = _version_with_dep(env)
    def broken(d):
        raise OSError("cannot write SHA256SUMS")
    real_seal = protect.seal
    monkeypatch.setattr(protect, "seal", broken)
    with pytest.raises(OSError):
        W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    monkeypatch.setattr(protect, "seal", real_seal)           # (undo() would also drop the fixture's TS_VFX_ROOT)
    assert not any((exp / "approved").glob("[0-9]*")) and not list((exp / "approved").glob(".incoming*"))
    a = W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)]))
    assert protect.check_frozen(a)["ok"] and protect.is_protected(a) and not os.access(a, os.W_OK)


def test_concurrent_promotions_sharing_a_dependency(env):
    import threading
    exp, v1, out1, art = _version_with_dep(env)
    v2, out2, m2 = _plain_version(exp, b"r2b")
    PP.record_scene_deps(v2, [{"kind": "camera", "key": art.key, "purpose": "pin camera motion"}])
    W.mark_complete(v2, m2)
    res, errs = [], []
    def go(v, out):
        try:
            res.append(W.promote(v, Approval(decision="approve_a", assets=[FileRef.of(out)])))
        except BaseException as e:                      # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=go, args=(v1, out1)), threading.Thread(target=go, args=(v2, out2))]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and sorted(p.name for p in res) == ["1", "2"]
    pins = json.loads((SceneCache().root / "PINS.json").read_text())[art.key]
    assert sorted(pins["approved"]) == sorted(str(p) for p in res)
    assert all(st == "approved" for st in pins["status"].values())
