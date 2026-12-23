"""E2-B mask + depth producers through the ISOLATED env (opt-in: -m e2_models; minutes, MPS memory)."""
import pytest

from travelstudio.vfx.scene import artifacts as A
from travelstudio.vfx.scene import producers as P

from .conftest import make_video

pytestmark = pytest.mark.e2_models


def test_mask_and_depth_producers_end_to_end(tmp_path):
    v = make_video(tmp_path / "m.mp4", n=8, w=320, h=240, pan=1.0, square=(60, 80, 80, 3.0))
    cache = A.SceneCache(tmp_path / "cache")
    m, hit = P.produce_mask(v, 0, 8, positive=[[100, 120]], negative=[[10, 10]], model="sam-small", cache=cache)
    assert not hit and m.kind == "mask" and m.analyzer.checkpoint.repo == "facebook/sam2.1-hiera-small"
    d = cache.entry_dir("mask", m.key)
    assert len(list((d / "masks").glob("f_*.png"))) == 8 and m.performance.device in ("mps", "cpu")
    assert m.uncertainty["temporal_warp_iou_median"] is not None
    _, hit2 = P.produce_mask(v, 0, 8, positive=[[100, 120]], negative=[[10, 10]], model="sam-small", cache=cache)
    assert hit2
    m3, hit3 = P.produce_mask(v, 0, 8, positive=[[101, 120]], negative=[[10, 10]], model="sam-small", cache=cache)
    assert not hit3 and m3.key != m.key                              # a changed prompt is a changed parameter
    dp, _ = P.produce_depth(v, 0, 8, cache=cache)
    dd = cache.entry_dir("depth", dp.key)
    assert len(list((dd / "depth").glob("d_*.png"))) == 8 and len(list((dd / "depth_raw").glob("raw_*.npy"))) == 8
    assert any("NOT metric" in x for x in dp.limitations)


def test_checkpoint_integrity_failure_is_refused(monkeypatch):
    monkeypatch.setitem(P.REGISTRY["models"], "depth-anything/Depth-Anything-V2-Small-hf",
                        {**P.REGISTRY["models"]["depth-anything/Depth-Anything-V2-Small-hf"], "sha256": "0" * 64})
    P._VERIFIED.clear()
    with pytest.raises(RuntimeError, match="integrity"):
        P.checkpoint("depth-small")


def _read_run(cache, art):
    import json
    return json.loads((cache.entry_dir("mask", art.key) / "run.json").read_text())


def test_mask_preroll_exact_frames_and_alignment(tmp_path):
    v = make_video(tmp_path / "m.mp4", n=14, w=320, h=240, pan=1.0, square=(60, 80, 80, 3.0))
    cache = A.SceneCache(tmp_path / "cache")
    m, _ = P.produce_mask(v, 3, 8, positive=[[100, 120]], negative=[[10, 10]], model="sam-small", warmup=1, cache=cache)
    d = cache.entry_dir("mask", m.key)
    assert sorted(p.name for p in (d / "masks").iterdir()) == [f"f_{i:04d}.png" for i in range(3, 11)]   # no f_0002
    run = _read_run(cache, m)
    assert run["init"]["mode"] == "preroll" and run["frames"] == 9 and "prompt" not in run["frame_source"].values()
    assert set(run["frame_source"]) == {str(i) for i in range(3, 11)}
    assert m.uncertainty["init"]["prompt_frame"] == 2 and m.uncertainty["alignment"]["status"] == "aligned"
    assert m.uncertainty["alignment"]["first_kept"]["mad_same"] < 0.5 < m.uncertainty["alignment"]["first_kept"]["mad_neighbour"]


def test_mask_from_frame_zero_two_pass(tmp_path):
    v = make_video(tmp_path / "z.mp4", n=10, w=320, h=240, pan=1.0, square=(60, 80, 80, 3.0))
    cache = A.SceneCache(tmp_path / "cache")
    m, _ = P.produce_mask(v, 0, 10, positive=[[100, 120]], negative=[[10, 10]], model="sam-small", warmup=1, cache=cache)
    d = cache.entry_dir("mask", m.key)
    assert sorted(p.name for p in (d / "masks").iterdir()) == [f"f_{i:04d}.png" for i in range(10)]
    run = _read_run(cache, m)
    assert run["init"]["mode"] == "two_pass_reverse"
    assert run["frame_source"]["0"] == "pass2_reverse" and run["frame_source"]["1"] == "pass1_forward"
    assert "prompt" not in run["frame_source"].values()
    assert m.uncertainty["undecided_frac_first_kept"] <= 2 * max(m.uncertainty["undecided_frac_median"], 1e-4) \
        or any("did not fully settle" in f for f in m.failures)                 # weak init is REPORTED, never hidden


def test_sam_crop_refinement_end_to_end(tmp_path):
    from travelstudio.vfx.scene import prototype_pin as PP
    v = make_video(tmp_path / "c.mp4", n=10, w=640, h=480, pan=1.0, square=(60, 80, 80, 3.0))
    cache = A.SceneCache(tmp_path / "cache")
    plan = PP.plan_matte(v, 0, 10, positive=[[100, 120]], negative=[[600, 20]], model="sam-small", cache=cache)
    assert plan["refined"] and plan["crop_gain"] >= PP.MIN_CROP_GAIN
    c = cache.load("mask", plan["mask_key"])
    assert c.analyzer.name == "sam2.1_video_crop" and c.uncertainty["alignment"]["status"] in ("aligned", "not_discriminable")
    d = cache.entry_dir("mask", plan["mask_key"])
    assert sorted(p.name for p in (d / "masks").iterdir()) == [f"f_{i:04d}.png" for i in range(10)]
    assert len(plan["scene_deps"]) == 2
