"""E2-B correction B (key completeness without over-invalidation) + the owner's calibration limits."""
import pytest

from travelstudio.vfx.scene import artifacts as A
from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import producers as P
from travelstudio.vfx.scene import source as S

from .conftest import make_video

MODE = "iphone|lens|f35=14|1080x1920|rot-90|30000/1001"
REG_SINGLE = {MODE: {"status": "inconclusive", "reason": "only one clip calibrated", "single_clip_f_over_h": 0.467,
                     "single_clip_k1": -0.017, "clips": {"IMG_1824.MOV": {"status": "calibrated", "interval": [0.444, 0.481],
                                                                          "test_resid_px": 0.27}}}}


def _key(an, rng=A.RangeRef(first=0, count=10, timebase="30000/1001")):
    return A.cache_key("calibration", "a" * 64, rng, an)


def test_changed_calibration_dependency_invalidates_calibration_only():
    c14 = A.CameraMeta(focal_35mm_metadata=14, recording_mode=MODE)
    c27 = A.CameraMeta(focal_35mm_metadata=27, recording_mode=MODE)
    other_mode = A.CameraMeta(focal_35mm_metadata=14, recording_mode=MODE.replace("rot-90", "rot0"))
    k = _key(P.calibration_analyzer(c14))
    assert k != _key(P.calibration_analyzer(c27))                  # catalog metadata focal changed
    assert k != _key(P.calibration_analyzer(other_mode))           # recording mode changed
    assert k == _key(P.calibration_analyzer(c14.model_copy(update={"calibration": {"status": "inconclusive"}})))
    # camera analysis does not read catalog/calibration -> its key is independent of them
    assert P.camera_analyzer(CAM.Params()).model_dump() == P.camera_analyzer(CAM.Params()).model_dump()
    assert "catalog" not in P.camera_analyzer(CAM.Params()).dependencies


def test_camera_key_tracks_library_versions(monkeypatch):
    a = P.camera_analyzer(CAM.Params())
    monkeypatch.setattr(P.cv2, "__version__", "0.0.0-test")
    assert _key(a) != _key(P.camera_analyzer(CAM.Params()))


def test_model_keys_include_runner_code_and_config():
    d = P.runner_deps("sam_runner.py")
    assert len(d["runner_sha256"]["sam_runner.py"]) == 64 and d["env_versions"]["torch"]
    assert set(P.runner_deps("depth_runner.py", "sam_runner.py")["runner_sha256"]) == {"depth_runner.py", "sam_runner.py", "sam_runner_sig.py"}


def test_env_version_mismatch_refused():
    with pytest.raises(RuntimeError, match="refusing to store"):
        P._check_env_versions({"torch": "9.9.9"})
    P._check_env_versions({"torch": P.ENV_VERSIONS["torch"] + "+mps", "transformers": P.ENV_VERSIONS["transformers"]})


def test_single_clip_calibration_is_labelled_unvalidated():
    st = P.calibration_status(MODE, REG_SINGLE)
    assert st["status"] == "inconclusive"
    u = st["unvalidated_single_clip"]
    assert u["label"] == "UNVALIDATED_SINGLE_CLIP" and u["clip"] == "IMG_1824.MOV" and u["f_over_h"] == 0.467
    assert "authoritative intrinsics for production renders" in u["forbidden_uses"]


def test_calibrated_requires_two_clips_even_if_registry_says_so():
    bad = {MODE: {"status": "calibrated", "n_clips": 1, "f_over_h": 0.5, "f_over_h_interval": [0.4, 0.6], "k1": 0}}
    assert P.calibration_status(MODE, bad)["status"] == "inconclusive"
    good = {MODE: {"status": "calibrated", "n_clips": 2, "f_over_h": 0.5, "f_over_h_interval": [0.4, 0.6], "k1": 0}}
    assert P.calibration_status(MODE, good)["status"] == "calibrated"
    assert P.calibration_status("unseen|mode", REG_SINGLE)["status"] == "unknown"


def test_current_camera_meta_reports_drift(tmp_path, monkeypatch):
    v = make_video(tmp_path / "c.mp4", n=12, pan=1.0)
    cache = A.SceneCache(tmp_path / "cache")
    monkeypatch.setattr(P, "load_calibrations", lambda: {})
    art, _ = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320), cache=cache)
    assert P.current_camera_meta(art)["drifted"] is False
    mode = art.camera.recording_mode
    monkeypatch.setattr(P, "load_calibrations", lambda: {mode: {**REG_SINGLE[MODE]}})
    cur = P.current_camera_meta(art)
    assert cur["drifted"] is True and cur["current"]["calibration"]["status"] == "inconclusive"
    _, hit = P.produce_camera(v, 0, 12, params=CAM.Params(long_edge=320), cache=cache)
    assert hit                                                      # the registry change did NOT invalidate camera output


def test_camera_key_tracks_its_own_code_only(monkeypatch):
    a = P.camera_analyzer(CAM.Params())
    assert set(a.dependencies["code"]) >= {"travelstudio.vfx.scene.camera", "travelstudio.vfx.scene.anchored",
                                           "travelstudio.vfx.scene.trajectory", "produce_camera"}
    import inspect
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda o: real(o) + ("#edit" if getattr(o, "__name__", "") == "produce_camera" else ""))
    assert _key(P.camera_analyzer(CAM.Params())) != _key(a)
    # mask/depth keys do not include camera code
    assert "code" not in P.runner_deps("sam_runner.py")


def test_keys_cover_constants_shared_code_and_host_libs():
    a = P.camera_analyzer(CAM.Params())
    assert a.dependencies["constants"] == {"adeq_span": P.ADEQ_SPAN, "sim_adequate_px": P.SIM_ADEQUATE_PX, "jump_px": P.JUMP_PX,
                                           "pin_err_max": P.PIN_ERR_MAX, "step_max": P.STEP_MAX}
    assert "travelstudio.vfx.scene.source" in a.dependencies["code"] and a.dependencies["libs"]["ffmpeg"].startswith("ffmpeg")
    c = P.calibration_analyzer(A.CameraMeta(recording_mode=MODE))
    assert {"travelstudio.vfx.scene.calibration", "produce_calibration"} <= set(c.dependencies["code"])


# --- SAM initialisation plan (no model needed) -----------------------------------------------------------------
def test_mask_init_plan_cases():
    pr = P.mask_init_plan(165, 71, 1)
    assert pr == {"mode": "preroll", "warmup": 1, "prompt_frame": 164, "decode_first": 164, "decode_count": 72, "keep_from": 1}
    z = P.mask_init_plan(0, 10, 1)
    assert z["mode"] == "two_pass_reverse" and z["decode_first"] == 0 and z["decode_count"] == 10 and z["keep_from"] == 0
    assert P.mask_init_plan(1, 10, 2)["mode"] == "two_pass_reverse"              # not enough frames for a 2-frame pre-roll
    assert P.mask_init_plan(5, 10, 0)["mode"] == "none"
    with pytest.raises(ValueError, match="too short"):
        P.mask_init_plan(0, 1, 1)
    with pytest.raises(ValueError):
        P.mask_init_plan(5, 0, 1)


def test_mask_init_is_a_key_input():
    import inspect
    src = inspect.getsource(P.produce_mask)
    assert '"init": (plan := mask_init_plan(first, count, warmup))' in src


def test_alignment_signature_detects_a_one_frame_shift(tmp_path):
    from travelstudio.vfx.scene import source as S
    from travelstudio.vfx.scene.env_runners.sam_runner_sig import align_sig
    from .conftest import make_video
    v = make_video(tmp_path / "a.mp4", n=12, pan=3.0)
    src = S.probe(v, catalog=None); rng = S.validate_range(src, 2, 6)
    fr = lambda f: next(S.decode(src, S.validate_range(src, f, 1), pix_fmt="rgb24"))
    ok = {"first_kept": align_sig(fr(2)).tolist(), "last_kept": align_sig(fr(7)).tolist()}
    assert P.check_alignment_sig(src, src, rng, ok, 2, 6)["status"] == "aligned"
    shifted = {"first_kept": align_sig(fr(3)).tolist(), "last_kept": align_sig(fr(8)).tolist()}
    assert P.check_alignment_sig(src, src, rng, shifted, 2, 6)["status"] == "misaligned"
    still = make_video(tmp_path / "s.mp4", n=12, pan=0.0)                     # static content: cannot discriminate
    ss = S.probe(still, catalog=None); f2 = next(S.decode(ss, S.validate_range(ss, 2, 1), pix_fmt="rgb24"))
    st = {"first_kept": align_sig(f2).tolist(), "last_kept": align_sig(f2).tolist()}
    assert P.check_alignment_sig(ss, ss, S.validate_range(ss, 2, 6), st, 2, 6)["status"] == "not_discriminable"


def test_pin_model_recommendation_uses_shot_evidence():
    good = {"anchor_switches": 1, "step_vs_perstep_px_max": 1.5}; bad = {"anchor_switches": 40, "step_vs_perstep_px_max": 20.0}
    assert P.recommend_pin_model(1.0, 1.2, {"similarity": good, "homography": good}, True)["model"] == "similarity"
    assert P.recommend_pin_model(11.0, 1.2, {"similarity": bad, "homography": good}, False)["model"] == "homography"
    r = P.recommend_pin_model(9.0, 8.0, {"similarity": bad, "homography": bad}, True)
    assert r["model"] == "none" and "insufficient tracking support" in r["reason"]
    assert P.recommend_pin_model(None, None, {}, False)["model"] == "none"


def test_deep_code_scope_includes_helpers_and_constants(monkeypatch):
    m = P.deep_code(P.produce_mask)
    assert {"produce_mask", "mask_init_plan", "check_alignment_sig", "_sig", "_flow_warp_iou"} <= set(m)
    c = P.deep_code(P.produce_camera)
    assert {"produce_camera", "recommend_pin_model"} <= set(c)
    base = P.deep_code(P.produce_mask)["__constants__"]
    monkeypatch.setattr(P, "ALIGN_TOL", 0.25)                         # a constant the mask path reads
    assert P.deep_code(P.produce_mask)["__constants__"] != base
    import inspect
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda o: real(o) + ("#x" if getattr(o, "__name__", "") == "check_alignment_sig" else ""))
    assert P.deep_code(P.produce_mask)["check_alignment_sig"] != m["check_alignment_sig"]


def test_keys_are_deterministic_across_runtime_cache_state(monkeypatch):
    """runtime caches (_FFV, _VERIFIED) fill up during a process; they must never change a key"""
    before = {f.__name__: P.deep_code(f) for f in (P.produce_mask, P.produce_depth, P.produce_camera, P.produce_calibration)}
    monkeypatch.setitem(P._VERIFIED, "x/y", ("p", 1, 2)); monkeypatch.setitem(P._FFV, "/bin/ffmpeg", "ffmpeg version test")
    after = {f.__name__: P.deep_code(f) for f in (P.produce_mask, P.produce_depth, P.produce_camera, P.produce_calibration)}
    assert before == after


def test_mask_output_check_by_frame_index_across_9999():
    names = ["f_9998.png", "f_9999.png", "f_10000.png", "f_10001.png"]
    pre = P.mask_init_plan(9998, 4, 1)
    P.check_mask_outputs(names, 9998, 4, {str(f): "pass1_forward" for f in range(9998, 10002)}, pre)   # lexical order irrelevant
    with pytest.raises(RuntimeError, match="differ from the range"):
        P.check_mask_outputs(names[:-1] + ["f_10002.png"], 9998, 4, {}, pre)
    with pytest.raises(RuntimeError, match="differ from the range"):
        P.check_mask_outputs(names + ["f_9997.png"], 9998, 4, {}, pre)                 # a pre-roll file leaked
    with pytest.raises(RuntimeError, match="pass map"):
        P.check_mask_outputs(names, 9998, 4, {str(f): "pass1_forward" for f in range(9998, 10001)}, pre)
    with pytest.raises(RuntimeError, match="not what the preroll plan allows"):
        P.check_mask_outputs(names, 9998, 4, {**{str(f): "pass1_forward" for f in range(9998, 10002)}, "9998": "prompt"}, pre)
    tp = P.mask_init_plan(0, 4, 1)
    P.check_mask_outputs([f"f_{i:04d}.png" for i in range(4)], 0, 4, {"0": "pass2_reverse", "1": "pass1_forward", "2": "pass1_forward", "3": "pass1_forward"}, tp)
    with pytest.raises(RuntimeError):
        P.check_mask_outputs([f"f_{i:04d}.png" for i in range(4)], 0, 4, {"0": "prompt", "1": "pass1_forward", "2": "pass1_forward", "3": "pass1_forward"}, tp)


def test_recommendation_ranks_three_models_and_keeps_none():
    good = {"anchor_switches": 1, "step_vs_perstep_px_max": 2.0}; smooth = {"step_vs_perstep_px_max": 0.3}; bad = {"step_vs_perstep_px_max": 20.0}
    r = P.recommend_pin_model(11.0, 1.2, {"similarity": bad, "homography": good, "homography_complementary": smooth}, False, 1.1)
    assert r["model"] == "homography_complementary" and r["candidates"] == ["homography_complementary", "homography"]
    r = P.recommend_pin_model(1.0, 1.2, {"similarity": smooth, "homography": good, "homography_complementary": {"step_vs_perstep_px_max": 0.5}}, True, 9.0)
    assert r["model"] == "similarity" and "homography_complementary" not in r["candidates"]      # C fails its pin error
    r = P.recommend_pin_model(None, None, {}, False, None)
    assert r["model"] == "none" and r["candidates"] == []


def test_low_evaluated_fraction_blocks_a_candidate():
    thin = {"step_vs_perstep_px_max": 0.3, "evaluated_fraction": 0.2}
    good = {"step_vs_perstep_px_max": 2.0, "evaluated_fraction": 0.9}
    r = P.recommend_pin_model(None, 1.2, {"homography": good, "homography_complementary": thin}, False, 1.1)
    assert r["candidates"] == ["homography"]
