"""E2-B producers: camera / mask / depth scene artifacts through the content-addressed cache.

- camera: OpenCV `camera_cv` in-process (project venv). Outputs report.json, trajectory.csv (per frame, FULL-resolution
  pixels at the image centre: dx, dy, rotation, scale and cumulative values - importable as keyframes),
  homographies.npy (per step, analysis scale + the scale factor), tracks.npz, indep_map.npy/.png.
- mask: SAM 2.1 (small default, large for architecture/fine silhouettes) in the ISOLATED E2 env (`python -I`,
  offline, pinned snapshot, checkpoint sha256 verified). Outputs masks/f_XXXX.png (8-bit probability, full res) + run.json.
- depth: Depth Anything V2 Small in the isolated env. Outputs depth/d_XXXX.png (16-bit, per-frame min-max) and
  depth_raw/raw_XXXX.npy (float16 relative inverse depth) + run.json.
Confidence is computed from measurements (mask temporal stability, depth flicker, camera assessment); limitations are
explicit. Originals are only read; outputs only go to the cache (never a protected path).
"""
from __future__ import annotations

import csv
import hashlib
import math
import json
import os
import resource
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from travelstudio.vfx.paths import vfx_root
from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import anchored as ANCH
from travelstudio.vfx.scene import trajectory as TRAJ
from travelstudio.vfx.scene.artifacts import (AnalyzerRef, CameraMeta, CheckpointRef, RangeRef, SceneArtifact, SceneCache,
                                              camera_fingerprint, canonical, sha256_file)
from travelstudio.vfx.scene.source import CATALOG, anchors, decode, probe, validate_range

HERE = Path(__file__).parent
REGISTRY = json.loads((HERE / "models.json").read_text())
ENV_PY = Path(os.path.expanduser(REGISTRY["env"]))
HF_HUB = Path.home() / ".cache/huggingface/hub"
MODEL_ALIASES = {"sam-small": "facebook/sam2.1-hiera-small", "sam-large": "facebook/sam2.1-hiera-large",
                 "depth-small": "depth-anything/Depth-Anything-V2-Small-hf"}


def swap_mb() -> Optional[float]:
    try:
        s = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return float(s.split("used =")[1].split("M")[0])
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------------------
def camera_meta(path: Path, src_w: int, src_h: int, rotation: int, timebase: str, catalog: Path = CATALOG,
                calibrations: Optional[dict] = None) -> CameraMeta:
    dev, model, lens, f35 = "unknown", "", "", None
    try:
        con = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
        row = con.execute("select a.device, r.data from asset_paths p join assets a on a.asset_id=p.asset_id "
                          "left join raw_metadata r on r.asset_id=p.asset_id and r.tool='exiftool' where p.path=?",
                          (str(path),)).fetchone()
        con.close()
        if row:
            dev = row[0] or "unknown"
            e = json.loads(row[1]) if row[1] else {}
            e = e[0] if isinstance(e, list) else e
            model = e.get("QuickTime:Model") or e.get("QuickTime:Model-eng-US") or ""
            lens = e.get("QuickTime:LensModel") or e.get("QuickTime:LensModel-eng-US") or ""
            f35 = e.get("QuickTime:FocalLengthIn35mmFormat")
    except sqlite3.Error:
        pass
    mode = f"{dev}|{lens or 'nolens'}|f35={f35}|{src_w}x{src_h}|rot{rotation}|{timebase}"
    return CameraMeta(device=dev, model=model, lens=lens, focal_35mm_metadata=f35, recording_mode=mode,
                      calibration=calibration_status(mode, calibrations))


UNVALIDATED = "UNVALIDATED_SINGLE_CLIP"


def calibration_status(mode: str, calibrations: Optional[dict] = None) -> dict:
    """The ONLY way calibration reaches artifacts/preflight. Never reports 'calibrated' unless the registry record is a
    validated mode (>= 2 independently agreeing clips). A single-clip estimate is exposed only as a labelled
    UNVALIDATED_SINGLE_CLIP diagnostic that must not be used as production intrinsics ."""
    rec = (calibrations or {}).get(mode)
    if not rec:
        return {"status": "unknown", "reason": "no calibration evidence for this recording mode"}
    if rec.get("status") == "calibrated" and int(rec.get("n_clips", 0)) >= 2:
        return {"status": "calibrated", "f_over_h": rec["f_over_h"], "f_over_h_interval": rec["f_over_h_interval"],
                "k1": rec["k1"], "n_clips": rec["n_clips"]}
    out = {"status": "unknown" if rec.get("status") == "unknown" else "inconclusive", "reason": rec.get("reason", "")}
    if rec.get("single_clip_f_over_h") is not None:
        clip = next((c for c, v in rec.get("clips", {}).items() if v.get("status") == "calibrated"), None)
        cv = rec["clips"].get(clip, {}) if clip else {}
        out["unvalidated_single_clip"] = {
            "label": UNVALIDATED, "clip": clip, "f_over_h": rec["single_clip_f_over_h"], "k1": rec.get("single_clip_k1"),
            "f_over_h_interval": cv.get("interval"), "held_out_resid_px": cv.get("test_resid_px"),
            "allowed_uses": ["diagnostic plots", "comparison against metadata", "exploratory camera-solve experiments",
                             "focal-length sensitivity estimates"],
            "forbidden_uses": ["authoritative intrinsics for production renders", "reusable device/mode profile"]}
    return out


def load_calibrations() -> dict:
    p = vfx_root() / "e2" / "calibration" / "calibrations.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def current_camera_meta(art: SceneArtifact, catalog: Path = CATALOG) -> dict:
    """Re-resolve the descriptive camera metadata NOW (catalog + calibration registry) and report drift from the
    snapshot stored in the artifact. Consumers (preflight, show) use this, never the snapshot alone."""
    cur = camera_meta(Path(art.source.path), art.source.width, art.source.height, art.source.rotation, art.source.timebase,
                      catalog=catalog, calibrations=load_calibrations())
    fp = camera_fingerprint(cur)
    return {"current": cur.model_dump(exclude={"snapshot_note", "meta_fingerprint"}), "fingerprint": fp,
            "snapshot_fingerprint": art.camera.meta_fingerprint, "drifted": fp != art.camera.meta_fingerprint}


def _lib_versions() -> dict:
    return {"opencv": cv2.__version__, "numpy": np.__version__, "ffmpeg": _ffmpeg_version()}


_FFV: dict = {}


def _ffmpeg_version() -> str:
    from travelstudio.vfx.scene.source import FFMPEG
    if FFMPEG not in _FFV:
        out = subprocess.run([FFMPEG, "-version"], capture_output=True, text=True).stdout.splitlines()
        _FFV[FFMPEG] = out[0] if out else "unknown"
    return _FFV[FFMPEG]


def _shared_code() -> dict:
    """code every producer shares: decode/probe/anchors (source.py) - part of every key."""
    from travelstudio.vfx.scene import source as SRC
    return code_digest(SRC)


def code_digest(*objs) -> dict:
    """sha256 of the in-process code that turns frames into camera outputs (modules or functions). Part of the key:
    an edit invalidates exactly the artifacts that code produces (E2-C: a producer change was served from cache)."""
    import hashlib
    import inspect
    return {getattr(o, "__qualname__", getattr(o, "__name__", str(o))): hashlib.sha256(inspect.getsource(o).encode()).hexdigest()
            for o in objs}


def deep_code(*roots) -> dict:
    """Key scope that cannot silently miss a helper: the root functions plus every module-level FUNCTION of this
    module they reference (transitively, including nested closures) and every UPPER_CASE constant value they read.
    (E2-C: three times a helper or constant outside the hashed function changed outputs without changing the key.)"""
    import hashlib
    import inspect
    import sys
    import types
    mod = sys.modules[__name__]
    funcs, consts, stack = {}, {}, [r.__code__ for r in roots]
    for r in roots:
        funcs[r.__qualname__] = r
    while stack:
        code = stack.pop()
        for name in code.co_names:
            obj = getattr(mod, name, None)
            if inspect.isfunction(obj) and obj.__module__ == __name__ and obj.__qualname__ not in funcs:
                funcs[obj.__qualname__] = obj; stack.append(obj.__code__)
            elif name.isupper() and not name.startswith("_") and isinstance(obj, (int, float, str, tuple, dict)) \
                    and name not in ("REGISTRY",):            # _PRIVATE names are runtime caches (_FFV, _VERIFIED), not inputs
                consts[name] = obj
        stack.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    digest = {q: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for q, f in sorted(funcs.items())}
    digest["__constants__"] = hashlib.sha256(json.dumps(consts, sort_keys=True, default=str).encode()).hexdigest()
    return digest


def camera_analyzer(params: CAM.Params) -> AnalyzerRef:
    return AnalyzerRef(name="camera_cv", version=CAM.VERSION, params=json.loads(json.dumps(params.__dict__, default=list)),
                       preprocessing={"decode": "ffmpeg select-by-index, autorotate", "gray": True, "long_edge": params.long_edge,
                                      "scale": "area"},
                       dependencies={"libs": _lib_versions(), "trajectory_format": TRAJ.FORMAT,
                                     "code": {**code_digest(CAM, ANCH, TRAJ), **deep_code(produce_camera), **_shared_code()},
                                     "constants": {"adeq_span": ADEQ_SPAN, "sim_adequate_px": SIM_ADEQUATE_PX, "jump_px": JUMP_PX,
                                                   "pin_err_max": PIN_ERR_MAX, "step_max": STEP_MAX},
                                     "anchored": {"version": 2, "min_common": ANCH.MIN_COMMON, "min_inlier_ratio": ANCH.MIN_INLIER_RATIO,
                                                  "anchor_every": ANCH.ANCHOR_EVERY, "weak_ratio": ANCH.WEAK_RATIO,
                                                  "ransac_px": ANCH.RANSAC_PX, "rigid_cell_max": CAM.RIGID_CELL_MAX}})


# ---------------------------------------------------------------------------------------------------------------
JUMP_PX = 2.0                         # anchored step deviating more than this from the per-step estimate = a jump
PIN_ERR_MAX = 5.0                     # model pin error (median, ADEQ_SPAN frames, vs tracks) above this = poor support
STEP_MAX = 6.0                        # worst anchored-step deviation above this = discontinuity risk


MIN_EVALUATED = 0.5                   # a continuity verdict needs >= 50 % of the steps evaluated
COMP_ALPHA = 0.1                      # model C correction rate (visually accepted)


def recommend_pin_model(es, eh, cont: dict, sim_adequate: bool, ec=None) -> dict:
    """Choose the SHOT's pin model from its own evidence; "none" when no model has adequate support (never a silent
    pick). Candidates must pass pin error <= PIN_ERR_MAX and worst step <= STEP_MAX; among the passing ones the most
    continuous wins (similarity only if it is also adequate). Returns the ranked passing candidates too, so a
    per-element check can fall back to the next one on its own evidence."""
    def ok(err, c):
        return (err is not None and err <= PIN_ERR_MAX and c.get("step_vs_perstep_px_max") is not None
                and c["step_vs_perstep_px_max"] <= STEP_MAX and c.get("evaluated_fraction", 1.0) >= MIN_EVALUATED)
    cands = []
    if sim_adequate and ok(es, cont.get("similarity", {})):
        cands.append(("similarity", cont["similarity"]["step_vs_perstep_px_max"], es))
    if ok(eh, cont.get("homography", {})):
        cands.append(("homography", cont["homography"]["step_vs_perstep_px_max"], eh))
    if ok(ec, cont.get("homography_complementary", {})):
        cands.append(("homography_complementary", cont["homography_complementary"]["step_vs_perstep_px_max"], ec))
    cands.sort(key=lambda c: (c[1], c[2]))
    if cands:
        model = cands[0][0]
        why = {"similarity": "adequate 2D similarity, most continuous",
               "homography": "corner pin (anchored), most continuous passing model",
               "homography_complementary": "corner pin, chained motion + gradual anchored correction: most continuous passing model"}[model]
        if not sim_adequate:
            why += "; similarity inadequate (perspective/keystone)"
    else:
        model, why = "none", (f"insufficient tracking support: pin error sim {es} / hom {eh} / comp {ec} px (max {PIN_ERR_MAX}), worst step sim "
                              f"{cont.get('similarity', {}).get('step_vs_perstep_px_max')} / hom {cont.get('homography', {}).get('step_vs_perstep_px_max')} / "
                              f"comp {cont.get('homography_complementary', {}).get('step_vs_perstep_px_max')} px (max {STEP_MAX})")
    return {"model": model, "reason": why, "candidates": [c[0] for c in cands],
            "thresholds": {"pin_err_max_px": PIN_ERR_MAX, "step_max_px": STEP_MAX, "jump_px": JUMP_PX}}


SIM_ADEQUATE_PX = 1.0                 # similarity adequate if its pin error <= max(1.5 x homography's, homography's + 1 px)
ADEQ_SPAN = 30


def produce_camera(path: Path, first: int, count: int, *, params: CAM.Params = CAM.Params(),
                   cache: Optional[SceneCache] = None) -> tuple[SceneArtifact, bool]:
    cache = cache or SceneCache()
    src = probe(path); rng = validate_range(src, first, count)
    an = camera_analyzer(params)
    cm = camera_meta(Path(src.path), src.width, src.height, src.rotation, src.timebase, calibrations=load_calibrations())

    def produce(tmp: Path, snap) -> dict:
        sw0 = swap_mb(); t0 = time.time()
        rep, it = CAM.analyse(Path(snap.path), first, count, params, return_internals=True)
        aw, ah = rep.analysis_size; s = src.width / aw
        (tmp / "report.json").write_text(json.dumps(rep.__dict__, indent=1, default=float))
        H = np.stack([h if not np.isnan(h).any() else np.full((3, 3), np.nan) for h in it["homographies"]]) if it["homographies"] else np.zeros((0, 3, 3))
        np.save(tmp / "homographies.npy", H)
        ids, ts, xs, ys = [], [], [], []
        for tid, tl in it["tracks"].items():
            for t, x, y in tl:
                ids.append(tid); ts.append(first + t); xs.append(x * s); ys.append(y * s)
        np.savez_compressed(tmp / "tracks.npz", track_id=np.int32(ids), frame=np.int32(ts), x=np.float32(xs), y=np.float32(ys))
        centre = (src.width / 2.0, src.height / 2.0)
        imap = it["indep_map"]; aw_, ah_ = rep.analysis_size

        def rigid(tid, x, y):
            if imap is None: return True
            r_ = min(int(y / ah_ * imap.shape[0]), imap.shape[0] - 1); c_ = min(int(x / aw_ * imap.shape[1]), imap.shape[1] - 1)
            return imap[r_, c_] <= CAM.RIGID_CELL_MAX
        sim_fits = ANCH.anchored_fits(it["tracks"], count, "similarity", rigid)
        h_fits = ANCH.anchored_fits(it["tracks"], count, "homography", rigid)
        rows = TRAJ.rows_from_anchored(sim_fits, first, s, centre)
        TRAJ.write(tmp / "trajectory.csv", rows, centre)
        AH = np.stack([ANCH.to_full(f["T"], s) if f["T"] is not None else np.full((3, 3), np.nan) for f in h_fits])
        np.save(tmp / "anchored_homographies.npy", AH)
        # pin model C (E2-D): chained local motion + gradual correction toward the anchored fit (analysis scale;
        # equivalent at full res because conjugation by diag(s,s,1) is linear and keeps h33)
        Hstep_ = it["homographies"]
        CT = ANCH.complementary([None] + [h for h in Hstep_], [f["T"] for f in h_fits], [f["reference"] for f in h_fits], COMP_ALPHA)
        c_fits = [{"T": (None if np.isnan(T_).any() else T_), "reference": f["reference"], "anchor_switch": False} for T_, f in zip(CT, h_fits)]
        np.save(tmp / "complementary_homographies.npy",
                np.stack([ANCH.to_full(f["T"], s) if f["T"] is not None else np.full((3, 3), np.nan) for f in c_fits]))
        (tmp / "anchored_fits.json").write_text(json.dumps({"min_common": ANCH.MIN_COMMON, "ransac_px_analysis": ANCH.RANSAC_PX,
            "note": "anchored_homographies[t] maps the SEGMENT REFERENCE frame to frame t in FULL-res px; NaN = failed",
            "similarity": [{k: v for k, v in f.items() if k != "T"} for f in sim_fits],
            "homography": [{k: v for k, v in f.items() if k != "T"} for f in h_fits]}, default=float))
        tsum = TRAJ.summary(rows)
        med = lambda fs: float(np.median([f["inlier_ratio"] for f in fs if f["inlier_ratio"] is not None] or [np.nan]))
        # model adequacy over a 1 s pin horizon, measured WHERE THE TRACKS ARE (a homography extrapolates wildly in
        # untracked areas, and on large moves frame-0 content leaves the frame): for t, each model's relative
        # transform (t-ADEQ_SPAN -> t) predicts the rigid tracks visible at both ends; its error against where those
        # tracks actually are is the model's pin error (median per t). Support: hull of the reference frame's tracks.
        by0 = ANCH._by_frame(it["tracks"], rigid)
        dis, err_s, err_h, err_c, hull0 = [], [], [], [], None
        if len(by0.get(0, {})) >= 3:
            hull0 = cv2.convexHull(np.float32(list(by0[0].values())) * s).reshape(-1, 2).round(1).tolist()
        for t in range(ADEQ_SPAN, count):
            a0, a1, b0, b1 = sim_fits[t - ADEQ_SPAN], sim_fits[t], h_fits[t - ADEQ_SPAN], h_fits[t]
            if any(x["T"] is None for x in (a0, a1, b0, b1)) or len({a0["reference"], a1["reference"], b0["reference"], b1["reference"]}) > 1:
                continue
            ids = [k for k in by0.get(t - ADEQ_SPAN, {}) if k in by0.get(t, {})]
            if len(ids) < 8:
                continue
            P0 = (np.float32([by0[t - ADEQ_SPAN][k] for k in ids]) * s).reshape(-1, 1, 2)
            P1 = (np.float32([by0[t][k] for k in ids]) * s).reshape(-1, 2)
            Rs = ANCH.to_full(a1["T"] @ np.linalg.inv(a0["T"]), s); Rh = ANCH.to_full(b1["T"] @ np.linalg.inv(b0["T"]), s)
            qs = cv2.perspectiveTransform(P0, Rs).reshape(-1, 2); qh = cv2.perspectiveTransform(P0, Rh).reshape(-1, 2)
            err_s.append(float(np.median(np.linalg.norm(qs - P1, axis=1)))); err_h.append(float(np.median(np.linalg.norm(qh - P1, axis=1))))
            c0_, c1_ = c_fits[t - ADEQ_SPAN], c_fits[t]
            if c0_["T"] is not None and c1_["T"] is not None and c0_["reference"] == c1_["reference"]:
                qc = cv2.perspectiveTransform(P0, ANCH.to_full(c1_["T"] @ np.linalg.inv(c0_["T"]), s)).reshape(-1, 2)
                err_c.append(float(np.median(np.linalg.norm(qc - P1, axis=1))))
            dis.append(float(np.percentile(np.linalg.norm(qs - qh, axis=1), 90)))
        # continuity: each model's anchored frame-to-frame step vs the independent per-step homography, on the
        # tracks present at t-1 (max = worst jump, typically at an anchor switch)
        cont = {}
        Hstep = it["homographies"]
        for mname, fits_ in (("similarity", sim_fits), ("homography", h_fits), ("homography_complementary", c_fits)):
            jumps, jump_frames = [], []
            for t in range(1, count):
                if fits_[t]["T"] is None or fits_[t - 1]["T"] is None or fits_[t]["reference"] != fits_[t - 1]["reference"]:
                    continue
                if t - 1 >= len(Hstep) or Hstep[t - 1] is None or np.isnan(Hstep[t - 1]).any():
                    continue
                pts_ = np.float32(list(by0.get(t - 1, {}).values()))
                if len(pts_) < 8:
                    continue
                qa = cv2.perspectiveTransform(pts_.reshape(-1, 1, 2), fits_[t]["T"] @ np.linalg.inv(fits_[t - 1]["T"]))
                qs = cv2.perspectiveTransform(pts_.reshape(-1, 1, 2), Hstep[t - 1])
                jumps.append(float(np.median(np.linalg.norm(qa - qs, axis=2))) * s)
                if jumps[-1] > JUMP_PX:
                    jump_frames.append(first + t)
            cont[mname] = {"anchor_switches": int(sum(1 for f_ in fits_ if f_.get("anchor_switch"))),
                           "evaluated_steps": len(jumps), "total_steps": count - 1,
                           "evaluated_fraction": round(len(jumps) / max(count - 1, 1), 3),
                           "step_vs_perstep_px_median": round(float(np.median(jumps)), 3) if jumps else None,
                           "step_vs_perstep_px_max": round(float(np.max(jumps)), 2) if jumps else None,
                           "jump_frames": jump_frames, "switch_frames": [first + t for t, f_ in enumerate(fits_) if f_.get("anchor_switch")]}
        dmed = float(np.median(dis)) if dis else None; dp90 = float(np.percentile(dis, 90)) if dis else None
        es = float(np.median(err_s)) if err_s else None; eh = float(np.median(err_h)) if err_h else None
        ec = float(np.median(err_c)) if err_c else None
        rec_model = recommend_pin_model(es, eh, cont, es is not None and eh is not None and es <= max(1.5 * eh, eh + SIM_ADEQUATE_PX), ec)
        support = None if hull0 is None else round(float(cv2.contourArea(np.float32(hull0)) / (src.width * src.height)), 3)
        model_fit = {"similarity_inlier_ratio_median": round(med(sim_fits), 3), "homography_inlier_ratio_median": round(med(h_fits), 3),
                     "similarity_vs_homography_px_median": None if dmed is None else round(dmed, 2),
                     "similarity_vs_homography_px_p90": None if dp90 is None else round(dp90, 2),
                     "similarity_pin_err_px_median": None if es is None else round(es, 2),
                     "homography_pin_err_px_median": None if eh is None else round(eh, 2),
                     "homography_complementary_pin_err_px_median": None if ec is None else round(ec, 2),
                     "complementary_alpha": COMP_ALPHA,
                     "similarity_adequate": bool(es is not None and eh is not None and es <= max(1.5 * eh, eh + SIM_ADEQUATE_PX)),
                     "support_hull_frame_frac": support, "support_hull_reference_px": hull0,
                     "span_frames": ADEQ_SPAN, "continuity": cont,
                     "recommended_pin_model": rec_model,
                     "note": "disagreement of the two models' (t-span -> t) motion on the rigid tracks visible at both ends "
                             "(p90 per t; median / p90 over t); pins outside the support hull are EXTRAPOLATED"}
        outs = [("report.json", "report", "json"), ("homographies.npy", "homographies", "npy"), ("tracks.npz", "tracks", "npz"),
                ("trajectory.csv", "trajectory", "csv"), ("anchored_homographies.npy", "anchored_homographies", "npy"),
                ("complementary_homographies.npy", "complementary_homographies", "npy"),
                ("anchored_fits.json", "anchored_fit_log", "json")]
        if it["indep_map"] is not None:
            np.save(tmp / "indep_map.npy", np.float32(it["indep_map"]))
            m = cv2.resize(np.float32(it["indep_map"]), (src.width // 4, src.height // 4), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(tmp / "indep_map.png"), (np.clip(m, 0, 1) * 255).astype(np.uint8))
            outs += [("indep_map.npy", "independent_motion_map", "npy"), ("indep_map.png", "independent_motion_map_preview", "png")]
        a = rep.summary["assessment"]
        lim = ["2D camera model (anchored similarity / homography fits); NOT a metric 3D solve",
               "homographies.npy are per-step diagnostics: do NOT chain them (drift); use anchored_homographies.npy",
               "angles in degrees need a calibrated focal length (see camera.calibration)",
               "trajectory values are at the image centre, in full-resolution pixels; failed frames are empty, never 0",
               "camera.calibration is a snapshot: re-resolve with current_camera_meta()"]
        return {"outputs": outs, "confidence": a["confidence"],
                "uncertainty": {"assessment": a, "drift_px_per_30f": rep.summary["drift_px_per_30f"],
                                "independent_motion_frac_median": rep.summary["indep_motion_frac_median"],
                                "flat_frac_median": rep.summary["flat_frac_median"], "parallax": rep.summary["parallax"],
                                "analysis_to_full_scale": s, "trajectory": tsum, "model_fit": model_fit},
                "limitations": lim, "failures": a["flags"] + ([
                    f"2D similarity cannot represent this motion: over {ADEQ_SPAN} frames it misplaces tracked content by "
                    f"{model_fit['similarity_pin_err_px_median']} px (median) vs {model_fit['homography_pin_err_px_median']} px for the "
                    "anchored homography: "
                    "perspective/keystone - pin with anchored_homographies (corner pin), not trajectory.csv"]
                    if not model_fit["similarity_adequate"] else []) + (
                    [f"no pin model has adequate support: {rec_model['reason']}"] if rec_model["model"] == "none" else []) + ([f"{tsum['by_status'].get('failed', 0)} failed trajectory frame(s): {tsum['failed_frames'][:10]}"]
                                                             if tsum["by_status"].get("failed") else []),
                "range_anchor": anchors(snap, rng),
                "performance": {"runtime_s": round(time.time() - t0, 2), "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                                "swap_mb_before": sw0, "swap_mb_after": swap_mb(), "device": "cpu"}}
    return cache.get_or_create("camera", src, rng, an, produce, camera=cm)


# ---------------------------------------------------------------------------------------------------------------
_VERIFIED: dict = {}


def checkpoint(alias: str) -> tuple[Path, CheckpointRef]:
    repo = MODEL_ALIASES.get(alias, alias)
    r = REGISTRY["models"][repo]
    snap = HF_HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / r["revision"]
    st = snap / "model.safetensors"
    if not st.exists():
        raise FileNotFoundError(f"checkpoint {repo}@{r['revision'][:12]} not present at {snap}")
    real = st.resolve(); sig = (str(real), real.stat().st_size, real.stat().st_mtime_ns)
    if _VERIFIED.get(repo) != sig:
        if real.stat().st_size != r["size"] or sha256_file(real) != r["sha256"]:
            raise RuntimeError(f"checkpoint {repo} failed integrity check (size/sha256 differ from the pinned registry)")
        _VERIFIED[repo] = sig
    return snap, CheckpointRef(repo=repo, revision=r["revision"], sha256=r["sha256"], config_sha256=config_digest(snap))


def config_digest(snap: Path) -> str:
    """sha256 over the snapshot's JSON configuration files (model config + processor config), by name."""
    import hashlib
    h = hashlib.sha256()
    for p in sorted(snap.glob("*.json")):
        h.update(p.name.encode()); h.update(sha256_file(p.resolve()).encode())
    return h.hexdigest()


ENV_VERSIONS = REGISTRY.get("env_versions", {"torch": "2.15.0", "transformers": "5.22.1"})


def runner_deps(*runners: str) -> dict:
    """Key dependencies of an env runner: the code that turns frames into outputs, and the pinned library versions."""
    runners = tuple(runners) + (("sam_runner_sig.py",) if "sam_runner.py" in runners else ())
    return {"runner_sha256": {r: sha256_file(HERE / "env_runners" / r) for r in runners}, "env_versions": ENV_VERSIONS}


def _check_env_versions(run: dict) -> None:
    for lib, want in ENV_VERSIONS.items():
        got = run.get(lib)
        if got is not None and not str(got).startswith(want):
            raise RuntimeError(f"isolated env reports {lib} {got}, the cache key assumes {want}: refusing to store")


def _run_env(runner: str, model_dir: Path, out_dir: Path, spec: dict, timeout: int = 3600) -> dict:
    spec_p = out_dir.parent / f"{out_dir.name}_spec.json"
    spec_p.write_text(json.dumps(spec))
    env = {"PATH": "/usr/local/bin:/usr/sbin:/usr/bin:/bin", "HOME": str(Path.home()), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    p = subprocess.run([str(ENV_PY), "-I", str(HERE / "env_runners" / runner), str(model_dir), str(out_dir), str(spec_p)],
                       capture_output=True, text=True, env=env, timeout=timeout)
    spec_p.unlink(missing_ok=True)
    if p.returncode != 0:
        raise RuntimeError(f"{runner} failed (exit {p.returncode}): {p.stderr.strip()[-600:]}")
    return json.loads((out_dir / "run.json").read_text())


def _flow_warp_iou(frames_bgr, masks) -> list[float]:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); out = []
    h, w = masks[0].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for i in range(len(masks) - 1):
        a = cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2GRAY); b = cv2.cvtColor(frames_bgr[i + 1], cv2.COLOR_BGR2GRAY)
        fl = dis.calc(b, a, None)
        wm = cv2.remap(masks[i].astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR) > 0.5
        u = (wm | masks[i + 1]).sum()
        if u: out.append(float((wm & masks[i + 1]).sum() / u))
    return out


MASK_WARMUP = 1
ALIGN_TOL = 0.5          # luma levels (block-mean MAD) for "same frame"; scaler rounding measured at ~0.06


def _sig(rgb):
    from travelstudio.vfx.scene.env_runners.sam_runner_sig import align_sig
    return align_sig(rgb)


def check_mask_outputs(names: list, first: int, count: int, frame_source: dict, plan: dict) -> None:
    """Exact frame identity of a mask run, by PARSED frame index (not lexical names: f_9999 < f_10000 numerically):
    the files are exactly frames first..first+count-1 (no pre-roll, duplicate, gap or shift) and the runner's per-frame
    pass map covers exactly those frames with the passes the initialisation plan allows."""
    import re
    idx = []
    for n_ in names:
        m_ = re.fullmatch(r"f_(\d+)\.png", n_)
        if not m_:
            raise RuntimeError(f"unexpected file in mask output: {n_}")
        idx.append(int(m_.group(1)))
    want = set(range(first, first + count))
    if len(idx) != len(set(idx)) or set(idx) != want:
        raise RuntimeError(f"mask frames differ from the range: missing {sorted(want - set(idx))[:5]}, "
                           f"unexpected {sorted(set(idx) - want)[:5]}, duplicates {len(idx) - len(set(idx))}")
    fs = {int(k): v for k, v in frame_source.items()}
    if set(fs) != want:
        raise RuntimeError(f"runner pass map does not cover exactly the range (missing {sorted(want - set(fs))[:5]})")
    W = plan["warmup"]
    for f_, src_ in fs.items():
        if plan["mode"] == "two_pass_reverse":
            ok = src_ == ("pass2_reverse" if f_ < first + W else "pass1_forward")
        elif plan["mode"] == "preroll":
            ok = src_ == "pass1_forward"
        else:
            ok = src_ == ("prompt" if f_ == first else "pass1_forward")
        if not ok:
            raise RuntimeError(f"frame {f_} came from {src_!r}, not what the {plan['mode']} plan allows")


def check_alignment_sig(snap, src, rng, al: dict, first: int, count: int, crop=None) -> dict:
    """Compare the runner's signatures of its first/last KEPT frames with host decodes of frames first-1..first+1 and
    last-1..last+1. aligned: the matching frame is within ALIGN_TOL and clearly closer than its neighbours;
    not_discriminable: neighbours look the same (static content) - reported, not claimed; misaligned: otherwise."""
    out = {"tolerance": ALIGN_TOL}
    for name, f in (("first_kept", first), ("last_kept", first + count - 1)):
        r = np.asarray(al.get(name), np.float32) if al.get(name) is not None else None
        if r is None:
            return {"status": "misaligned", "reason": f"runner reported no signature for {name}"}
        mads = {}
        for g in (f - 1, f, f + 1):
            if 0 <= g < src.frames_total:
                fr_ = next(decode(snap, RangeRef(first=g, count=1, timebase=rng.timebase), pix_fmt="rgb24"))
                if crop:
                    fr_ = fr_[crop[1]:crop[1] + crop[3], crop[0]:crop[0] + crop[2]]
                h = _sig(fr_)
                mads[g - f] = float(np.abs(h - r).mean()) if h.shape == r.shape else float("inf")
        same = mads[0]; nb = min(v for k, v in mads.items() if k != 0) if len(mads) > 1 else None
        if same > ALIGN_TOL:
            out[name] = {"mad_same": round(same, 3), "mad_neighbour": nb and round(nb, 3)}; out["status"] = "misaligned"
            return out
        disc = nb is not None and nb >= max(0.2, 5 * same)          # neighbour clearly further than the matching frame
        out[name] = {"mad_same": round(same, 3), "mad_neighbour": None if nb is None else round(nb, 3), "discriminable": disc}
    out["status"] = "aligned" if all(out[k]["discriminable"] for k in ("first_kept", "last_kept")) else "not_discriminable"
    return out


def mask_init_plan(first: int, count: int, warmup: int = MASK_WARMUP) -> dict:
    """How SAM is initialised for frames [first, first+count) so that NO kept frame is the (weaker) prompt frame.
      preroll          first >= warmup: decode from first-warmup, prompt there, discard the pre-roll masks
      two_pass_reverse first <  warmup (e.g. a range starting at frame 0): prompt at `first`, forward; then seed a
                       second session with pass 1's propagated mask at first+warmup and propagate BACKWARD to `first`
      none             warmup == 0 (legacy behaviour: the first kept frame IS the prompt frame)
    The prompt points are interpreted on `prompt_frame`."""
    if warmup < 0 or count <= 0:
        raise ValueError("warmup must be >= 0 and count > 0")
    if warmup == 0:
        return {"mode": "none", "warmup": 0, "prompt_frame": first, "decode_first": first, "decode_count": count, "keep_from": 0}
    if first >= warmup:
        return {"mode": "preroll", "warmup": warmup, "prompt_frame": first - warmup, "decode_first": first - warmup,
                "decode_count": count + warmup, "keep_from": warmup}
    if count <= warmup:
        raise ValueError(f"range of {count} frame(s) starting at {first} is too short for a {warmup}-frame two-pass initialisation")
    return {"mode": "two_pass_reverse", "warmup": warmup, "prompt_frame": first, "decode_first": first, "decode_count": count,
            "keep_from": 0}


def produce_mask(path: Path, first: int, count: int, *, positive: list, negative: list, model: str = "sam-small",
                 object_label: str = "object", warmup: int = MASK_WARMUP,
                 cache: Optional[SceneCache] = None) -> tuple[SceneArtifact, bool]:
    cache = cache or SceneCache()
    src = probe(path); rng = validate_range(src, first, count)
    model_dir, ck = checkpoint(model)
    an = AnalyzerRef(name="sam2.1_video", version="runner@2", checkpoint=ck,
                     dependencies={**runner_deps("sam_runner.py"), "code": {**deep_code(produce_mask), **_shared_code()},
                                   "host_libs": _lib_versions()},
                     params={"positive": positive, "negative": negative, "object": object_label,
                             "init": (plan := mask_init_plan(first, count, warmup))},
                     preprocessing={"decode": "ffmpeg select-by-index, autorotate, display size", "model_input": "1024x1024 bilinear, /255, ImageNet mean/std",
                                    "output": "sigmoid probability, full resolution, 8-bit"})
    cm = camera_meta(Path(src.path), src.width, src.height, src.rotation, src.timebase, calibrations=load_calibrations())

    def produce(tmp: Path, snap) -> dict:
        t0 = time.time()
        spec = {"src": snap.path, "first": plan["decode_first"], "count": plan["decode_count"], "w": src.width, "h": src.height,
                "pos": positive, "neg": negative, "out_div": 1,
                "init": {"mode": plan["mode"], "keep_from": plan["keep_from"], "warmup": plan["warmup"]}}
        validate_range(src, plan["decode_first"], plan["decode_count"])
        run = _run_env("sam_runner.py", model_dir, tmp / "masks", spec); _check_env_versions(run)
        (tmp / "masks" / "run.json").rename(tmp / "run.json")
        # exact frame identity: the written masks are EXACTLY f_first .. f_last (no pre-roll, duplicate, gap or shift)
        want = [f"f_{first + i:04d}.png" for i in range(count)]
        check_mask_outputs([p_.name for p_ in (tmp / "masks").iterdir()], first, count, run.get("frame_source", {}), plan)
        if run.get("frames") != plan["decode_count"]:
            raise RuntimeError(f"runner decoded {run.get('frames')} frames, plan needs {plan['decode_count']}")
        # alignment: the runner's first/last KEPT decoded frames must be the host's frames `first` / `first+count-1`
        alignment = check_alignment_sig(snap, src, rng, run.get("alignment_sig") or {}, first, count)
        if alignment["status"] == "misaligned":
            raise RuntimeError(f"mask frames are not aligned with the source range: {alignment}")
        src_of = run.get("frame_source", {})
        ms = [cv2.imread(str(tmp / "masks" / n_), 0) for n_ in want]
        half = [cv2.resize(m, (src.width // 2, src.height // 2), interpolation=cv2.INTER_AREA) > 127 for m in ms]
        fr = list(decode(snap, rng, width=src.width // 2, height=src.height // 2, pix_fmt="bgr24"))
        stab = _flow_warp_iou(fr, half); area = np.array([m.mean() for m in half])
        # per-frame matte quality: share of undecided pixels (0.2 < p < 0.8). E2-C: the PROMPT frame's output is
        # systematically weaker (reel 4 SAM-L 11.3% vs 2.5% median; reel 2 SAM-S 0.69% vs 0.16%).
        unc = np.array([float(((m > 51) & (m < 204)).mean()) for m in ms])
        weak = [int(first + i) for i in np.nonzero(unc > 2 * max(float(np.median(unc)), 1e-4))[0]]
        lost = [first + i for i, a in enumerate(area) if a < 1e-4]
        conf = float(np.clip(np.median(stab) if stab else 0.0, 0, 1)) * (0.5 if lost else 1.0)
        fails = [f"object absent/lost in {len(lost)} frame(s): {lost[:10]}"] if lost else []
        if weak:
            fails.append(f"weak matte on frame(s) {weak[:10]} (undecided pixels > 2x the median {np.median(unc):.2%})"
                         + (f"; initialisation {plan['mode']} did not fully settle the first kept frame" if first in weak else
                            "; inspect these frames"))
        if stab and np.percentile(stab, 10) < 0.85:
            fails.append(f"unstable mask: 10th-percentile flow-warped IoU {np.percentile(stab, 10):.2f} < 0.85")
        return {"outputs": [("masks", "masks", "png8 sequence"), ("run.json", "runner_log", "json")],
                "confidence": round(conf, 3),
                "uncertainty": {"temporal_warp_iou_median": float(np.median(stab)) if stab else None,
                                "undecided_frac_median": round(float(np.median(unc)), 4),
                                "undecided_frac_first_kept": round(float(unc[0]), 4),
                                "weak_frames": weak, "init": plan, "frame_source_counts": {k_: list(src_of.values()).count(k_) for k_ in set(src_of.values())},
                                "alignment": alignment,
                                "temporal_warp_iou_p10": float(np.percentile(stab, 10)) if stab else None,
                                "area_frac_median": float(np.median(area)), "area_frac_min": float(area.min()), "area_frac_max": float(area.max())},
                "limitations": [f"probability matte from point prompts on frame {plan['prompt_frame']} ({plan['mode']} initialisation); "
                                "edges are model-resolution (1024 px) upsampled",
                                "the prompt frame's matte is weaker than propagated frames: the initialisation keeps it out of the outputs",
                                "motion-blurred and sub-pixel thin structures are not validated (benchmark: SAM-L better on architecture)"],
                "failures": fails, "range_anchor": anchors(snap, rng),
                "performance": {"runtime_s": round(time.time() - t0, 2), "peak_rss_mb": run["peak_rss_mb"], "mps_peak_mb": run.get("mps_driver_mb"),
                                "swap_mb_before": run["swap_mb_before"], "swap_mb_after": run["swap_mb_after"], "device": run["device"]}}
    return cache.get_or_create("mask", src, rng, an, produce, camera=cm)


def produce_depth(path: Path, first: int, count: int, *, model: str = "depth-small",
                  cache: Optional[SceneCache] = None) -> tuple[SceneArtifact, bool]:
    cache = cache or SceneCache()
    src = probe(path); rng = validate_range(src, first, count)
    model_dir, ck = checkpoint(model)
    an = AnalyzerRef(name="depth_anything_v2", version="runner@2", checkpoint=ck,
                     dependencies={**runner_deps("depth_runner.py", "sam_runner.py"), "code": {**deep_code(produce_depth), **_shared_code()},
                                   "host_libs": _lib_versions()},
                     params={"input_size": 518},
                     preprocessing={"decode": "ffmpeg select-by-index, autorotate, display size", "processor": "DPT slow (PIL), 518 px",
                                    "output": "relative inverse depth, bicubic to half resolution"})
    cm = camera_meta(Path(src.path), src.width, src.height, src.rotation, src.timebase, calibrations=load_calibrations())

    def produce(tmp: Path, snap) -> dict:
        t0 = time.time()
        spec = {"src": snap.path, "first": first, "count": count, "w": src.width, "h": src.height}
        run = _run_env("depth_runner.py", model_dir, tmp / "depth", spec); _check_env_versions(run)
        (tmp / "depth" / "run.json").rename(tmp / "run.json")
        (tmp / "depth_raw").mkdir()
        for p in sorted((tmp / "depth").glob("raw_*.npy")):
            p.rename(tmp / "depth_raw" / p.name)
        D = [np.load(tmp / "depth_raw" / f"raw_{first + i:04d}.npy").astype(np.float32) for i in range(count)]
        h, w = D[0].shape
        fr = list(decode(snap, rng, width=w, height=h, pix_fmt="bgr24"))
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); fl_err = []
        for i in range(count - 1):
            a = cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY); b = cv2.cvtColor(fr[i + 1], cv2.COLOR_BGR2GRAY)
            fl = dis.calc(a, b, None)
            dw = cv2.remap(D[i + 1], gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR)
            A = np.c_[dw.ravel(), np.ones(dw.size)]; coef, *_ = np.linalg.lstsq(A, D[i].ravel(), rcond=None)
            rngv = np.percentile(D[i], 95) - np.percentile(D[i], 5)
            fl_err.append(float(np.median(np.abs(A @ coef - D[i].ravel())) / max(rngv, 1e-6)))
        med = float(np.median(fl_err)) if fl_err else None
        conf = None if med is None else round(float(np.clip(1 - med / 0.05, 0, 1)), 3)   # 5% flicker -> 0
        fails = [f"temporal flicker {med:.1%} of depth range (median) > 2%"] if med is not None and med > 0.02 else []
        return {"outputs": [("depth", "depth_png16", "png16 sequence (per-frame min-max)"), ("depth_raw", "depth_raw", "npy float16"),
                            ("run.json", "runner_log", "json")],
                "confidence": conf,
                "uncertainty": {"temporal_flicker_median": med, "temporal_flicker_p90": float(np.percentile(fl_err, 90)) if fl_err else None},
                "limitations": ["relative inverse depth, affine-ambiguous per frame; NOT metric distance",
                                "use for layer ordering / occlusion cues; NOT a standalone matte (benchmark: taxi depth-key IoU 0.71)",
                                "unreliable on water, smoke, glass and sky (no geometry)"],
                "failures": fails, "range_anchor": anchors(snap, rng),
                "performance": {"runtime_s": round(time.time() - t0, 2), "peak_rss_mb": run["peak_rss_mb"], "mps_peak_mb": run.get("mps_driver_mb"),
                                "swap_mb_before": run["swap_mb_before"], "swap_mb_after": run["swap_mb_after"], "device": run["device"]}}
    return cache.get_or_create("depth", src, rng, an, produce, camera=cm)


# ---------------------------------------------------------------------------------------------------------------
def calibration_analyzer(cm: CameraMeta, gaps=(10, 20, 40)) -> AnalyzerRef:
    """The calibration OUTPUT depends on catalog-derived inputs (the metadata focal length it is compared against and
    the recording mode it is filed under), so they are key dependencies here - unlike camera/mask/depth, whose outputs
    do not read them."""
    from travelstudio.vfx.scene import calibration as CAL
    params = CAM.Params()
    return AnalyzerRef(name="rotation_selfcal", version=f"{CAL.VERSION}+{CAM.VERSION}",
                       params={"gaps": list(gaps), "f_range_over_h": list(CAL.F_RANGE), "k1_range": list(CAL.K1_RANGE),
                               "min_rot_deg": CAL.MIN_ROT_DEG, "max_rel_interval": CAL.MAX_REL_INTERVAL,
                               "max_test_resid_px": CAL.MAX_TEST_RESID_PX, "rigid_cell_max": CAM.RIGID_CELL_MAX},
                       preprocessing={"decode": "ffmpeg select-by-index, autorotate, gray", "long_edge": params.long_edge},
                       dependencies={"libs": _lib_versions(), "code": {**code_digest(CAL, CAM), **deep_code(produce_calibration), **_shared_code()},
                                     "catalog": {"focal_35mm_metadata": cm.focal_35mm_metadata,
                                                                          "recording_mode": cm.recording_mode}})


def produce_calibration(path: Path, first: int, count: int, *, cache: Optional[SceneCache] = None,
                        gaps=(10, 20, 40)) -> tuple[SceneArtifact, bool]:
    """Rotation self-calibration of ONE clip range (see calibration.py). The result applies to this clip's recording
    mode only, and only if status == "calibrated"; mode-level acceptance needs agreement across clips (calibrate_modes)."""
    from travelstudio.vfx.scene import calibration as CAL
    cache = cache or SceneCache()
    src = probe(path); rng = validate_range(src, first, count)
    params = CAM.Params()
    cm = camera_meta(Path(src.path), src.width, src.height, src.rotation, src.timebase)
    an = calibration_analyzer(cm, gaps)

    def produce(tmp: Path, snap) -> dict:
        t0 = time.time()
        rep, it = CAM.analyse(Path(snap.path), first, count, params, return_internals=True)
        aw, ah = rep.analysis_size; imap = it["indep_map"]
        def rigid(tid, x, y):
            if imap is None: return True
            r = min(int(y / ah * imap.shape[0]), imap.shape[0] - 1); c = min(int(x / aw * imap.shape[1]), imap.shape[1] - 1)
            return imap[r, c] <= CAM.RIGID_CELL_MAX
        pairs = CAL.pairs_from_tracks(it["tracks"], rigid, gaps=gaps)
        meta_f_over_h = None
        if cm.focal_35mm_metadata:
            meta_f_over_h = float(cm.focal_35mm_metadata) / 43.2666 * math.hypot(aw, ah) / ah
        r = CAL.calibrate_pairs(pairs, (aw, ah), metadata_f_over_h=meta_f_over_h)
        d = CAL.to_dict(r)
        d.update({"recording_mode": cm.recording_mode, "metadata_f35_mm": cm.focal_35mm_metadata,
                  "metadata_f_over_h": meta_f_over_h, "full_res_f_px": (r.f_over_h * src.height) if r.f_over_h else None,
                  "camera_assessment": rep.summary["assessment"],
                  "independent_motion_frac_median": rep.summary["indep_motion_frac_median"]})
        (tmp / "calibration.json").write_text(json.dumps(d, indent=1, default=float))
        conf = 0.0 if r.status != "calibrated" else round(float(np.clip(1 - (r.rel_interval or 1) / CAL.MAX_REL_INTERVAL * 0.5, 0, 1)), 3)
        return {"outputs": [("calibration.json", "calibration", "json")], "confidence": conf,
                "uncertainty": {"f_interval_over_h": r.f_interval_over_h, "rel_interval": r.rel_interval,
                                "test_resid_px": r.test_resid_px, "test_resid_at_metadata_px": r.test_resid_at_metadata_px,
                                "max_rotation_deg": r.max_rotation_deg},
                "limitations": ["principal point assumed at the image centre, square pixels, one radial term",
                                "valid only for this recording mode (device|lens|crop|resolution|rotation|fps)",
                                "translation / electronic stabilisation / rolling shutter are not modelled (they raise the residual)"],
                "failures": r.reasons, "range_anchor": anchors(snap, rng),
                "performance": {"runtime_s": round(time.time() - t0, 2), "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "device": "cpu"}}
    return cache.get_or_create("calibration", src, rng, an, produce, camera=cm)


# ---------------------------------------------------------------------------------------------------------------
def _boundary_jitter(grays, probs) -> list:
    """flow-compensated boundary jitter per frame (px): |warp(m[t-1]) XOR m[t]| in an 8 px band / boundary length"""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = probs[0].shape; gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); out = []
    for t in range(1, len(probs)):
        m0 = probs[t - 1] > 127; m1 = probs[t] > 127
        fl = dis.calc(grays[t], grays[t - 1], None)
        wm = cv2.remap(m0.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR) > 0.5
        edge = cv2.morphologyEx(m1.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        band = cv2.dilate(edge.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        out.append(float((wm ^ m1)[band].sum() / max(edge.sum(), 1)))
    return out


def produce_matte_refined(path: Path, first: int, count: int, *, mask_key: str, radius: int = None, eps: float = None,
                          band: int = None, cache: Optional[SceneCache] = None) -> tuple[SceneArtifact, bool]:
    """Edge-aware refinement (guided filter, plate luma as guide) of an EXISTING SAM mask artifact (no new model)."""
    from travelstudio.vfx.scene import matte_refine as MR
    cache = cache or SceneCache()
    src = probe(path); rng = validate_range(src, first, count)
    md = cache.entry_dir("mask", mask_key)
    mart = cache.validate(md)                                        # the mask dependency must be valid (and current)
    if mart.source.sha256 != src.sha256 or not (mart.range.first <= first and first + count <= mart.range.first + mart.range.count):
        raise ValueError(f"mask artifact {mask_key[:12]} does not cover {src.file} {first}+{count}")
    r_, e_, b_ = radius or MR.RADIUS, eps or MR.EPS, band or MR.BAND
    an = AnalyzerRef(name="matte_refine_guided", version="1", params={"radius": r_, "eps": e_, "band": b_},
                     preprocessing={"guide": "plate luma, full resolution", "decode": "ffmpeg select-by-index, autorotate"},
                     dependencies={"mask_artifact": mask_key, "code": {**code_digest(MR), **deep_code(produce_matte_refined), **_shared_code()},
                                   "libs": _lib_versions()})
    cm = camera_meta(Path(src.path), src.width, src.height, src.rotation, src.timebase, calibrations=load_calibrations())

    def produce(tmp: Path, snap) -> dict:
        t0 = time.time()
        grays = list(decode(snap, rng, pix_fmt="gray"))
        raw = [cv2.imread(str(md / "masks" / f"f_{first + i:04d}.png"), 0) for i in range(count)]
        if any(x is None for x in raw):
            raise RuntimeError("mask artifact is missing frames for this range")
        (tmp / "mattes").mkdir(); ref = []
        for i, (g, p) in enumerate(zip(grays, raw)):
            q = MR.refine(g, p, r_, e_, b_); ref.append(q)
            cv2.imwrite(str(tmp / "mattes" / f"f_{first + i:04d}.png"), q)
        em = lambda probs: {k: round(float(np.median([MR.edge_metrics(g, p)[k] for g, p in zip(grays, probs)])), 3)
                            for k in ("contour_gradient_mean", "contour_on_canny_edge_frac", "transition_width_px")}
        jr, jf = _boundary_jitter(grays, raw), _boundary_jitter(grays, ref)
        log = {"raw": {**em(raw), "boundary_jitter_px_median": round(float(np.median(jr)), 3), "boundary_jitter_px_max": round(float(np.max(jr)), 3)},
               "refined": {**em(ref), "boundary_jitter_px_median": round(float(np.median(jf)), 3), "boundary_jitter_px_max": round(float(np.max(jf)), 3)}}
        (tmp / "refine_log.json").write_text(json.dumps(log, indent=1))
        fails = []
        if log["refined"]["boundary_jitter_px_max"] > 1.5 * max(log["raw"]["boundary_jitter_px_max"], 0.1):
            fails.append(f"refinement increases worst boundary jitter ({log['raw']['boundary_jitter_px_max']} -> {log['refined']['boundary_jitter_px_max']} px)")
        return {"outputs": [("mattes", "mattes", "png8 sequence"), ("refine_log.json", "refine_log", "json")],
                "confidence": mart.confidence, "uncertainty": log,
                "limitations": ["edges follow the plate's luma edges; where object and background share luma the refinement cannot separate them",
                                "derived from the SAM mask artifact (its limitations apply); no new model"],
                "failures": fails, "range_anchor": anchors(snap, rng),
                "performance": {"runtime_s": round(time.time() - t0, 2), "device": "cpu"}}
    return cache.get_or_create("matte_refined", src, rng, an, produce, camera=cm)


CROP_MARGIN = 48


def produce_mask_crop(path: Path, first: int, count: int, *, coarse_key: str, model: str = "sam-small", margin: int = CROP_MARGIN,
                      cache: Optional[SceneCache] = None) -> tuple[SceneArtifact, bool]:
    """E2-D edge refinement WITH THE EXISTING MODEL: re-run the same SAM 2.1 checkpoint on a crop around the subject
    (union box of the full-frame mask over the range + margin) so the model sees more pixels of the subject, seeded
    with the full-frame mask at the first frame (two-pass: no kept frame is a prompt output). Pasted back at full
    resolution (outside the crop = 0). Exact frame identity + crop-aware alignment are checked like produce_mask."""
    from travelstudio.vfx.scene import matte_refine as MR
    cache = cache or SceneCache()
    src = probe(path); rng = validate_range(src, first, count)
    cd_ = cache.entry_dir("mask", coarse_key); cart = cache.validate(cd_)
    if cart.source.sha256 != src.sha256 or not (cart.range.first <= first and first + count <= cart.range.first + cart.range.count):
        raise ValueError(f"coarse mask {coarse_key[:12]} does not cover {src.file} {first}+{count}")
    coarse = [cv2.imread(str(cd_ / "masks" / f"f_{first + i:04d}.png"), 0) for i in range(count)]
    ys, xs = np.nonzero(np.max(np.stack([c > 127 for c in coarse]), axis=0))
    # even offsets: ffmpeg's crop on 4:2:0 video rounds odd x/y down to even, which would shift the runner's crop by
    # one pixel against the host's (caught by the alignment check on a synthetic clip)
    x0, y0 = max(int(xs.min()) - margin, 0) // 2 * 2, max(int(ys.min()) - margin, 0) // 2 * 2
    x1, y1 = min(int(xs.max()) + margin, src.width), min(int(ys.max()) + margin, src.height)
    cw, ch = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    crop = [x0, y0, cw, ch]
    model_dir, ck = checkpoint(model)
    plan = {"mode": "two_pass_reverse", "warmup": 1, "prompt_frame": first, "decode_first": first, "decode_count": count, "keep_from": 0}
    if count <= 1:
        raise ValueError("crop refinement needs >= 2 frames")
    an = AnalyzerRef(name="sam2.1_video_crop", version="runner@2", checkpoint=ck,
                     dependencies={**runner_deps("sam_runner.py"), "code": {**deep_code(produce_mask_crop), **_shared_code()},
                                   "host_libs": _lib_versions(), "coarse_mask": coarse_key},
                     params={"crop": crop, "margin": margin, "seed": "coarse mask at the first frame", "init": plan},
                     preprocessing={"decode": "ffmpeg select-by-index, autorotate, crop", "model_input": "crop -> 1024x1024 bilinear",
                                    "output": "sigmoid probability at crop size, pasted into the full frame"})
    cm = camera_meta(Path(src.path), src.width, src.height, src.rotation, src.timebase, calibrations=load_calibrations())

    def produce(tmp: Path, snap) -> dict:
        t0 = time.time()
        seed = tmp.parent / f"{tmp.name}_seed.png"
        cv2.imwrite(str(seed), coarse[0][y0:y0 + ch, x0:x0 + cw])
        spec = {"src": snap.path, "first": first, "count": count, "w": cw, "h": ch, "crop": crop, "pos": [], "neg": [],
                "seed_mask": str(seed), "out_div": 1, "init": {"mode": plan["mode"], "keep_from": 0, "warmup": 1}}
        try:
            run = _run_env("sam_runner.py", model_dir, tmp / "crop", spec); _check_env_versions(run)
        finally:
            seed.unlink(missing_ok=True)
        check_mask_outputs([p_.name for p_ in (tmp / "crop").iterdir() if p_.name != "run.json"], first, count, run.get("frame_source", {}), plan)
        alignment = check_alignment_sig(snap, src, rng, run.get("alignment_sig") or {}, first, count, crop=crop)
        if alignment["status"] == "misaligned":
            raise RuntimeError(f"crop masks not aligned with the source range: {alignment}")
        (tmp / "crop" / "run.json").rename(tmp / "run.json"); (tmp / "masks").mkdir(); ms = []
        for i in range(count):
            c_ = cv2.imread(str(tmp / "crop" / f"f_{first + i:04d}.png"), 0); full = np.zeros((src.height, src.width), np.uint8)
            full[y0:y0 + ch, x0:x0 + cw] = c_; cv2.imwrite(str(tmp / "masks" / f"f_{first + i:04d}.png"), full); ms.append(full)
        import shutil as _sh
        _sh.rmtree(tmp / "crop")
        grays = list(decode(snap, rng, pix_fmt="gray"))
        em = lambda probs: {k: round(float(np.median([MR.edge_metrics(g, p)[k] for g, p in zip(grays, probs)])), 3)
                            for k in ("contour_gradient_mean", "contour_on_canny_edge_frac", "transition_width_px")}
        jc, jr = _boundary_jitter(grays, coarse), _boundary_jitter(grays, ms)
        unc = np.array([float(((m > 51) & (m < 204)).mean()) for m in ms])
        ious = [((a > 127) & (b > 127)).sum() / max(((a > 127) | (b > 127)).sum(), 1) for a, b in zip(ms, coarse)]
        iou = float(np.median(ious)); iou_min = float(np.min(ious)); iou_min_f = int(first + int(np.argmin(ious)))
        log = {"coarse": {**em(coarse), "boundary_jitter_px_median": round(float(np.median(jc)), 3), "boundary_jitter_px_max": round(float(np.max(jc)), 3)},
               "crop_refined": {**em(ms), "boundary_jitter_px_median": round(float(np.median(jr)), 3), "boundary_jitter_px_max": round(float(np.max(jr)), 3)},
               "iou_vs_coarse_median": round(iou, 4), "iou_vs_coarse_min": round(iou_min, 4), "iou_vs_coarse_min_frame": iou_min_f, "crop": crop, "effective_scale_vs_full": round(1024 / max(cw, ch) / (1024 / max(src.width, src.height)), 3),
               "alignment": alignment, "undecided_frac_median": round(float(np.median(unc)), 5)}
        fails = []
        if iou < 0.9:
            fails.append(f"crop run departs from the full-frame mask (median IoU {iou:.3f} < 0.9): inspect")
        if iou_min < 0.8:
            fails.append(f"crop run departs from the full-frame mask on frame {iou_min_f} (IoU {iou_min:.3f} < 0.8): inspect")
        if log["crop_refined"]["boundary_jitter_px_max"] > 1.5 * max(log["coarse"]["boundary_jitter_px_max"], 0.1):
            fails.append("crop run increases worst boundary jitter")
        return {"outputs": [("masks", "masks", "png8 sequence"), ("run.json", "runner_log", "json")], "confidence": round(iou, 3),
                "uncertainty": log, "limitations": ["only the crop is refined; outside the crop the matte is 0",
                                                    "seeded by the full-frame SAM mask; errors in it can persist"],
                "failures": fails, "range_anchor": anchors(snap, rng),
                "performance": {"runtime_s": round(time.time() - t0, 2), "peak_rss_mb": run["peak_rss_mb"], "mps_peak_mb": run.get("mps_driver_mb"),
                                "swap_mb_before": run["swap_mb_before"], "swap_mb_after": run["swap_mb_after"], "device": run["device"]}}
    return cache.get_or_create("mask", src, rng, an, produce, camera=cm)
