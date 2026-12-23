"""E2 capability A (conventional candidate): camera motion and trackability from real footage, OpenCV only.

What it measures, per frame pair of a source range (decoded at an analysis scale, autorotated):
  - stable feature tracks: Shi-Tomasi corners + pyramidal Lucas-Kanade, kept only if the forward-backward error
    is <= FB_MAX px; re-seeded when too few survive;
  - a RANSAC homography per frame pair (inlier ratio, inlier reprojection RMS) and its similarity decomposition
    (translation, rotation, scale) -> camera trajectory and shake (high-frequency residual of the trajectory);
  - drift: points carried by CHAINED homographies over DRIFT_K frames vs the same points tracked directly;
  - parallax: on tracks that live >= PARALLAX_K frames, the median residual after the best homography vs after the
    best fundamental matrix. A rotation-only / planar shot fits a homography (residual ~ tracking noise); real
    translation + depth leaves a homography residual that an F fit removes -> 3D solve is POSSIBLE (not guaranteed);
  - dense optical flow (DIS): warp consistency (photometric error of frame t warped to t+1) as a flow-quality signal.
What it does NOT do: metric 3D reconstruction, intrinsics recovery or a bundle-adjusted solve. A homography chain is a
2D model; the report says so (feasibility fields), and confidence/failure flags are explicit, never optimistic.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ANALYSIS_LONG_EDGE = 960
MAX_CORNERS, MIN_TRACKS, FB_MAX = 600, 120, 1.0
DRIFT_K, PARALLAX_KS = 30, (15, 30, 60)
RESID_PX, RESID_REL = 1.0, 0.25
RIGID_CELL_MAX = 0.15
JITTER_MAX = 0.35                        # px/frame: median per-step residual vs the camera homography (water sparkle tracks ~7 px)                    # parallax uses only tracks starting in cells moving independently <= 15% of frames          # flow residual vs homography flow counted as independent motion
VERSION = "camera_cv@8"


@dataclass
class Params:
    long_edge: int = ANALYSIS_LONG_EDGE
    max_corners: int = MAX_CORNERS
    min_tracks: int = MIN_TRACKS
    coverage_grid: tuple = (6, 4)            # rows, cols: E2-C - keep tracks over the WHOLE frame, not where they began
    coverage_min: int = 4                    # a cell with fewer live tracks is re-seeded (only where there is texture)
    fb_max: float = FB_MAX
    drift_k: int = DRIFT_K
    parallax_ks: tuple = PARALLAX_KS
    resid_px: float = RESID_PX
    resid_rel: float = RESID_REL
    flow: bool = True


def decode_gray(src: Path, first: int, count: int, long_edge: int):
    """Autorotated decode of frames first..first+count-1 to grayscale at long_edge (originals are only read)."""
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height:stream_side_data=rotation", "-of", "json", str(src)],
                        capture_output=True, text=True, check=True)
    st = json.loads(pr.stdout)["streams"][0]
    w, h = st["width"], st["height"]
    rot = next((abs(int(sd.get("rotation", 0))) for sd in st.get("side_data_list", []) if "rotation" in sd), 0)
    if rot in (90, 270):
        w, h = h, w
    s = long_edge / max(w, h)
    W, H = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-vf",
                          f"select='between(n\\,{first}\\,{first + count - 1})',scale={W}:{H}:flags=area,format=gray",
                          "-vsync", "0", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    for _ in range(count):
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W)
    p.stdout.close(); p.wait()


def _similarity(a: np.ndarray, b: np.ndarray, center: tuple[float, float]):
    """Camera trajectory step from a similarity (rotation + uniform scale + translation) fitted to inlier tracks,
    measured at the IMAGE CENTRE. (v1 read translation from the homography's corner terms, i.e. at the top-left
    origin, where rotation/perspective masquerade as translation: B05 showed -167 px 'vertical' for a horizontal drift.)"""
    M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.LMEDS)
    if M is None:
        return (None,) * 4
    c = np.array([center[0], center[1], 1.0]); q = M @ c
    sx = math.hypot(M[0, 0], M[1, 0]); rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    return float(q[0] - c[0]), float(q[1] - c[1]), rot, sx


@dataclass
class FrameStat:
    t: int
    tracks: int
    fb_median: Optional[float]
    h_inlier_ratio: Optional[float]
    h_rms: Optional[float]
    dx: Optional[float]
    dy: Optional[float]
    rot_deg: Optional[float]
    scale: Optional[float]
    flow_warp_err: Optional[float] = None
    indep_frac: Optional[float] = None        # share of textured pixels whose flow disagrees with the camera homography
    flat_frac: Optional[float] = None         # share of pixels too flat for reliable flow


@dataclass
class CameraReport:
    version: str
    params: dict
    source: str
    first: int
    count: int
    analysis_size: list
    frames: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    indep_map: Optional[list] = None          # coarse (24x?) map: fraction of frames each cell moved independently


def analyse(src: Path, first: int, count: int, params: Params = Params(), return_internals: bool = False):
    t0 = time.time()
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if params.flow else None
    prev = None; pts = None; ids = None; next_id = 0
    tracks: dict[int, list] = {}                     # id -> [(t, x, y)]
    jit: dict[int, list] = {}                        # id -> per-step residual vs that step's homography
    Hs: list[np.ndarray] = []
    stats: list[FrameStat] = []
    acc = None; nacc = 0
    size = None
    for t, g in enumerate(decode_gray(src, first, count, params.long_edge)):
        size = [g.shape[1], g.shape[0]]
        if prev is None:
            prev = g
            pts = cv2.goodFeaturesToTrack(g, params.max_corners, 0.01, 8)
            pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
            ids = np.arange(len(pts)); next_id = len(pts)
            for i, p in zip(ids, pts): tracks[int(i)] = [(0, float(p[0]), float(p[1]))]
            continue
        Hm = None; fbm = inl = rms = None; sim = (None,) * 4
        if len(pts) >= 8:
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts.astype(np.float32), None, **lk)
            p0r, s2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **lk)
            fb = np.linalg.norm(pts - p0r.reshape(-1, 2), axis=1)
            ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (fb <= params.fb_max)
            fbm = float(np.median(fb[s1.ravel() == 1])) if (s1.ravel() == 1).any() else None
            a, b = pts[ok], p1.reshape(-1, 2)[ok]; ids = ids[ok]
            if len(a) >= 8:
                Hm, mask = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                if Hm is not None:
                    m = mask.ravel().astype(bool); inl = float(m.mean())
                    proj = cv2.perspectiveTransform(a[m].reshape(-1, 1, 2), Hm).reshape(-1, 2)
                    rms = float(np.sqrt(((proj - b[m]) ** 2).sum(1).mean())) if m.any() else None
                    if m.sum() >= 6:
                        sim = _similarity(a[m], b[m], (g.shape[1] / 2, g.shape[0] / 2))
                    allp = cv2.perspectiveTransform(a.reshape(-1, 1, 2), Hm).reshape(-1, 2)
                    for i, e in zip(ids, np.linalg.norm(allp - b, axis=1)): jit.setdefault(int(i), []).append(float(e))
            pts = b
            for i, p in zip(ids, pts): tracks[int(i)].append((t, float(p[0]), float(p[1])))
        else:
            pts = np.zeros((0, 2), np.float32); ids = np.zeros(0, int)
        Hs.append(Hm if Hm is not None else np.full((3, 3), np.nan))
        fwe = ind = flat = None
        if dis is not None:
            fl = dis.calc(prev, g, None)
            hh, ww = prev.shape
            gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
            warped = cv2.remap(g, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR)
            fwe = float(np.abs(warped.astype(np.float32) - prev.astype(np.float32)).mean())
            if Hm is not None:
                # independent / non-rigid motion: dense flow minus the flow the camera homography predicts, on textured
                # pixels only (flow in flat sky/water is unreliable and is reported separately as flat_frac)
                P = np.stack([gx, gy, np.ones_like(gx)], -1) @ Hm.T
                hfx = P[..., 0] / P[..., 2] - gx; hfy = P[..., 1] / P[..., 2] - gy
                res = np.hypot(fl[..., 0] - hfx, fl[..., 1] - hfy)
                gm = cv2.magnitude(cv2.Sobel(prev, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(prev, cv2.CV_32F, 0, 1, ksize=3))
                tex = cv2.GaussianBlur(gm, (0, 0), 3) > 12.0
                moving = (res > np.maximum(params.resid_px, params.resid_rel * np.hypot(hfx, hfy))) & tex
                ind = float(moving.sum() / max(tex.sum(), 1)); flat = float(1 - tex.mean())
                cell = cv2.resize(moving.astype(np.float32), (24, int(round(24 * hh / ww))), interpolation=cv2.INTER_AREA)
                acc = cell if acc is None else acc + cell; nacc += 1
        stats.append(FrameStat(t, int(len(pts)), fbm, inl, rms, *sim, flow_warp_err=fwe, indep_frac=ind, flat_frac=flat))
        if params.coverage_grid:                       # coverage re-seeding: newly revealed areas get tracks too
            gr, gc = params.coverage_grid; hh_, ww_ = g.shape; add = []
            for r_ in range(gr):
                for c_ in range(gc):
                    y0, y1 = r_ * hh_ // gr, (r_ + 1) * hh_ // gr; x0, x1 = c_ * ww_ // gc, (c_ + 1) * ww_ // gc
                    inside = int(((pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)).sum()) if len(pts) else 0
                    if inside >= params.coverage_min:
                        continue
                    cm = np.zeros(g.shape, np.uint8); cm[y0:y1, x0:x1] = 255
                    for p in pts: cv2.circle(cm, (int(p[0]), int(p[1])), 8, 0, -1)
                    nw = cv2.goodFeaturesToTrack(g, 2 * params.coverage_min, 0.01, 8, mask=cm)
                    if nw is not None: add.append(nw.reshape(-1, 2))
            if add:
                new = np.vstack(add); nid = np.arange(next_id, next_id + len(new)); next_id += len(new)
                for i, p in zip(nid, new): tracks[int(i)] = [(t, float(p[0]), float(p[1]))]
                pts = np.vstack([pts, new]).astype(np.float32); ids = np.concatenate([ids, nid])
        if len(pts) < params.min_tracks:                # re-seed away from existing tracks
            mask = np.full(g.shape, 255, np.uint8)
            for p in pts: cv2.circle(mask, (int(p[0]), int(p[1])), 8, 0, -1)
            new = cv2.goodFeaturesToTrack(g, params.max_corners - len(pts), 0.01, 8, mask=mask)
            if new is not None:
                new = new.reshape(-1, 2); nid = np.arange(next_id, next_id + len(new)); next_id += len(new)
                for i, p in zip(nid, new): tracks[int(i)] = [(t, float(p[0]), float(p[1]))]
                pts = np.vstack([pts, new]); ids = np.concatenate([ids, nid])
        prev = g
    rep = CameraReport(VERSION, asdict(params), str(src), first, count, size or [0, 0],
                       frames=[asdict(s) for s in stats])
    rep.indep_map = (acc / nacc).round(3).tolist() if nacc else None
    imap = acc / nacc if nacc else None
    def rigid(tid, x, y, _m=imap, _w=(size or [1, 1])[0], _h=(size or [1, 1])[1]):
        """a track counts for the parallax test only if it is temporally coherent (water sparkles jitter) and does not start
        in a cell flagged as independent motion"""
        j = jit.get(tid)
        if not j or float(np.median(j)) > JITTER_MAX:
            return False
        if _m is None:
            return True
        r = min(int(y / _h * _m.shape[0]), _m.shape[0] - 1); c = min(int(x / _w * _m.shape[1]), _m.shape[1] - 1)
        return _m[r, c] <= RIGID_CELL_MAX
    rep.summary = summarise(stats, tracks, Hs, params, size or [1, 1], rigid)
    rep.runtime_s = round(time.time() - t0, 2)
    if return_internals:
        return rep, {"tracks": tracks, "homographies": Hs, "indep_map": imap}
    return rep


def _undistort(p: np.ndarray, k1: float, size) -> np.ndarray:
    """1-parameter radial model about the image centre, normalised by the half-diagonal (approximate inverse)."""
    c = np.array([size[0] / 2, size[1] / 2]); r0 = math.hypot(*c)
    q = (p - c) / r0; r2 = (q ** 2).sum(1, keepdims=True)
    return c + q * (1 + k1 * r2) * r0


def _h_residual_undistorted(a, b, size) -> tuple[float, float]:
    """Smallest homography residual over a radial-distortion grid: a wide lens panning across the frame bends points in a
    way a homography cannot fit and a fundamental matrix partly absorbs (B05 0141 read as 'parallax' before this)."""
    best = (float("inf"), 0.0)
    for k1 in np.linspace(-0.35, 0.35, 15):
        ua, ub = np.float32(_undistort(a, k1, size)), np.float32(_undistort(b, k1, size))
        Hm, _ = cv2.findHomography(ua, ub, cv2.RANSAC, 3.0)
        if Hm is None: continue
        ph = cv2.perspectiveTransform(ua.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        r = float(np.median(np.linalg.norm(ph - ub, axis=1)))
        if r < best[0]: best = (r, float(k1))
    return best


def _chain(Hs, a, b):
    M = np.eye(3)
    for k in range(a, b):                            # Hs[k] maps frame k -> k+1
        if np.isnan(Hs[k]).any():
            return None
        M = Hs[k] @ M
    return M


def summarise(stats, tracks, Hs, params: Params, size, rigid=None) -> dict:
    n = len(stats)
    diag = math.hypot(*size)
    val = lambda k: np.array([getattr(s, k) for s in stats if getattr(s, k) is not None], float)
    tr, fb, inl, rms = val("tracks"), val("fb_median"), val("h_inlier_ratio"), val("h_rms")
    h_fail = sum(1 for s in stats if s.h_inlier_ratio is None) / max(n, 1)
    dx = np.array([s.dx or 0 for s in stats]); dy = np.array([s.dy or 0 for s in stats]); rot = np.array([s.rot_deg or 0 for s in stats])
    cx, cy = np.cumsum(dx), np.cumsum(dy)
    def hf(x):                                       # shake = RMS of trajectory minus a 9-frame moving average
        if len(x) < 10: return None
        k = np.ones(9) / 9; sm = np.convolve(x, k, mode="same"); return float(np.sqrt(((x - sm)[5:-5] ** 2).mean()))
    # drift: chained homography vs direct track positions over DRIFT_K frames
    drift = []
    for tid, tl in tracks.items():
        if len(tl) <= params.drift_k: continue
        for s in range(0, len(tl) - params.drift_k, params.drift_k):
            t0_, x0, y0 = tl[s]; t1_, x1, y1 = tl[s + params.drift_k]
            if t1_ - t0_ != params.drift_k or t0_ < 1: continue
            M = _chain(Hs, t0_ - 1, t1_ - 1)
            if M is None: continue
            q = M @ np.array([x0, y0, 1.0]); q = q[:2] / q[2]
            drift.append(math.hypot(q[0] - x1, q[1] - y1))
    # parallax at several baselines: homography vs fundamental residual on point pairs K frames apart
    par = {}
    for K in params.parallax_ks:
        hres, fres, hund, k1s = [], [], [], []
        for st in range(1, n - K, max(K // 2, 1)):
            a_, b_ = [], []
            for tid, tl in tracks.items():
                d = {t: (x, y) for t, x, y in tl}
                if st in d and st + K in d and (rigid is None or rigid(tid, *d[st])):
                    a_.append(d[st]); b_.append(d[st + K])
            if len(a_) < 30: continue
            a_, b_ = np.float32(a_), np.float32(b_)
            Hm, _ = cv2.findHomography(a_, b_, cv2.RANSAC, 3.0)
            F, _ = cv2.findFundamentalMat(a_, b_, cv2.FM_RANSAC, 1.0, 0.999)
            if Hm is None or F is None or F.shape != (3, 3): continue
            ph = cv2.perspectiveTransform(a_.reshape(-1, 1, 2), Hm).reshape(-1, 2)
            hres.append(float(np.median(np.linalg.norm(ph - b_, axis=1))))
            hu, k1 = _h_residual_undistorted(a_, b_, size); hund.append(hu); k1s.append(k1)
            l = (F @ np.c_[a_, np.ones(len(a_))].T).T
            fd = np.abs((l * np.c_[b_, np.ones(len(b_))]).sum(1)) / np.maximum(np.hypot(l[:, 0], l[:, 1]), 1e-9)
            fres.append(float(np.median(fd)))
        if hres:
            par[K] = {"h_residual_median_px": float(np.median(hres)), "f_residual_median_px": float(np.median(fres)),
                      "h_residual_undistorted_px": float(np.median(hund)), "radial_k1_best": float(np.median(k1s)), "windows": len(hres)}
    all_life = np.array([len(t) for t in tracks.values()])
    life = all_life[all_life >= 2]          # a seed never tracked one step is not a track (coverage seeds on flat/water)
    out = {
        "frames_analysed": n,
        "tracks_median": float(np.median(tr)) if len(tr) else 0.0,
        "track_life_median": float(np.median(life)) if len(life) else 0.0,
        "track_life_p90": float(np.percentile(life, 90)) if len(life) else 0.0,
        "seeds_never_tracked": int((all_life < 2).sum()),
        "fb_error_median_px": float(np.median(fb)) if len(fb) else None,
        "h_inlier_ratio_median": float(np.median(inl)) if len(inl) else None,
        "h_rms_median_px": float(np.median(rms)) if len(rms) else None,
        "h_failed_pairs_frac": round(h_fail, 3),
        "trajectory_px": {"x_total": float(cx[-1]) if n else 0.0, "y_total": float(cy[-1]) if n else 0.0,
                          "rot_total_deg": float(rot.sum()), "path_len": float(np.hypot(dx, dy).sum())},
        "shake_px": {"x": hf(dx), "y": hf(dy)},
        "drift_px_per_%df" % params.drift_k: {"median": float(np.median(drift)) if drift else None,
                                              "p90": float(np.percentile(drift, 90)) if drift else None, "n": len(drift)},
        "parallax": {"by_baseline": {str(k): v for k, v in par.items()}, "best_baseline": max(par) if par else None,
                     "tracks_used": "coherent tracks (per-step residual <= %.2f px) outside independent-motion cells" % JITTER_MAX},
        "indep_motion_frac_median": float(np.median(val("indep_frac"))) if len(val("indep_frac")) else None,
        "indep_motion_frac_p90": float(np.percentile(val("indep_frac"), 90)) if len(val("indep_frac")) else None,
        "flat_frac_median": float(np.median(val("flat_frac"))) if len(val("flat_frac")) else None,
        "flow_warp_err_median": float(np.median(val("flow_warp_err"))) if len(val("flow_warp_err")) else None,
        "analysis_diag_px": round(diag, 1),
    }
    out["assessment"] = assess(out, params)
    return out


def assess(s: dict, params: Params) -> dict:
    """Evidence-based classification; every flag cites the measured value that triggered it."""
    flags, conf = [], 1.0
    if s["tracks_median"] < 60:
        flags.append(f"few stable tracks (median {s['tracks_median']:.0f} < 60)"); conf *= 0.5
    if s["fb_error_median_px"] is not None and s["fb_error_median_px"] > 0.5:
        flags.append(f"noisy tracking (forward-backward median {s['fb_error_median_px']:.2f} px > 0.5)"); conf *= 0.7
    if s["h_failed_pairs_frac"] > 0.05:
        flags.append(f"homography failed on {s['h_failed_pairs_frac']:.0%} of frame pairs"); conf *= 0.5
    if s["h_inlier_ratio_median"] is not None and s["h_inlier_ratio_median"] < 0.6:
        flags.append(f"low homography inlier ratio ({s['h_inlier_ratio_median']:.2f}): independent motion or parallax"); conf *= 0.7
    d = s["drift_px_per_%df" % params.drift_k]["median"]
    if d is not None and d > 3.0:
        flags.append(f"2D model drifts {d:.1f} px over {params.drift_k} frames (median)"); conf *= 0.7
    if s["track_life_p90"] < 15:
        flags.append(f"tracks are short-lived (90th percentile life {s['track_life_p90']:.0f} frames < 15): fast motion, blur or occlusion"); conf *= 0.5
    im = s.get("indep_motion_frac_median")
    if im is not None and im > 0.08:
        flags.append(f"independent / non-rigid motion on {im:.0%} of textured pixels (median; p90 {s['indep_motion_frac_p90']:.0%}): "
                     "water, vehicles or people - exclude them from the camera estimate and from projection"); conf *= 0.8
    fl = s.get("flat_frac_median")
    if fl is not None and fl > 0.5:
        flags.append(f"{fl:.0%} of the frame is too flat for reliable flow (sky, water, haze)")
    bk = s["parallax"]["best_baseline"]
    if bk is None:
        model = "unknown (not enough long tracks for a parallax test)"; solve = "unknown"
    else:
        pv = s["parallax"]["by_baseline"][str(bk)]; hr, fr = pv["h_residual_median_px"], pv["f_residual_median_px"]
        hu, k1 = pv["h_residual_undistorted_px"], pv["radial_k1_best"]
        if hr <= 1.0 or hr < 2 * fr:
            model = f"rotation-only or planar at a {bk}-frame baseline: homography residual {hr:.2f} px vs epipolar {fr:.2f} px"
            solve = "3D solve NOT supported (no measurable parallax); 2D/nodal tracking is appropriate"
        elif hu <= 1.0 or hu < 2 * fr:
            model = (f"lens distortion, not parallax, at a {bk}-frame baseline: homography residual {hr:.2f} px falls to {hu:.2f} px "
                     f"with radial k1={k1:+.2f} (epipolar {fr:.2f} px)")
            solve = "3D solve NOT supported (residual explained by lens distortion); undistort, then 2D/nodal tracking"
        elif (im is not None and im > 0.15) or (fl is not None and fl > 0.5):
            # two-view F absorbs smoothly drifting non-rigid tracks (B05: 399/580 tracks on water sparkles drift ~0.1 px/frame,
            # 6.9 px over 60 f, while the skyline alone fits a homography to 0.11 px) -> never claim parallax on such scenes
            model = (f"INCONCLUSIVE at a {bk}-frame baseline: homography residual {hr:.2f} px vs epipolar {fr:.2f} px, but "
                     f"non-rigid ({im or 0:.0%}) / flat ({fl or 0:.0%}) regions dominate and a two-view test cannot separate "
                     "drifting texture from parallax")
            solve = "unknown: needs a multi-view solver run (Blender libmv / COLMAP) on a masked rigid region"
            conf *= 0.7
        else:
            model = f"parallax present at a {bk}-frame baseline: homography residual {hr:.2f} px vs epipolar {fr:.2f} px"
            solve = "3D camera solve POSSIBLE (needs a solver + validation; not metric without scale)"
    return {"confidence": round(conf, 2), "camera_model": model, "solve_feasibility": solve, "flags": flags,
            "trackable": s["tracks_median"] >= 60 and s["h_failed_pairs_frac"] <= 0.05 and s["track_life_p90"] >= 8}


def write_report(rep: CameraReport, out: Path) -> Path:
    from travelstudio.core.atomic import atomic_output
    with atomic_output(out) as tmp:
        tmp.write_text(json.dumps(asdict(rep), indent=1, default=float))
    return out
