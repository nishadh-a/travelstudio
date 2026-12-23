"""signals@2: dense local signals per shot on M2's 2 Hz sample grid, the input of moment detection (M3 T5).

Per sample (the shot's `technical.sample_frames`, i.e. every 15 source frames at 29.97/30 fps): composition change
(HSV-histogram Bhattacharyya distance to the previous sample), luma delta, faces (from the existing M2 face frames, no
re-detection), audio onset + loudness (proxy audio at 10 Hz, aggregated to the grid), speech flag (M2 `segments`
timings only), camera-motion state (M2 motion dx/dy/mag + shake) and salience. Times are exact rationals on the
shot's source rate. Everything is deterministic: same inputs -> byte-identical artifact.

Conventions
* A sample at time t_k describes the interval (t_{k-1}, t_k]: composition change, luma delta and audio onset are
  differences ending at t_k, so a peak at k means "something changed since the previous sample".
* The first sample of a shot has comp_change = luma_delta = audio_onset = 0 (no predecessor); its loudness uses the
  following half second.
* The face payload carries a largest-face area but no box, so `face_centroid` is None in signals@1 (no re-detection).
* Loudness is unweighted power in dB re full scale (not K-weighted LUFS): it is only compared within a shot.
"""
from __future__ import annotations

import json
import logging
from fractions import Fraction
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from travelstudio.analysis.frames import iter_frames, read_audio, sample_step
from travelstudio.catalog import db
from travelstudio.core.atomic import atomic_output, cleanup_partials, exclusive_lock
from travelstudio.core.jobs import JobRunner, inputs_hash
from travelstudio.core.models import AssetKind, AssetStatus
from travelstudio.core.project import ProjectPaths, load_config
from travelstudio.ingest.pipeline import _proxy_identity, resolve_proxy_path

log = logging.getLogger(__name__)
SIGNALS_RECIPE = "signals@2"
SCHEMA_VERSION = "2.0.0"
MotionState = Literal["static", "pan_tilt", "walk", "shake"]


class SignalsRecipe(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str = SIGNALS_RECIPE
    frame_long_edge: int = 160          # px, long edge of the re-decoded analysis frames
    hist_bins: tuple[int, int, int] = (12, 4, 4)     # H, S, V
    audio_sr: int = 16000
    audio_win: int = 1600               # 100 ms hann window, 50% overlap (no frame-edge blind spots)
    audio_hop: int = 800                # 50 ms hop; a frame belongs to a cell when its END falls in the cell
    audio_nfft: int = 2048
    mag_floor: float = 1e-2             # magnitude floor before log10 (keeps codec noise floor from fluttering)
    loudness_frames: int = 7            # momentary power over 7 hops (~400 ms), trailing
    silence_db: float = -90.0
    # motion state, px/frame at M2 flow_long_edge (documented, tunable only via a new recipe version):
    static_mag: float = 0.25            # mean |flow| below this -> static
    coherence_pan: float = 0.6          # |median flow vector| / mean |flow| >= this -> pan_tilt (coherent), else walk
    shake_score: float = 0.5            # shot-level M2 `shake` must reach this ...
    shake_jitter: float = 1.5           # ... and the vector must jump >= this vs BOTH the previous and the next moving sample
    vfr_frames: float = 1.5             # shot is VFR when real pts drift from nominal by more than this many frames


RECIPE = SignalsRecipe()


class SignalSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frame: int = Field(ge=0)
    t: str                                  # exact "num/den" nominal seconds from asset start (frame / rate)
    t_real: float                           # real presentation time (s, 1e-3); == t for non-VFR shots
    comp_change: float
    luma_delta: float
    face_checked: bool
    face_count: int
    face_largest_area: float                # fraction of the frame (0..1)
    face_centroid: Optional[tuple[float, float]] = None
    audio_onset: Optional[float] = None     # None = no audio
    loudness_db: Optional[float] = None
    speech: bool                            # a speech segment overlaps the sample's cell
    speech_start: bool                      # a speech segment starts inside the cell
    motion_state: MotionState               # smoothed (3-sample majority with hysteresis)
    motion_state_raw: MotionState
    salience: float


class ShotSignals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = SCHEMA_VERSION
    recipe: str = SIGNALS_RECIPE
    recipe_params: dict
    shot_id: str
    rate: str
    has_audio: bool
    vfr: bool
    timebase: Optional[str] = None
    samples: list[SignalSample]


# --- pure helpers -------------------------------------------------------------------------------------------------
def frame_features(rgb: np.ndarray, recipe: SignalsRecipe = RECIPE) -> tuple[np.ndarray, float]:
    """(normalised HSV histogram, mean luma 0..255) of one small RGB frame."""
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hb, sb, vb = recipe.hist_bins
    h = cv2.calcHist([hsv], [0, 1, 2], None, [hb, sb, vb], [0, 180, 0, 256, 0, 256]).astype(np.float32).ravel()
    h /= max(float(h.sum()), 1.0)
    return h, float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean())


def comp_distance(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def extract_features(proxy: Path, rate: Fraction, frames, recipe: SignalsRecipe = RECIPE, ffmpeg: str = "ffmpeg",
                     n_frames: Optional[int] = None) -> dict:
    """Decode the wanted frames (one streaming pass) -> {frame: (hist, luma)}."""
    frames = sorted(set(int(f) for f in frames))
    if not frames:
        return {}
    step = sample_step(rate, 2)
    extras = [f for f in frames if f % step]
    want = set(frames)
    out = {}
    for idx, rgb in iter_frames(proxy, n_frames or frames[-1] + 1, step, extras, pairs=False, long_edge=recipe.frame_long_edge,
                                ffmpeg=ffmpeg):
        if idx in want:
            out[idx] = frame_features(rgb, recipe)
    return out


def audio_frame_features(audio: np.ndarray, recipe: SignalsRecipe = RECIPE) -> tuple[np.ndarray, np.ndarray]:
    """Per frame j (window [j*hop, j*hop+win)): (onset strength, trailing momentary loudness dB).
    Onset = mean over bins of the positive rise of log10 magnitude vs frame j-1 (positive spectral flux)."""
    win, hop, nfft = recipe.audio_win, recipe.audio_hop, recipe.audio_nfft
    if len(audio) < win:
        return np.zeros(0), np.zeros(0)
    n = (len(audio) - win) // hop + 1
    x = np.lib.stride_tricks.sliding_window_view(audio.astype(np.float64), win)[::hop][:n]
    mag = np.abs(np.fft.rfft(x * np.hanning(win), nfft, axis=1))
    logm = np.log10(np.maximum(mag, recipe.mag_floor))
    onset = np.zeros(n)
    onset[1:] = np.maximum(logm[1:] - logm[:-1], 0.0).mean(axis=1)
    power = (x ** 2).mean(axis=1)
    k = recipe.loudness_frames
    csum = np.concatenate([[0.0], np.cumsum(power)])
    lo = np.maximum(np.arange(n) + 1 - k, 0)
    mom = (csum[np.arange(n) + 1] - csum[lo]) / (np.arange(n) + 1 - lo)
    loud = np.maximum(10 * np.log10(np.maximum(mom, 1e-12)), recipe.silence_db)
    return onset, loud


def probe_pts(proxy: Path, ffprobe: str = "ffprobe", expected_frames: Optional[int] = None) -> tuple[list[float], Optional[str]]:
    """Real presentation time (s) of every video frame in display order, plus the stream time base ("1/600")."""
    import subprocess
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=time_base:packet=pts_time", "-of", "json", str(proxy)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe pts failed: {r.stderr[-300:]}")
    d = json.loads(r.stdout)
    pts = sorted(v for v in (float(p["pts_time"]) for p in d.get("packets", []) if p.get("pts_time") not in (None, "N/A"))
                 if v >= 0)                                  # negative pts = edit-list discarded packets
    if expected_frames is not None and len(pts) != expected_frames:
        log.warning("probe_pts %s: %d packets with pts, expected %d frames (timing falls back to nominal where short)",
                    Path(proxy).name, len(pts), expected_frames)
    tb = (d.get("streams") or [{}])[0].get("time_base")
    return pts, tb


def cell_bounds(real: list[float], start: float, end: float) -> list[tuple[float, float, bool]]:
    """(lo, hi, forward) real-time cell per sample, clamped to [start, end]. See module docstring."""
    K, out = len(real), []
    for k, r in enumerate(real):
        lo, hi, fwd = (real[k - 1] if k else start), r, False
        if k == 0 and hi - lo < 1e-9:
            lo, hi, fwd = r, (real[1] if K > 1 else end), True
        if k == K - 1:
            hi = end
        lo, hi = max(lo, start), min(hi, end)
        out.append((lo, max(hi, lo), fwd))
    return out


def motion_states_raw(frames: list[int], motion, shake: Optional[float], recipe: SignalsRecipe = RECIPE) -> list[str]:
    """static / pan_tilt / walk / shake per sample from M2 flow. A sample without a flow vector (the last one) repeats
    the previous state. shake needs the shot-level M2 shake score AND an oscillation: the vector must jump >=
    shake_jitter against both neighbouring moving samples (a pan following a walk jumps only against one side)."""
    by = {m.frame: m for m in motion}
    moving = lambda m: m is not None and m.mag >= recipe.static_mag
    out = []
    for k, f in enumerate(frames):
        m = by.get(f)
        if m is None:
            out.append(out[-1] if out else "static")
            continue
        prev = by.get(frames[k - 1]) if k else None
        nxt = by.get(frames[k + 1]) if k + 1 < len(frames) else None
        jp = float(np.hypot(m.dx - prev.dx, m.dy - prev.dy)) if moving(prev) else 0.0
        jn = float(np.hypot(m.dx - nxt.dx, m.dy - nxt.dy)) if moving(nxt) else 0.0
        if m.mag < recipe.static_mag:
            st = "static"
        elif (shake or 0.0) >= recipe.shake_score and min(jp, jn) >= recipe.shake_jitter:
            st = "shake"
        elif float(np.hypot(m.dx, m.dy)) / max(m.mag, 1e-9) >= recipe.coherence_pan:
            st = "pan_tilt"
        else:
            st = "walk"
        out.append(st)
    return out


def smooth_states(raw: list[str]) -> list[str]:
    """3-sample majority; a window without a majority (ties at the edges) keeps the previous smoothed state."""
    out = []
    for k in range(len(raw)):
        w = raw[max(0, k - 1): k + 2]
        best = max(set(w), key=lambda s: (w.count(s), s == (out[-1] if out else raw[0])))
        out.append(best if w.count(best) * 2 > len(w) else (out[-1] if out else raw[0]))
    return out


def motion_states(frames, motion, shake, recipe: SignalsRecipe = RECIPE) -> list[str]:
    return smooth_states(motion_states_raw(frames, motion, shake, recipe))


def _fr(frame: int, rate: Fraction) -> Fraction:
    return Fraction(frame) / rate


def _r(x: float, nd: int = 5) -> float:
    return round(float(x), nd)


def compute_signals(shot, proxy_path, technical, faces, speech, salience, recipe: SignalsRecipe = RECIPE, *,
                    features: Optional[dict] = None, audio: Optional[np.ndarray] = None, audio_loaded: bool = False,
                    pts: Optional[list] = None, timebase: Optional[str] = None, ffmpeg: str = "ffmpeg",
                    ffprobe: str = "ffprobe") -> ShotSignals:
    """Pure apart from decoding. `technical` etc. are the M2 payloads (faces/speech/salience may be None).
    `features`/`audio`/`pts` let a caller share one decode / probe across a whole asset."""
    rate = Fraction(shot.rate)
    frames = [int(f) for f in technical.sample_frames if shot.src_in <= f < shot.src_out]
    if pts is None:
        pts, timebase = probe_pts(Path(proxy_path), ffprobe)
    if features is None:
        features = extract_features(Path(proxy_path), rate, frames, recipe, ffmpeg, n_frames=len(pts) or None)
    if not audio_loaded and technical.has_audio:
        audio = read_audio(Path(proxy_path), recipe.audio_sr, ffmpeg)
    nominal = lambda n: float(Fraction(n) / rate)
    vfr = False
    tol = recipe.vfr_frames / float(rate)
    if frames and len(pts) >= shot.src_out:
        span = np.arange(shot.src_in, shot.src_out)
        dev = (np.asarray(pts)[span] - pts[shot.src_in]) - (span - shot.src_in) / float(rate)
        vfr = bool(np.abs(dev).max() > tol or abs(pts[shot.src_in] - nominal(shot.src_in)) > tol)   # drift or offset
    elif frames:
        log.warning("%s: %d pts for shot ending at frame %d; using nominal timing", shot.shot_id, len(pts), shot.src_out)
    if vfr:
        real_of = lambda n: float(pts[n])
        start = float(pts[shot.src_in])
        end = float(pts[shot.src_out]) if len(pts) > shot.src_out else float(pts[shot.src_out - 1]) + 1 / float(rate)
    else:
        real_of, start, end = nominal, nominal(shot.src_in), nominal(shot.src_out)
    real = [real_of(f) for f in frames]
    cells = cell_bounds(real, start, end)

    on = loud = None
    if audio is not None and frames:
        sl = audio[max(0, int(start * recipe.audio_sr)): max(0, int(end * recipe.audio_sr))]
        on, loud = audio_frame_features(sl, recipe)
    sr, win, hop = recipe.audio_sr, recipe.audio_win, recipe.audio_hop
    face = {f.frame: f for f in (faces.frames if faces else [])}
    segs = [(g.start, g.end) for g in (speech.segments if speech else [])]
    sal = dict(zip(salience.candidate_frames, salience.scores)) if salience else {}
    raw = motion_states_raw(frames, technical.motion, technical.shake, recipe)
    smooth = smooth_states(raw)
    samples = []
    for k, f in enumerate(frames):
        lo, hi, fwd = cells[k]
        if k > 0 and f in features and frames[k - 1] in features:
            comp = comp_distance(features[frames[k - 1]][0], features[f][0])
            dl = features[f][1] - features[frames[k - 1]][1]
        else:
            comp = dl = 0.0
        onset = ldb = None
        if on is not None and len(on):
            # frame j ends at (j*hop+win)/sr (relative to shot start); it belongs to the cell when that end is in (lo, hi]
            j0 = int(np.floor(((lo - start) * sr - win) / hop + 1e-9)) + 1
            j1 = int(np.floor(((hi - start) * sr - win) / hop + 1e-9))
            idx = np.arange(max(j0, 0), min(j1 + 1, len(on)))
            if not idx.size:
                idx = np.array([min(max(j1, 0), len(on) - 1)])
            onset = 0.0 if fwd else float(on[idx].max())
            ldb = float(loud[idx].mean())
        ff = face.get(f)
        fc = bool(ff and ff.checked and ff.error is None)
        r = real[k]
        samples.append(SignalSample(
            frame=f, t=_frac(Fraction(f) / rate),
            t_real=round(r, 3), comp_change=_r(comp), luma_delta=_r(dl),
            face_checked=fc, face_count=int(ff.count) if fc else 0,
            face_largest_area=_r(ff.largest_area_pct / 100.0) if fc else 0.0,
            audio_onset=None if onset is None else _r(onset), loudness_db=None if ldb is None else _r(ldb, 3),
            speech=any((a < hi and b > lo) or a <= r < b for a, b in segs),
            speech_start=any(lo < a <= hi for a, b in segs),
            motion_state=smooth[k], motion_state_raw=raw[k], salience=_r(sal.get(f, 0.0), 4)))
    return ShotSignals(recipe=recipe.id, recipe_params=recipe.model_dump(mode="json"), shot_id=shot.shot_id,
                       rate=_frac(rate), has_audio=audio is not None, vfr=vfr, timebase=timebase, samples=samples)


def _frac(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def dumps(sig: ShotSignals) -> str:
    return json.dumps(sig.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def artifact_path(paths: ProjectPaths, shot_id: str) -> Path:
    return paths.root / "analysis" / "signals" / (shot_id.replace(":", "_") + ".json")


def load_signals(paths: ProjectPaths, shot_id: str) -> ShotSignals | None:
    p = artifact_path(paths, shot_id)
    return ShotSignals.model_validate_json(p.read_text()) if p.exists() else None


# --- job stage ----------------------------------------------------------------------------------------------------
def _payloads(conn, shot_id):
    out = []
    for kind in ("technical", "faces", "speech", "salience"):
        a = db.get_analysis(conn, shot_id, kind)
        out.append(a.payload if a else None)
    return out


def _digest(p) -> str | None:
    return inputs_hash(p.model_dump(mode="json")) if p is not None else None


def signals_hash(conn, asset, shots, recipe: SignalsRecipe = RECIPE) -> str:
    return inputs_hash(_proxy_identity(db.get_proxy(conn, asset.asset_id)), recipe.model_dump(mode="json"),
                       [[s.model_dump(mode="json")] + [_digest(p) for p in _payloads(conn, s.shot_id)] for s in shots])


def run_signals(root, log=lambda m: None, recipe: SignalsRecipe = RECIPE) -> dict:
    """Compute signals@1 for every analysed video shot. Job per asset (one decode shared by its shots); never touches
    other stages' jobs or artifacts. Returns {"executed", "skipped", "failed", "shots"}."""
    paths = ProjectPaths(Path(root))
    with exclusive_lock(paths.root / "catalog" / ".lock"):
        cfg = load_config(paths.config)
        ffmpeg, ffprobe = cfg.tools.ffmpeg, cfg.tools.ffprobe
        conn = db.connect(paths.db)
        cleanup_partials(paths.root)
        runner = JobRunner(conn)
        runner.recover_interrupted()
        n_shots = 0
        for a in db.all_assets(conn):
            if a.status is not AssetStatus.OK or a.kind is not AssetKind.VIDEO or not a.frame_count or not a.rate:
                continue
            shots = [s for s in db.shots_for(conn, a.asset_id) if db.get_analysis(conn, s.shot_id, "technical")]
            if not shots:
                continue
            proxy = resolve_proxy_path(conn, db.get_proxy(conn, a.asset_id))
            if proxy is None or not proxy.exists():
                db.add_error(conn, "signals", a.asset_id, None, "proxy missing")
                continue
            h = signals_hash(conn, a, shots, recipe)
            n_shots += len(shots)

            def work(a=a, shots=shots, proxy=proxy):
                pl = {s.shot_id: _payloads(conn, s.shot_id) for s in shots}
                rate = Fraction(a.rate)
                frames = sorted({f for s in shots for f in pl[s.shot_id][0].sample_frames if s.src_in <= f < s.src_out})
                feats = extract_features(proxy, rate, frames, recipe, ffmpeg, n_frames=int(a.frame_count))
                has_audio = any(pl[s.shot_id][0].has_audio for s in shots)
                audio = read_audio(proxy, recipe.audio_sr, ffmpeg) if has_audio else None
                pts, tb = probe_pts(proxy, ffprobe, int(a.frame_count))
                written = []
                for s in shots:
                    t, f, sp, sa = pl[s.shot_id]
                    sig = compute_signals(s, proxy, t, f, sp, sa, recipe, features=feats, audio=audio,
                                          audio_loaded=True, pts=pts, timebase=tb, ffmpeg=ffmpeg)
                    out = artifact_path(paths, s.shot_id)
                    with atomic_output(out) as tmp:
                        tmp.write_text(dumps(sig))
                    written.append(str(out))
                return {"paths": written}

            o = runner.run("signals", a.asset_id, recipe.id, work, inputs_hash=h)
            if o.status == "skipped" and not all(Path(p).exists() for p in (o.outputs or {}).get("paths", [])):
                conn.execute("DELETE FROM jobs WHERE stage=? AND job_key=? AND recipe_version=?",
                             ("signals", a.asset_id, recipe.id))
                o = runner.run("signals", a.asset_id, recipe.id, work, inputs_hash=h)
            if o.status == "failed":
                db.add_error(conn, "signals", a.asset_id, None, (o.error or "failed").splitlines()[0])
            log(f"signals {a.asset_id[-8:]}: {o.status}")
        return {"executed": runner.executed, "skipped": runner.skipped, "failed": runner.failed, "shots": n_shots}
