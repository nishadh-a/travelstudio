import json
import subprocess
import wave
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import FF
from tests.unit.test_analyze_pipeline import fake_whisper, ingested  # noqa: F401
from travelstudio.analysis import signals as S
from travelstudio.analysis.pipeline import analyze
from travelstudio.catalog import db
from travelstudio.core.models import make_shot_id
from travelstudio.core.models import (FaceFrame, FacesPayload, MotionSample, SaliencePayload, Shot, SpeechPayload,
                                      SpeechSegment, TechnicalPayload)
from travelstudio.core.project import YUNET_MODEL, ProjectPaths


def _shot(n, rate, src_in=0):
    aid = "sha256:" + "a" * 64
    return Shot(shot_id=make_shot_id(aid, src_in), asset_id=aid, index=0, src_in=src_in, src_out=n, rate=rate,
                boundary_method="whole_clip", recipe_version="shots@1")


def _tech(frames, motion=(), shake=None, has_audio=True):
    return TechnicalPayload(sample_frames=frames, motion=list(motion), shake=shake, has_audio=has_audio)


def _wav(path, a, sr=16000):
    wav = path.with_suffix(".wav")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((a * 32767).astype("<i2").tobytes())
    return wav


def _audio(seconds, clap_at=None, events=(), noise=0.0, sr=16000):
    rng = np.random.default_rng(1)
    a = (rng.uniform(-1, 1, int(sr * (seconds + 1))) * noise).astype(np.float32)
    if clap_at is not None:
        events = list(events) + [(clap_at, 0.01, 0.8)]
    for t, dur, amp in events:
        i = int(round(t * sr))
        a[i:i + int(dur * sr)] += rng.uniform(-amp, amp, int(dur * sr))
    return a


def _two_colour_clip(path, rate="30", seconds=4, switch=2.0, clap_at=None, events=(), noise=0.0):
    """Red then blue (abrupt colour switch, no scene detection involved); optional clap/bursts over silence/noise."""
    n = round(seconds * Fraction(rate))
    wav = _wav(path, _audio(seconds, clap_at, events, noise))
    vf = (f"color=c=red:s=160x288:r={rate}:d={switch}[a];color=c=blue:s=160x288:r={rate}:d={seconds + 1 - switch}[b];"
          f"[a][b]concat=n=2:v=1:a=0,format=yuv420p[v]")
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-filter_complex", vf, "-i", str(wav), "-map", "[v]",
                    "-map", "0:a", "-c:v", "libx264", "-c:a", "aac", "-frames:v", str(n), "-shortest", str(path)],
                   check=True)
    return path


def _vfr_clip(path, clap_at):
    """120 frames: 30 fps for the first 2 s (60 frames), then 15 fps (60 frames, 4 s): real length 6 s, nominal 4 s."""
    wav = _wav(path, _audio(7, clap_at))
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x288:r=30:d=8",
                    "-i", str(wav), "-vf", "setpts='if(lt(N,60),N/(30*TB),(2+(N-60)/15)/TB)'", "-fps_mode", "vfr",
                    "-frames:v", "120", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    return path


def _run(clip, rate="30", n=120, **kw):
    frames = list(range(0, n, 15))
    return S.compute_signals(_shot(n, rate), clip, kw.pop("tech", _tech(frames)), kw.pop("faces", None),
                             kw.pop("speech", None), kw.pop("sal", None)), frames


def test_comp_change_peak_at_colour_switch(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4", switch=2.0)
    sig, frames = _run(clip)
    cc = [s.comp_change for s in sig.samples]
    peak = int(np.argmax(cc))
    assert frames[peak] == 60                         # switch at frame 60 = sample at 2.0 s
    assert cc[peak] > 0.5 and max(c for i, c in enumerate(cc) if i != peak) < 0.05


def test_audio_onset_peak_at_clap(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4", clap_at=1.7)
    sig, frames = _run(clip)
    on = [s.audio_onset for s in sig.samples]
    peak = int(np.argmax(on))
    assert abs(frames[peak] - 1.7 * 30) <= 15       # within one sample
    assert on[peak] > 5 * sorted(on)[-2] and on[peak] > 0.3
    assert sig.has_audio and all(s.loudness_db is not None for s in sig.samples)
    assert max(s.loudness_db for s in sig.samples) == sig.samples[peak].loudness_db


def test_no_audio_gives_none(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4")
    sig, frames = _run(clip, tech=_tech(list(range(0, 120, 15)), has_audio=False))
    assert not sig.has_audio and all(s.audio_onset is None and s.loudness_db is None for s in sig.samples)


def test_motion_state_classification():
    R = S.RECIPE
    mk = lambda f, dx, dy, mag: MotionSample(frame=f, dx=dx, dy=dy, mag=mag)
    m = [mk(0, 0.0, 0.0, 0.05),            # static
         mk(15, 3.0, 0.1, 3.1),            # coherent horizontal -> pan_tilt
         mk(30, 0.2, -0.1, 3.0),           # incoherent magnitude (radial) -> walk
         mk(45, 3.0, 0.1, 3.1),
         mk(60, -3.0, 2.0, 3.8)]
    fr = [0, 15, 30, 45, 60, 75]
    # shaky shot: the oscillating samples (jump against both neighbours) are shake; the last has no next -> pan_tilt
    assert S.motion_states_raw(fr, m, 0.8, R) == ["static", "pan_tilt", "shake", "shake", "pan_tilt", "pan_tilt"]
    # calm shot: no shake state
    assert S.motion_states_raw(fr[:5], m, 0.1, R) == ["static", "pan_tilt", "walk", "pan_tilt", "pan_tilt"]


def test_steady_pan_after_walk_is_not_shake():
    mk = lambda f, dx, dy, mag: MotionSample(frame=f, dx=dx, dy=dy, mag=mag)
    m = [mk(0, 0.2, 0.1, 2.0), mk(15, 0.1, 0.0, 2.0), mk(30, 3.0, 0.0, 3.0), mk(45, 3.0, 0.1, 3.0),
         mk(60, 3.1, 0.0, 3.1)]
    assert "shake" not in S.motion_states_raw([0, 15, 30, 45, 60], m, 0.9, S.RECIPE)


def test_smoothing_removes_flicker_keeps_real_changes():
    sm = S.smooth_states
    assert sm(["pan_tilt", "walk", "pan_tilt", "pan_tilt", "walk", "pan_tilt"]) == ["pan_tilt"] * 6
    out = sm(["static", "static", "pan_tilt", "pan_tilt", "pan_tilt", "static", "static"])
    assert out[0] == "static" and out[3] == "pan_tilt" and out[-1] == "static" and out.count("pan_tilt") >= 2


def _pan_clip(path, rate="30", seconds=4):
    """Textured still image panned right during 1.0-3.0 s only (crop x ramps), static before/after."""
    import cv2
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur((rng.random((288, 400, 3)) * 255).astype(np.uint8), (0, 0), 2.0)
    png = path.with_suffix(".png")
    cv2.imwrite(str(png), img)
    n = round(seconds * Fraction(rate))
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", rate, "-i", str(png), "-vf",
                    "crop=160:288:x='if(lt(t,1),0,if(lt(t,3),(t-1)*60,120))':y=0,format=yuv420p", "-c:v", "libx264",
                    "-qp", "10", "-frames:v", str(n), str(path)], check=True)
    return path


def test_decoded_pan_start_stop_clip():
    import tempfile
    from pathlib import Path
    from travelstudio.analysis.frames import iter_frames
    from travelstudio.analysis.technical import flow_vector
    with tempfile.TemporaryDirectory() as d:
        clip = _pan_clip(Path(d) / "pan.mp4")
        frames = list(range(0, 120, 15))
        motion, pend = [], None
        for idx, rgb in iter_frames(clip, 120, 15, pairs=True, long_edge=288):
            if pend is not None and idx == pend[0] + 1:
                dx, dy, mag = flow_vector(pend[1], rgb, 288)
                motion.append(MotionSample(frame=pend[0], dx=dx, dy=dy, mag=mag))
            pend = (idx, rgb) if idx % 15 == 0 else None
        raw = S.motion_states_raw(frames, motion, 0.0, S.RECIPE)
        sm = S.smooth_states(raw)
        # pan covers t = 1.0..3.0 s = frames 30..90 (flow at frame 90 is already static)
        assert sm == ["static", "static", "pan_tilt", "pan_tilt", "pan_tilt", "pan_tilt", "static", "static"], (raw, motion)


def test_speech_faces_salience(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4")
    frames = list(range(0, 120, 15))
    sp = SpeechPayload(model="m", speech_ratio=0.3, segments=[SpeechSegment(start=0.9, end=2.1, text="x", avg_logprob=0, no_speech_prob=0)])
    fp = FacesPayload(detector="d", low=0.5, high=0.8, frames=[
        FaceFrame(frame=15, checked=True, count=2, largest_area_pct=12.5),
        FaceFrame(frame=30, checked=False, error="boom")])
    sal = SaliencePayload(candidate_frames=[45], scores=[2.5], action_reaction=False, l2_eligible=True)
    sig, _ = _run(clip, tech=_tech(frames, has_audio=False), faces=fp, speech=sp, sal=sal)
    by = {s.frame: s for s in sig.samples}
    assert [by[f].speech for f in frames] == [False, False, True, True, True, True, False, False]   # cells overlapping 0.9-2.1
    assert [by[f].speech_start for f in frames] == [False, False, True] + [False] * 5
    assert by[15].face_count == 2 and by[15].face_largest_area == 0.125 and by[15].face_checked
    assert not by[30].face_checked and by[30].face_count == 0 and by[0].face_largest_area == 0.0
    assert by[45].salience == 2.5 and by[60].salience == 0.0


@pytest.mark.parametrize("rate,den", [("30000/1001", 30000), ("25", 25)])
def test_exact_rational_times(tmp_path, rate, den):
    clip = _two_colour_clip(tmp_path / "c.mp4", rate=rate, seconds=3, switch=1.5)
    n = round(3 * Fraction(rate))
    step = 15 if rate != "25" else 12
    frames = list(range(0, n, step))
    sig = S.compute_signals(_shot(n, rate), clip, _tech(frames, has_audio=False), None, None, None)
    for s in sig.samples:
        assert Fraction(s.t) == Fraction(s.frame) / Fraction(rate)
        assert s.t_real == round(float(Fraction(s.t)), 3)      # non-VFR: real == nominal
    assert not sig.vfr
    if rate == "30000/1001":
        assert sig.samples[1].t == "15015/30000" or sig.samples[1].t == "1001/2000"
        assert Fraction(sig.samples[1].t) == Fraction(1001, 2000)
    else:
        assert sig.samples[1].t == "12/25"
    assert sig.rate == (f"{Fraction(rate).numerator}/{Fraction(rate).denominator}")


def test_deterministic_bytes(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4", clap_at=1.0)
    a, _ = _run(clip)
    b, _ = _run(clip)
    assert S.dumps(a) == S.dumps(b)


@pytest.mark.parametrize("phase", [0, 400, 760, 1560])
def test_onset_has_no_frame_edge_blind_spots(tmp_path, phase):
    """30 ms burst over a -50 dBFS noise floor at several positions inside the 1600-sample window."""
    clip = _two_colour_clip(tmp_path / "c.mp4", noise=0.00316, events=[(1.2 + phase / 16000, 0.03, 0.3)])
    sig, frames = _run(clip, tech=_tech(list(range(0, 120, 15))))
    on = [s.audio_onset for s in sig.samples]
    assert on[int(np.argmax(on))] >= 3 * float(np.median(on)) and max(on) > 0.3
    assert frames[int(np.argmax(on))] == 45         # burst at ~1.2 s lies in the cell (1.0, 1.5]


def test_onset_phase_sweep_decode_free():
    """10 ms burst on sigma=0.003 noise at every 40-sample phase of the 1600-sample frame grid: the onset peak must
    stand out at every phase (signals@1's non-overlapping frames dropped to ~1.1x at the worst phase)."""
    rng = np.random.default_rng(7)
    worst = 1e9
    for phase in range(0, 1600, 40):
        a = rng.normal(0, 0.003, 16000).astype(np.float32)
        i = 8000 + phase
        a[i:i + 160] += rng.uniform(-0.3, 0.3, 160).astype(np.float32)
        on, _ = S.audio_frame_features(a)
        worst = min(worst, on.max() / max(float(np.median(on)), 1e-9))
    assert worst >= 3.0, worst


def test_vfr_offset_and_short_pts_guard(caplog):
    tech = _tech([0, 15], has_audio=False)
    feats = {0: (np.ones(192, np.float32) / 192, 10.0), 15: (np.ones(192, np.float32) / 192, 10.0)}
    n = 30
    shifted = [1.0 + i / 30 for i in range(n)]                       # constant 1 s start offset, no drift
    sig = S.compute_signals(_shot(n, "30"), None, tech, None, None, None, features=feats, audio_loaded=True,
                            pts=shifted)
    assert sig.vfr and sig.samples[0].t_real == 1.0 and sig.samples[0].t == "0/1"
    with caplog.at_level("WARNING"):
        sig = S.compute_signals(_shot(n, "30"), None, tech, None, None, None, features=feats, audio_loaded=True,
                                pts=[i / 30 for i in range(10)])
    assert not sig.vfr and "using nominal timing" in caplog.text


def test_vfr_timing_uses_real_pts(tmp_path):
    clip = _vfr_clip(tmp_path / "v.mp4", clap_at=3.7)     # real 3.7 s = frame 87 (nominal 2.9 s)
    sig, frames = _run(clip, n=120)
    assert sig.vfr and sig.timebase
    by = {s.frame: s for s in sig.samples}
    assert by[90].t_real == pytest.approx(4.0, abs=0.01) and by[90].t == "3/1"
    on = [s.audio_onset for s in sig.samples]
    assert frames[int(np.argmax(on))] == 90              # cell (3.0, 4.0] real
    assert on[6] > 5 * sorted(on)[-2]


def test_speech_flag_is_interval_overlap_with_vfr_real_time(tmp_path):
    clip = _vfr_clip(tmp_path / "v.mp4", clap_at=6.5)
    frames = list(range(0, 120, 15))
    sp = SpeechPayload(model="m", speech_ratio=0.1, segments=[SpeechSegment(start=3.3, end=3.6, text="x",
                                                                           avg_logprob=0, no_speech_prob=0)])
    sig, _ = _run(clip, n=120, tech=_tech(frames, has_audio=False), speech=sp)
    assert [s.speech for s in sig.samples] == [k == 6 for k in range(8)]       # real (3.0, 4.0]
    assert [s.speech_start for s in sig.samples] == [k == 6 for k in range(8)]


def test_short_utterance_between_grid_points(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4")
    sp = SpeechPayload(model="m", speech_ratio=0.1, segments=[SpeechSegment(start=1.1, end=1.4, text="x",
                                                                           avg_logprob=0, no_speech_prob=0)])
    sig, _ = _run(clip, tech=_tech(list(range(0, 120, 15)), has_audio=False), speech=sp)
    assert [s.frame for s in sig.samples if s.speech] == [45] and [s.frame for s in sig.samples if s.speech_start] == [45]


def test_late_event_in_closing_cell(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4", clap_at=3.8)       # after the last grid sample (3.5 s)
    sig, frames = _run(clip)
    on = [s.audio_onset for s in sig.samples]
    assert int(np.argmax(on)) == len(on) - 1 and on[-1] > 0.3


def test_multi_shot_asset_second_shot_cells_stay_inside_shot(tmp_path):
    # loud burst 1.5-1.9 s belongs to shot 1 (frames 0-60); shot 2 = frames 60..120, colour switch at 3.0 s
    clip = _two_colour_clip(tmp_path / "c.mp4", switch=3.0, clap_at=3.4, events=[(1.5, 0.4, 0.5)], noise=0.001)
    frames = list(range(60, 120, 15))
    sig = S.compute_signals(_shot(120, "30", src_in=60), clip, _tech(frames), None, None, None)
    assert [s.frame for s in sig.samples] == frames
    cc = [s.comp_change for s in sig.samples]
    assert frames[int(np.argmax(cc))] == 90
    assert sig.samples[0].loudness_db < -50                          # none of shot 1's burst leaks in
    on = [s.audio_onset for s in sig.samples]
    assert frames[int(np.argmax(on))] == 105


def test_single_sample_shot_does_not_run_past_src_out(tmp_path):
    clip = _two_colour_clip(tmp_path / "c.mp4", events=[(0.5, 0.5, 0.5)], noise=0.001)    # loud after the shot
    sig = S.compute_signals(_shot(10, "30"), clip, _tech([0]), None, None, None)
    assert sig.samples[0].loudness_db < -50


pytestmark_yunet = pytest.mark.skipif(not YUNET_MODEL.exists(), reason="YuNet model not downloaded")


@pytestmark_yunet
def test_stage_idempotent_and_leaves_existing_jobs_alone(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    analyze(root)
    conn = db.connect(ProjectPaths(root).db)
    snap = [tuple(r) for r in conn.execute("SELECT * FROM jobs ORDER BY stage, job_key, recipe_version")]
    arts = {str(p): p.read_bytes() for p in (ProjectPaths(root).root / "analysis").rglob("*.json")}
    rep = S.run_signals(root)
    assert rep["failed"] == 0 and rep["executed"] > 0
    after = [tuple(r) for r in conn.execute("SELECT * FROM jobs WHERE stage != 'signals' ORDER BY stage, job_key, "
                                            "recipe_version")]
    assert after == snap
    assert {str(p): p.read_bytes() for p in arts and (ProjectPaths(root).root / "analysis").rglob("*.json")
            if str(p) in arts} == arts
    files = {p: p.read_bytes() for p in (ProjectPaths(root).root / "analysis" / "signals").glob("*.json")}
    assert files
    rep2 = S.run_signals(root)
    assert rep2["executed"] == 0 and rep2["skipped"] == rep["executed"]
    # missing artifact is re-made, byte-identical
    victim = next(iter(files))
    victim.unlink()
    assert S.run_signals(root)["executed"] == 1
    assert {p: p.read_bytes() for p in files} == files
    assert S.load_signals(ProjectPaths(root), json.loads(victim.read_text())["shot_id"]).samples
