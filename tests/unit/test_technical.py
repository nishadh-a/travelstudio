import shutil
import subprocess
from datetime import datetime
from fractions import Fraction

import numpy as np

from travelstudio.analysis.technical import audio_shot_stats, flow_vector, frame_metrics, shake_score
from travelstudio.analysis.visual import analyze_visual, plan_samples
from travelstudio.core.config import AnalysisConfig
from travelstudio.core.models import AssetKind, MediaAsset, MotionSample, Shot, make_shot_id

FF = shutil.which("ffmpeg") or "ffmpeg"
AID = "sha256:" + "12" * 32


def test_frame_metrics_black_white_noise():
    black = frame_metrics(np.zeros((90, 160, 3), np.uint8))
    white = frame_metrics(np.full((90, 160, 3), 255, np.uint8))
    rng = np.random.default_rng(0)
    noisy = frame_metrics(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    assert black["exposure"] < 1 and black["clip_low"] == 100
    assert white["clip_high"] == 100
    assert noisy["sharpness"] > black["sharpness"] and noisy["noise"] > 1


def test_flow_detects_horizontal_shift():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (180, 320), dtype=np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (7, 7), 0)
    a = np.dstack([base] * 3)
    b = np.roll(a, 6, axis=1)
    dx, dy, mag = flow_vector(a, b, 320)
    assert 4 < dx < 8 and abs(dy) < 1 and mag > 3


def test_shake_score_steady_vs_jittery():
    steady = [MotionSample(frame=i, dx=2.0, dy=0.0, mag=2.0) for i in range(6)]
    jitter = [MotionSample(frame=i, dx=(4.0 if i % 2 else -4.0), dy=0.0, mag=4.0) for i in range(6)]
    assert shake_score(steady) < 0.1 < 0.9 < shake_score(jitter)
    assert shake_score(steady[:2]) is None


def test_audio_shot_stats(tmp_path):
    wav = tmp_path / "a.wav"
    subprocess.run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=1",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=1",
                    "-filter_complex", "[0][1]concat=n=2:v=0:a=1", str(wav)], check=True)
    lufs, sil = audio_shot_stats(wav, 0.0, 1.0, FF)
    assert lufs is not None and -30 < lufs < -5 and sil < 10
    _, sil2 = audio_shot_stats(wav, 1.1, 0.8, FF)
    assert sil2 > 90


def test_plan_samples_gives_every_shot_a_sample():
    shots = [Shot(shot_id=make_shot_id(AID, a), asset_id=AID, index=i, src_in=a, src_out=b, rate="30",
                  boundary_method="scdet", recipe_version="shots@1") for i, (a, b) in enumerate([(0, 20), (20, 24), (24, 60)])]
    samples, extras = plan_samples(shots, 60, 15)
    assert extras == [21] and samples == [0, 15, 21, 30, 45]


def test_analyze_visual_on_real_clip(media):
    clip = media["canon25"]                          # 1920x1080, 25 fps, 1 s, sine audio
    asset = MediaAsset(asset_id=AID, paths=[str(clip)], size=1, kind=AssetKind.VIDEO, format="mp4",
                       rate="25", frame_count=25, duration=1.0)
    shot = Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=25, rate="25",
                boundary_method="whole_clip", recipe_version="shots@1")
    out = analyze_visual(asset, clip, [shot], AnalysisConfig(), FF, detector=None)
    assert [a["kind"] for a in out] == ["technical"]
    p = out[0]["payload"]
    assert p["sample_frames"] == [0, 12, 24] and p["has_audio"] and p["loudness_lufs"] is not None
    assert len(p["motion"]) == 2 and len(p["audio_envelope"]) == 3   # frame 24 is last: no pair frame for flow
