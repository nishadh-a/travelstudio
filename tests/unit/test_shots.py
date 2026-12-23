import shutil
import subprocess
from fractions import Fraction

from travelstudio.analysis.shots import build_shots, merge_cuts, pyscenedetect_cuts, scdet_cuts

FF = shutil.which("ffmpeg") or "ffmpeg"
AID = "sha256:" + "ef" * 32


def three_scene_clip(path):
    """45 frames testsrc2, 45 solid red, 45 mandelbrot at 30 fps: hard cuts at 45 and 90."""
    subprocess.run([FF, "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=1.5",
                    "-f", "lavfi", "-i", "color=c=red:s=320x240:r=30:d=1.5",
                    "-f", "lavfi", "-i", "mandelbrot=s=320x240:r=30",
                    "-filter_complex", "[2]trim=end_frame=45,setpts=PTS-STARTPTS[m];[0][1][m]concat=n=3:v=1[v]",
                    "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_both_detectors_find_the_cuts(tmp_path):
    clip = three_scene_clip(tmp_path / "three.mp4")
    for cuts in (scdet_cuts(clip, Fraction(30), FF), pyscenedetect_cuts(clip, min_len_frames=10)):
        assert len(cuts) == 2 and abs(cuts[0] - 45) <= 1 and abs(cuts[1] - 90) <= 1, cuts


def test_merge_clusters_and_labels():
    assert merge_cuts([45, 90], [46], n_frames=135, tol=15, min_len=30) == [(45, "merged")]
    assert merge_cuts([45, 90], [46], n_frames=135, tol=15, min_len=30, require_agreement=False) == [
        (45, "merged"), (90, "scdet")]
    assert merge_cuts([], [70], n_frames=135, tol=15, min_len=30, require_agreement=False) == [(70, "pyscenedetect")]


def test_merge_enforces_min_length_both_ends():
    assert merge_cuts([10, 60, 120], [10, 61, 120], n_frames=135, tol=5, min_len=30) == [(60, "merged")]


def test_build_shots_whole_clip_and_methods():
    whole = build_shots(AID, 100, Fraction(30), [], "shots@1")
    assert len(whole) == 1 and whole[0].boundary_method == "whole_clip" and whole[0].src_out == 100
    s = build_shots(AID, 135, Fraction(30), [(45, "merged"), (90, "pyscenedetect")], "shots@1")
    assert [(x.src_in, x.src_out, x.boundary_method) for x in s] == [
        (0, 45, "merged"), (45, 90, "merged"), (90, 135, "pyscenedetect")]
    assert [x.index for x in s] == [0, 1, 2]
