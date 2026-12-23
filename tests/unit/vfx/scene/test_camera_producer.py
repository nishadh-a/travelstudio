"""E2-B camera producer end to end on synthetic footage with a KNOWN pan (and an independently moving object)."""
import numpy as np

from travelstudio.vfx.scene import artifacts as A
from travelstudio.vfx.scene import camera as CAM
from travelstudio.vfx.scene import producers as P
from travelstudio.vfx.scene import trajectory as TRAJ

from .conftest import make_video


def test_known_pan_trajectory_and_cache(tmp_path):
    v = make_video(tmp_path / "pan.mp4", n=40, pan=2.0)               # content moves LEFT 2 px/frame
    cache = A.SceneCache(tmp_path / "cache")
    params = CAM.Params(long_edge=320)
    art, hit = P.produce_camera(v, 0, 40, params=params, cache=cache)
    assert not hit and art.kind == "camera" and art.confidence is not None
    d = cache.entry_dir("camera", art.key)
    rows = TRAJ.read(d / "trajectory.csv")
    assert len(rows) == 40 and rows[0].source_frame == 0 and rows[-1].source_frame == 39
    assert rows[0].status == "reference" and all(r.status == "measured" for r in rows[1:])
    cum = rows[-1].cum_x_px
    assert abs(cum - (-2.0 * 39)) / (2.0 * 39) < 0.05                 # full-resolution pixels, image centre
    t = np.load(d / "tracks.npz"); assert set(t.files) >= {"track_id", "frame", "x", "y"} and t["frame"].min() == 0
    assert art.range.anchor_sha256.keys() == {"first", "last"}
    assert any("NOT a metric 3D solve" in x for x in art.limitations)
    _, hit2 = P.produce_camera(v, 0, 40, params=params, cache=cache)
    assert hit2
    art3, hit3 = P.produce_camera(v, 0, 40, params=CAM.Params(long_edge=320, fb_max=0.5), cache=cache)
    assert not hit3 and art3.key != art.key                           # changed parameter -> new key


def test_independent_object_is_flagged(tmp_path):
    v = make_video(tmp_path / "obj.mp4", n=40, pan=1.0, square=(20, 80, 70, 4.0))
    art, _ = P.produce_camera(v, 0, 40, params=CAM.Params(long_edge=320), cache=A.SceneCache(tmp_path / "cache"))
    assert art.uncertainty["independent_motion_frac_median"] > 0.02


def test_failed_frames_are_never_zero_motion(tmp_path):
    """A flat (textureless) stretch makes the tracker fail: those frames must be `failed`, empty, and split segments."""
    import subprocess
    from travelstudio.vfx.scene import source as S
    a = make_video(tmp_path / "a.mp4", n=15, pan=2.0, seed=3)
    flat = tmp_path / "flat.mp4"
    subprocess.run([S.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=320x240:r=30000/1001:d=0.2",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(flat)], check=True)
    b = make_video(tmp_path / "b.mp4", n=15, pan=2.0, seed=4)
    lst = tmp_path / "l.txt"; lst.write_text("".join(f"file '{x}'\n" for x in (a, flat, b)))
    v = tmp_path / "joined.mp4"
    subprocess.run([S.FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-qp", "0",
                    "-pix_fmt", "yuv420p", str(v)], check=True)
    n = S.probe(v, catalog=None).frames_total
    art, _ = P.produce_camera(v, 0, n, params=CAM.Params(long_edge=320), cache=A.SceneCache(tmp_path / "cache"))
    rows = TRAJ.read(A.SceneCache(tmp_path / "cache").entry_dir("camera", art.key) / "trajectory.csv")
    failed = [r for r in rows if r.status == "failed"]
    assert failed, "a textureless stretch must produce failed frames"
    assert all(r.dx_px is None and r.cum_x_px is None and r.confidence is None for r in failed)
    assert len({r.segment for r in rows}) > 1
    assert any("failed trajectory frame" in f for f in art.failures)


def test_coverage_reseeding_tracks_newly_revealed_content(tmp_path):
    """content scrolls DOWN (camera tilts up): the top of late frames is new content and must still get tracks"""
    import cv2
    from travelstudio.vfx.scene import source as S
    rng = np.random.default_rng(5); h, w, n = 240, 160, 60
    big = cv2.GaussianBlur((rng.random((h + 4 * n + 40, w)) * 255).astype(np.uint8), (0, 0), 1.6)
    p = tmp_path / "tilt.mp4"
    import subprocess
    pr = subprocess.Popen([S.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", "30000/1001",
                           "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(p)], stdin=subprocess.PIPE)
    top = 4 * n
    for i in range(n):
        pr.stdin.write(np.ascontiguousarray(big[top - 4 * i: top - 4 * i + h]).tobytes())   # content moves down 4 px/frame
    pr.stdin.close(); assert pr.wait() == 0
    for grid, expect_top in ((CAM.Params(long_edge=240).coverage_grid, True), (None, False)):
        art, _ = P.produce_camera(p, 0, n, params=CAM.Params(long_edge=240, coverage_grid=grid), cache=A.SceneCache(tmp_path / f"c{grid}"))
        t = np.load(A.SceneCache(tmp_path / f"c{grid}").entry_dir("camera", art.key) / "tracks.npz")
        last = t["frame"] == n - 1
        top_tracks = int((t["y"][last] < h / 4).sum())
        assert (top_tracks > 0) == expect_top, (grid, top_tracks)
