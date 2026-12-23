"""M3 T8 — blurred_fill@1 framing renderer (A18). Synthetic media only; every output lives in tmp."""
from __future__ import annotations

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tests.conftest import FF, _run
from travelstudio.core.config import ProjectConfig
from travelstudio.ingest.probe import parse_streams, primary_video, run_ffprobe
from travelstudio.render import framing as F

FPS = Fraction(30000, 1001)


# ---------------------------------------------------------------- helpers

def _pattern(w: int, h: int, seed: int = 0) -> Image.Image:
    """Static, structured mid-grey pattern: checker + circle + gradient (stretching it would be obvious)."""
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // max(w // 12, 2)) + (yy // max(h // 12, 2))) % 2) * 80 + 70
    grad = (xx / max(w - 1, 1) * 60).astype(int)
    rgb = np.stack([checker + grad, checker, np.clip(checker - grad + 30, 0, 255)], axis=-1).astype(np.uint8)
    im = Image.fromarray(rgb, "RGB")
    d = ImageDraw.Draw(im)
    r = min(w, h) // 4
    d.ellipse([w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r], outline=(230, 40, 40), width=max(2, r // 10))
    return im


def _still_clip(path: Path, w: int, h: int, *, rate="30000/1001", seconds=2.0, rotation=None,
                pre_vf: str | None = None) -> Path:
    png = path.with_suffix(".png")
    _pattern(w, h).save(png)
    n = round(seconds * Fraction(rate))
    args = [FF, "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", rate, "-i", str(png)]
    if pre_vf:
        args += ["-vf", pre_vf]
    args += ["-frames:v", str(n), "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
             "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    target = path if rotation is None else path.with_name("norot_" + path.name)
    _run(args + [str(target)])
    if rotation is not None:
        _run([FF, "-nostdin", "-v", "error", "-y", "-display_rotation:v", str(rotation), "-i", str(target),
              "-c", "copy", str(path)])
        target.unlink()
    return path


def _shaky_clip(path: Path, w=720, h=1280, seconds=2.0) -> Path:
    """Handheld-style jitter: a big pattern cropped at a pseudo-random offset every frame."""
    png = path.with_suffix(".png")
    _pattern(w + 160, h + 160).save(png)
    n = round(seconds * FPS)
    crop = f"crop={w}:{h}:x='80+70*sin(n*1.7)':y='80+70*cos(n*2.3)'"
    _run([FF, "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", "30000/1001", "-i", str(png),
          "-vf", crop, "-frames:v", str(n), "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
          "-pix_fmt", "yuv420p", str(path)])
    return path


def _lavfi_clip(path: Path, size: str, rate: str, seconds: float) -> Path:
    n = round(seconds * Fraction(rate))
    _run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={seconds + 1}",
          "-frames:v", str(n), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)])
    return path


def _luma(path: Path, w: int, h: int, n: int, vf: str | None = None, fps_mode: str | None = None) -> np.ndarray:
    """First n frames' Y planes, shape (n, h, w)."""
    args = [FF, "-nostdin", "-v", "error", "-i", str(path)]
    if vf:
        args += ["-vf", vf]
    if fps_mode:
        args += ["-fps_mode", fps_mode]
    args += ["-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    raw = subprocess.run(args, check=True, capture_output=True, timeout=300).stdout
    fsz = w * h * 3 // 2
    assert len(raw) >= fsz, "no frames decoded"
    k = len(raw) // fsz
    frames = np.frombuffer(raw[: k * fsz], np.uint8).reshape(k, fsz)
    return frames[:, : w * h].reshape(k, h, w).astype(np.float64)


def _probe(path: Path):
    fp = run_ffprobe(path)
    return primary_video(parse_streams(fp)), fp


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _expected_fit(sw, sh, out_w=1920, out_h=1080, max_up=1.0):
    s = min(out_w / sw, out_h / sh, max_up)
    return _even(sw * s), _even(sh * s)


def _bg_mask(box, w=1920, h=1080) -> np.ndarray:
    x, y, bw, bh = box
    m = np.ones((h, w), bool)
    m[y:y + bh, x:x + bw] = False
    return m


def _check_output(out: Path, n_frames: int):
    v, fp = _probe(out)
    assert (v.width, v.height) == (1920, 1080)
    s = next(s for s in fp["streams"] if s["codec_type"] == "video")
    assert s.get("sample_aspect_ratio", "1:1") == "1:1"
    assert s["r_frame_rate"] == "30000/1001" and s["avg_frame_rate"] == "30000/1001"
    assert int(s["nb_frames"]) == n_frames
    assert s["pix_fmt"] == "yuv420p" and s["codec_name"] == "h264"
    assert (s.get("color_primaries"), s.get("color_transfer"), s.get("color_space")) == ("bt709",) * 3
    assert s.get("color_range") == "tv"
    assert not any(st["codec_type"] == "audio" for st in fp["streams"])


# ---------------------------------------------------------------- recipe + pure functions

def test_recipe_defaults_ids_and_round_trip():
    r = F.FramingRecipe()
    assert r.recipe_id == "blurred_fill@1" and r.kind == "blurred_fill" and r.schema_version == "1.0.0"
    p = r.params
    assert (p.bg_scale_div, p.blur_sigma, p.bg_brightness, p.bg_saturation, p.bg_tmix_frames, p.vignette,
            p.fg_max_upscale) == (4, 12.0, -0.10, 0.80, 9, 0.15, 1.0)
    again = F.FramingRecipe.model_validate_json(r.model_dump_json())
    assert again == r and again.digest() == r.digest()
    assert F.FramingRecipe(params={"blur_sigma": 10}).digest() != r.digest()      # params are part of identity
    for rid in ("blurred_fill@1", "fill_frame@1", "pillarbox@1", "crop_reframe@1"):
        assert F.FramingRecipe(recipe_id=rid).recipe_id == rid
    with pytest.raises(ValueError):
        F.FramingRecipe(recipe_id="smart_crop@1")
    with pytest.raises(ValueError):
        F.FramingRecipe(params={"bogus": 1})
    with pytest.raises(ValueError):
        F.FramingRecipe(params={"bg_tmix_frames": 0})
    with pytest.raises(ValueError, match="odd"):
        F.FramingRecipe(params={"bg_tmix_frames": 8})          # an even window cannot be centred
    with pytest.raises(ValueError):
        F.FramingRecipe(params={"bg_brightness": 0.3})        # the background may only be darkened
    with pytest.raises(ValueError):
        F.FramingRecipe(schema_version="9.9.9")


@pytest.mark.parametrize("w,h,expected", [
    (720, 1280, "blurred_fill@1"), (1080, 1920, "blurred_fill@1"), (1080, 1080, "blurred_fill@1"),
    (962, 1280, "blurred_fill@1"), (1920, 1080, "fill_frame@1"), (1280, 720, "fill_frame@1"),
    (1920, 1088, "fill_frame@1"), (1440, 1080, "blurred_fill@1"), (3840, 1600, "blurred_fill@1"),
    (6960, 4640, "blurred_fill@1"),
])
def test_default_framing(w, h, expected):
    assert F.default_framing(w, h).recipe_id == expected


def test_default_framing_takes_owner_params_and_never_picks_crop_reframe():
    r = F.default_framing(720, 1280, params={"blur_sigma": 16, "vignette": 0})
    assert r.params.blur_sigma == 16 and r.params.vignette == 0 and r.params.bg_tmix_frames == 9
    seen = {F.default_framing(w, h).recipe_id for w in range(200, 4001, 97) for h in range(200, 4001, 89)}
    assert seen <= {"blurred_fill@1", "fill_frame@1"}


def test_crop_reframe_is_schema_only():
    r = F.FramingRecipe(recipe_id="crop_reframe@1")
    with pytest.raises(NotImplementedError, match="crop_reframe"):
        F.filtergraph(r, 720, 1280)


def test_project_config_framing_section():
    cfg = ProjectConfig(name="x", slug="xx", inputs=[], framing={"params": {"blur_sigma": 14}})
    assert F.recipe_for(cfg, 720, 1280).params.blur_sigma == 14
    assert F.recipe_for(ProjectConfig(name="x", slug="xx", inputs=[]), 720, 1280) == F.FramingRecipe()
    with pytest.raises(ValueError):
        ProjectConfig(name="x", slug="xx", inputs=[], framing={"params": {"nope": 1}})
    with pytest.raises(ValueError):
        ProjectConfig(name="x", slug="xx", inputs=[], framing={"params": {"vignette": 5}})


@pytest.mark.parametrize("sw,sh,box", [
    (720, 1280, (656, 0, 608, 1080)), (1080, 1920, (656, 0, 608, 1080)), (1440, 1080, (240, 0, 1440, 1080)),
    (576, 1024, (672, 28, 576, 1024)),      # smaller than the target height: native size, never upscaled
    (962, 1280, (554, 0, 812, 1080)), (2316, 3088, (554, 0, 810, 1080)),
])
def test_fg_box(sw, sh, box):
    assert F.fg_box(F.FramingRecipe(), sw, sh) == box
    x, y, w, h = box
    assert x % 2 == 0 and y % 2 == 0 and w % 2 == 0 and h % 2 == 0
    assert abs((w / h) / (sw / sh) - 1) <= 0.005


def test_fg_max_upscale_param():
    assert F.fg_box(F.FramingRecipe(params={"fg_max_upscale": 2.0}), 576, 1024) == (656, 0, 608, 1080)


def test_filtergraph_is_pure_and_carries_the_recipe():
    r = F.FramingRecipe()
    g = F.filtergraph(r, 720, 1280)
    assert g == F.filtergraph(r, 720, 1280)
    assert "gblur=sigma=12" in g and "tmix=frames=9" in g and "eq=brightness=-0.1:saturation=0.8" in g
    assert "vignette" in g and "overlay=656:0" in g and "setsar=1" in g
    # tmix only on the background branch; the foreground is never temporally mixed
    fg_branch = next(part for part in g.split(";") if part.endswith("[fg]"))
    assert "tmix" not in fg_branch and "gblur" not in fg_branch
    assert "vignette" not in F.filtergraph(F.FramingRecipe(params={"vignette": 0}), 720, 1280)
    assert "tmix" not in F.filtergraph(F.FramingRecipe(params={"bg_tmix_frames": 1}), 720, 1280)
    assert "gblur" not in F.filtergraph(F.FramingRecipe(recipe_id="fill_frame@1"), 1920, 1080)
    assert "gblur" not in F.filtergraph(F.FramingRecipe(recipe_id="pillarbox@1"), 720, 1280)


def test_fill_frame_refuses_a_real_crop():
    with pytest.raises(ValueError, match="2%"):
        F.filtergraph(F.FramingRecipe(recipe_id="fill_frame@1"), 1440, 1080)


# ---------------------------------------------------------------- renders

@pytest.mark.parametrize("sw,sh", [(720, 1280), (1080, 1920), (1280, 720), (1920, 1080), (1440, 1080)])
def test_render_sizes_geometry_and_fg_fidelity(tmp_path, sw, sh):
    src = _still_clip(tmp_path / f"src_{sw}x{sh}.mp4", sw, sh)
    recipe = F.default_framing(sw, sh)
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, 0.5, 1.0, recipe, out)
    n = round(1.0 * FPS)
    _check_output(out, n)
    assert info["frames"] == n and info["recipe_id"] == recipe.recipe_id and info["recipe_digest"] == recipe.digest()
    assert not list(tmp_path.glob("*.partial*"))
    y = _luma(out, 1920, 1080, 3)[1]
    if recipe.recipe_id == "fill_frame@1":
        ref = _luma(src, 1920, 1080, 1, vf="scale=1920:1080:flags=lanczos")[0]
        assert info["fg_box"] == [0, 0, 1920, 1080]
        assert np.abs(y - ref).mean() < 2.5
        return
    fw, fh = _expected_fit(sw, sh)
    x0, y0 = (1920 - fw) // 2 // 2 * 2, (1080 - fh) // 2 // 2 * 2
    assert info["fg_box"] == [x0, y0, fw, fh]
    assert abs((fw / fh) / (sw / sh) - 1) <= 0.005
    ref = _luma(src, fw, fh, 1, vf=f"scale={fw}:{fh}:flags=lanczos")[0]
    fg = y[y0:y0 + fh, x0:x0 + fw]
    assert np.abs(fg - ref).mean() < 2.5, "fg is not a straight fit-scale of the source"
    # a 2% horizontal stretch must be detectably worse than our render
    ref_bad = _luma(src, _even(fw * 1.02), fh, 1, vf=f"scale={_even(fw * 1.02)}:{fh}:flags=lanczos")[0][:, :fw]
    assert np.abs(fg - ref_bad).mean() > np.abs(fg - ref).mean() * 2


def test_background_darker_than_foreground(tmp_path):
    src = _still_clip(tmp_path / "v.mp4", 720, 1280)
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, 0.0, 1.0, F.FramingRecipe(), out)
    y = _luma(out, 1920, 1080, 5)[4]
    m = _bg_mask(info["fg_box"])
    bg, fg = y[m].mean(), y[~m].mean()
    assert bg <= 0.92 * fg, (bg, fg)


def test_background_temporal_smoothing_on_shaky_clip(tmp_path):
    src = _shaky_clip(tmp_path / "shaky.mp4")
    smooth, raw = tmp_path / "smooth.mp4", tmp_path / "raw.mp4"
    info = F.render_framed(src, 0.5, 1.0, F.FramingRecipe(), smooth)
    F.render_framed(src, 0.5, 1.0, F.FramingRecipe(params={"bg_tmix_frames": 1}), raw)
    m = _bg_mask(info["fg_box"])
    var_s = _luma(smooth, 1920, 1080, 30).var(axis=0)[m].mean()
    var_r = _luma(raw, 1920, 1080, 30).var(axis=0)[m].mean()
    assert var_r > 1.0, "the synthetic clip must actually shake the background"
    assert var_s <= 0.40 * var_r, (var_s, var_r)


@pytest.mark.parametrize("start", [0.0, 1.0])
def test_no_warmup_ghosting_or_darkening(tmp_path, start):
    src = _still_clip(tmp_path / "static.mp4", 720, 1280, seconds=2.5)
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, start, 1.0, F.FramingRecipe(), out)
    ys = _luma(out, 1920, 1080, 21)
    m = _bg_mask(info["fg_box"])
    assert abs(ys[0][m].mean() - ys[20][m].mean()) < 0.5
    assert np.abs(ys[0][m] - ys[20][m]).mean() < 1.0


def test_tmix_preroll_makes_frame0_background_settled(tmp_path):
    """Mid-take segment: the background at frame 0 already averages earlier source frames (no warm-up step)."""
    src = _shaky_clip(tmp_path / "shaky.mp4", seconds=3.0)
    out_mid, out_long = tmp_path / "mid.mp4", tmp_path / "long.mp4"
    info = F.render_framed(src, 1.0, 0.5, F.FramingRecipe(), out_mid)
    F.render_framed(src, 1.0 - 15 / FPS, 1.0, F.FramingRecipe(), out_long)    # same frame, 15 frames into a render
    m = _bg_mask(info["fg_box"])
    a = _luma(out_mid, 1920, 1080, 1)[0]
    b = _luma(out_long, 1920, 1080, 16)[15]
    assert np.abs(a[m] - b[m]).mean() < 1.5


def _step_clip(path: Path, step_frame=30, seconds=2.5) -> Path:
    """Dark pattern, then the same pattern much brighter from `step_frame` on (a light switching on)."""
    n = round(seconds * FPS)
    _pattern(720, 1280).save(path.with_suffix(".png"))
    _run([FF, "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", "30000/1001", "-i",
          str(path.with_suffix(".png")), "-vf", f"eq=brightness='if(gte(n,{step_frame}),0.25,-0.25)':eval=frame",
          "-frames:v", str(n), "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
          str(path)])
    return path


def test_background_mix_is_centred_not_lagging(tmp_path):
    src = _step_clip(tmp_path / "step.mp4")
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, 0.5, 1.2, F.FramingRecipe(), out)
    ys = _luma(out, 1920, 1080, 36)
    m = _bg_mask(info["fg_box"])
    fg = np.array([y[~m].mean() for y in ys])
    bg = np.array([y[m].mean() for y in ys])
    fg_step = int(np.argmax(fg > (fg.min() + fg.max()) / 2))
    bg_half = int(np.argmax(bg > (bg.min() + bg.max()) / 2))
    assert 10 <= fg_step <= 20
    assert abs(bg_half - fg_step) <= 1, (fg_step, bg_half)


def test_byte_identical_rerender(tmp_path):
    src = _lavfi_clip(tmp_path / "t.mp4", "720x1280", "30000/1001", 2)
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    F.render_framed(src, 0.3, 1.0, F.FramingRecipe(), a)
    F.render_framed(src, 0.3, 1.0, F.FramingRecipe(), b)
    assert _sha(a) == _sha(b)


def test_rotated_minus_180_input_matches_a_pre_rotated_source(tmp_path):
    rot = _still_clip(tmp_path / "rot.mp4", 720, 1280, rotation=-180)
    v, _ = _probe(rot)
    assert v.rotation in (180, -180)
    baked = _still_clip(tmp_path / "baked.mp4", 720, 1280, pre_vf="hflip,vflip")
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    ia = F.render_framed(baked, 0.0, 0.5, F.FramingRecipe(), a)
    ib = F.render_framed(rot, 0.0, 0.5, F.FramingRecipe(), b)
    assert ia["fg_box"] == ib["fg_box"] == [656, 0, 608, 1080] and ib["src_display"] == [720, 1280]
    assert np.abs(_luma(a, 1920, 1080, 2)[1] - _luma(b, 1920, 1080, 2)[1]).mean() < 1.0


def test_rotated_90_landscape_coded_input_is_vertical(tmp_path):
    rot = _still_clip(tmp_path / "rot90.mp4", 1280, 720, rotation=-90)
    out = tmp_path / "out.mp4"
    info = F.render_framed(rot, 0.0, 0.5, F.default_framing(720, 1280), out)
    assert info["src_display"] == [720, 1280] and info["fg_box"] == [656, 0, 608, 1080]
    _check_output(out, round(0.5 * FPS))


def test_120fps_input(tmp_path):
    src = _lavfi_clip(tmp_path / "hfr.mp4", "720x1280", "120", 2)
    out = tmp_path / "out.mp4"
    F.render_framed(src, 0.25, 1.5, F.FramingRecipe(), out)
    _check_output(out, round(1.5 * FPS))


@pytest.mark.parametrize("dur", [0.4, 1.7, 2.5])
def test_frame_count_is_exact(tmp_path, dur):
    src = _lavfi_clip(tmp_path / "t.mp4", "720x1280", "25", 3.5)
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, 0.5, dur, F.FramingRecipe(), out)
    assert info["frames"] == round(dur * FPS)
    _check_output(out, round(dur * FPS))


def test_source_too_short_is_refused_not_padded(tmp_path):
    src = _lavfi_clip(tmp_path / "t.mp4", "720x1280", "30000/1001", 1)
    out = tmp_path / "out.mp4"
    with pytest.raises(F.FramingError, match="beyond"):
        F.render_framed(src, 0.5, 1.0, F.FramingRecipe(), out)
    assert not out.exists() and not list(tmp_path.glob("*.partial*"))


def test_hdr_source_is_refused(tmp_path):
    src = tmp_path / "hlg.mp4"
    _run([FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30:d=1",
          "-vf", "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67",
          "-colorspace", "bt2020nc", str(src)])
    with pytest.raises(F.FramingError, match="edit proxy"):
        F.render_framed(src, 0.0, 0.5, F.FramingRecipe(), tmp_path / "out.mp4")


def test_aspect_guard(tmp_path):
    src = _still_clip(tmp_path / "v.mp4", 720, 1280)
    with pytest.raises(F.FramingError, match="aspect"):
        F.render_framed(src, 0.0, 0.5, F.FramingRecipe(), tmp_path / "o.mp4", expect_display=(1920, 1080))
    F.render_framed(src, 0.0, 0.5, F.FramingRecipe(), tmp_path / "o.mp4", expect_display=(1080, 1920))


def test_failed_render_leaves_nothing(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    out = tmp_path / "out.mp4"
    with pytest.raises(F.FramingError):
        F.render_framed(bad, 0.0, 0.5, F.FramingRecipe(), out)
    assert not out.exists() and not list(tmp_path.glob("*.partial*"))


def test_pillarbox_has_black_sides(tmp_path):
    src = _still_clip(tmp_path / "v.mp4", 720, 1280)
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, 0.0, 0.5, F.FramingRecipe(recipe_id="pillarbox@1"), out)
    y = _luma(out, 1920, 1080, 1)[0]
    assert info["fg_box"] == [656, 0, 608, 1080]
    assert y[_bg_mask(info["fg_box"])].max() <= 17


# ---------------------------------------------------------------- stills (photos)

@pytest.mark.parametrize("w,h", [(900, 1600), (1024, 683), (500, 400)])
def test_render_framed_still(tmp_path, w, h):
    img = tmp_path / "p.jpg"
    _pattern(w, h).save(img, quality=95)
    out = tmp_path / "still.mp4"
    recipe = F.default_framing(w, h)
    info = F.render_framed_still(img, 2.0, recipe, out)
    n = round(2.0 * FPS)
    _check_output(out, n)
    assert info["frames"] == n
    ys = _luma(out, 1920, 1080, n)
    assert np.abs(ys[0] - ys[-1]).mean() < 0.5               # static now (move hook is T14)
    x, y0, fw, fh = info["fg_box"]
    assert (fw, fh) == _expected_fit(w, h)
    ref = _luma(img, fw, fh, 1, vf=f"scale={fw}:{fh}:flags=lanczos:out_color_matrix=bt709:out_range=tv")[0]
    assert np.abs(ys[0][y0:y0 + fh, x:x + fw] - ref).mean() < 2.5
    m = _bg_mask(info["fg_box"])
    if m.any():
        assert ys[0][m].mean() <= 0.92 * ys[0][~m].mean()


def test_still_move_hook_is_not_implemented_yet(tmp_path):
    img = tmp_path / "p.jpg"
    _pattern(900, 1600).save(img)
    with pytest.raises(NotImplementedError, match="T14"):
        F.render_framed_still(img, 1.0, F.FramingRecipe(), tmp_path / "o.mp4", move={"kind": "ken_burns"})


def test_still_rerender_is_byte_identical(tmp_path):
    img = tmp_path / "p.jpg"
    _pattern(900, 1600).save(img)
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    F.render_framed_still(img, 1.0, F.FramingRecipe(), a)
    F.render_framed_still(img, 1.0, F.FramingRecipe(), b)
    assert _sha(a) == _sha(b)


def test_info_is_json_serialisable(tmp_path):
    src = _still_clip(tmp_path / "v.mp4", 720, 1280, seconds=1)
    info = F.render_framed(src, 0.0, 0.5, F.FramingRecipe(), tmp_path / "o.mp4")
    json.dumps(info)
    assert info["recipe"]["recipe_id"] == "blurred_fill@1"


# ---------------------------------------------------------------- source-frame timing contract

def _index_clip(path: Path, rate: str, seconds: float, *, vfr_jitter: bool = False, audio_lead: float = 0.0) -> Path:
    """Each frame's luma encodes its index: Y = 16 + 2*(N mod 100). Long GOP (g=300) with B-frames, lossless, so
    seeking has to decode from a distant keyframe and reorder. `vfr_jitter` perturbs every pts by up to +-8 ms
    (real VFR); `audio_lead` starts an audio stream that much before the video (container start_time < video's)."""
    n = round(seconds * Fraction(rate))
    vf = "format=gray,geq=lum='16+mod(N\\,100)*2',format=yuv420p"
    if vfr_jitter:
        vf += ",setpts='(N/30+0.008*sin(N*0.9))/TB'"
    args = [FF, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s=360x640:r={rate}:d={seconds + 1}"]
    if audio_lead:
        args += ["-f", "lavfi", "-i", f"sine=f=440:d={seconds + 2}"]
    args += ["-vf", vf, "-frames:v", str(n)]
    if vfr_jitter:
        args += ["-fps_mode", "passthrough", "-video_track_timescale", "90000"]
    args += ["-c:v", "libx264", "-g", "300", "-bf", "3", "-crf", "0", "-pix_fmt", "yuv420p",
             "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    if audio_lead:
        args += ["-c:a", "aac", "-map", "0:v", "-map", "1:a", "-shortest", "-output_ts_offset", "0"]
    target = path if not audio_lead else path.with_name("v_" + path.name)
    _run(args + [str(target)])
    if audio_lead:      # delay only the video stream: video start_time = audio_lead, container start_time = 0
        _run([FF, "-nostdin", "-v", "error", "-y", "-itsoffset", f"{audio_lead}", "-i", str(target), "-i",
              str(target), "-map", "0:v", "-map", "1:a", "-c", "copy", str(path)])
        target.unlink()
    return path


def _source_pts_and_index_means(src: Path):
    fp = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                    "frame=pts_time", "-of", "json", str(src)], check=True, capture_output=True).stdout)
    pts = np.array([float(f["pts_time"]) for f in fp["frames"]])
    # decoded mean of index 0..99 (passthrough: a CFR decode would duplicate frames to fill an audio lead)
    cal = _luma(src, 360, 640, 100, fps_mode="passthrough")[:, 50:-50, 50:-50].mean(axis=(1, 2))
    return pts - pts[0], cal


def _shown_source_times(out: Path, info: dict, pts, cal) -> np.ndarray:
    """For every output frame: the pts (relative to the source's first frame) of the source frame it shows."""
    ys = _luma(out, 1920, 1080, info["frames"])
    x, y, w, h = info["fg_box"]
    times = []
    for i, fr in enumerate(ys):
        idx = int(np.argmin(np.abs(cal - fr[y + 20:y + h - 20, x + 20:x + w - 20].mean())))
        t = info["start_s"] + i / FPS
        cand = np.where(np.arange(len(pts)) % 100 == idx)[0]          # resolve mod-100 by nearest time
        times.append(pts[cand[np.argmin(np.abs(pts[cand] - float(t)))]])
    return np.array(times)


def _expected_times(info: dict, n: int) -> np.ndarray:
    return np.array([float(info["start_s"] + i / FPS) for i in range(n)])


@pytest.mark.parametrize("rate", ["25", "30000/1001", "120"])
@pytest.mark.parametrize("start", [0.0, 3.37, 6.9])
def test_output_frames_show_the_nearest_source_frame(tmp_path, rate, start):
    """Pins which source frame lands on each output frame (a constant offset of even one source frame fails).
    CFR 25/29.97: the nearest source frame (half a source interval + 2 ms for near-ties); 120 fps: <= 17 ms."""
    src = _index_clip(tmp_path / "idx.mp4", rate, 8.0)
    pts, cal = _source_pts_and_index_means(src)
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, start, 1.0, F.FramingRecipe(), out)
    err = (_shown_source_times(out, info, pts, cal) - _expected_times(info, info["frames"])) * 1000
    tol = 17.0 if rate == "120" else 500.0 / float(Fraction(rate)) + 2.0
    assert info["padded_frames"] == 0
    assert abs(err[0]) <= tol and abs(err[-1]) <= tol, (rate, start, err[0], err[-1])
    assert np.abs(err).max() <= tol, (rate, start, err.min(), err.max())
    # no constant offset: CFR sources are centred on the nearest frame; for 120 fps the fps filter keeps the last
    # source frame of each output slot, a known bias of up to ~17 ms (half a 29.97 slot), never a whole frame
    assert abs(err.mean()) <= (17.0 if rate == "120" else tol / 2), (rate, start, err.mean())


@pytest.mark.parametrize("start", [2.0, 4.123])
def test_vfr_output_frames_follow_real_pts(tmp_path, start):
    src = _index_clip(tmp_path / "vfr.mp4", "30", 7.0, vfr_jitter=True)
    pts, cal = _source_pts_and_index_means(src)
    assert np.diff(pts).max() - np.diff(pts).min() > 0.01, "source must really be VFR"
    out = tmp_path / "out.mp4"
    info = F.render_framed(src, start, 1.0, F.FramingRecipe(), out)
    shown = _shown_source_times(out, info, pts, cal)
    err = np.abs(shown - _expected_times(info, info["frames"]))
    assert err.max() <= np.diff(pts).max() + 1e-3, err.max()          # within one source interval
    assert err[0] <= np.diff(pts).max() and err[-1] <= np.diff(pts).max()


def test_start_is_relative_to_the_video_streams_first_frame(tmp_path):
    src = _index_clip(tmp_path / "lead.mp4", "30000/1001", 4.0, audio_lead=0.5)
    fp = run_ffprobe(src)
    v = next(s for s in fp["streams"] if s["codec_type"] == "video")
    assert float(v["start_time"]) - float(fp["format"]["start_time"]) > 0.4
    pts, cal = _source_pts_and_index_means(src)
    for start in (0.0, 1.0):
        out = tmp_path / f"o{start}.mp4"
        info = F.render_framed(src, start, 0.5, F.FramingRecipe(), out)
        err = (_shown_source_times(out, info, pts, cal) - _expected_times(info, info["frames"])) * 1000
        assert np.abs(err).max() <= 17.2, (start, err.min(), err.max())


def test_anamorphic_sar_source_uses_display_pixels(tmp_path):
    sq = _still_clip(tmp_path / "sq.mp4", 480, 640)
    ana = _still_clip(tmp_path / "ana.mp4", 480, 640, pre_vf="scale=360:640:flags=lanczos,setsar=4/3")
    s = next(x for x in run_ffprobe(ana)["streams"] if x["codec_type"] == "video")
    assert (s["width"], s.get("sample_aspect_ratio")) == (360, "4:3")
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    ia = F.render_framed(sq, 0.0, 0.5, F.FramingRecipe(), a)
    ib = F.render_framed(ana, 0.0, 0.5, F.FramingRecipe(), b)
    assert ib["src_display"] == [480, 640] and ia["fg_box"] == ib["fg_box"]
    ya, yb = _luma(a, 1920, 1080, 2)[1], _luma(b, 1920, 1080, 2)[1]
    m = _bg_mask(ia["fg_box"])
    assert np.abs(ya[m] - yb[m]).mean() < 1.5, "background cover-crop must use display pixels"
    assert np.abs(ya[~m] - yb[~m]).mean() < 4.0
