"""Framing renderer (M3 T8, A18): place one display-oriented source into the 1920x1080 delivery frame.

`blurred_fill@1` (owner-approved default for vertical footage, 97% of the trip): the complete source, never cropped,
stretched or upscaled past `fg_max_upscale`, centred over an enlarged, blurred, darkened and desaturated copy of
itself. The background is built at 1/`bg_scale_div` resolution (cheap, smooth), temporally averaged with a centred
`tmix` window (no lag behind the foreground) so handheld motion never makes it jitter, with a pre-roll so frame 0 is
already settled (no warm-up ghosting).

Other recipes: `fill_frame@1` (landscape within 2% of 16:9: scale to cover, at most 2% trimmed, no stretch),
`pillarbox@1` (black sides; never auto-chosen). `crop_reframe@1` exists in the schema only (no intelligent cropping,
by owner decision) and raises NotImplementedError.

Inputs must be display-oriented SDR BT.709 media (edit proxies via `ingest.pipeline.edit_proxy_for`, or photo
previews). Container rotation (e.g. DJI -180) is applied by FFmpeg's decoder and accounted for in the geometry.
Encoding is libx264 with fixed threads and bitexact flags: same recipe + same input => byte-identical output.

FramingParams / FramingRecipe are defined in `core.models` (T7) and re-exported here.
"""
from __future__ import annotations

import logging
import math
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from travelstudio.core.atomic import atomic_output
# T7: the framing recipe models live in core.models (registered, schema goldens); re-exported here.
from travelstudio.core.models import FramingParams, FramingRecipe, FramingRecipeId  # noqa: F401
from travelstudio.ingest.probe import ToolError, parse_streams, primary_video, run_ffprobe

FRAMING_SCHEMA_VERSION = "1.0.0"
RecipeId = FramingRecipeId
FILL_FRAME_TOLERANCE = 0.02            # landscape within 2% of the output aspect => fill_frame
DELIVERY_FPS = "30000/1001"
_HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}
MAX_PAD_FRAMES = 2                     # end-of-source rounding slack that may be filled by holding the last frame
_log = logging.getLogger(__name__)


class FramingError(RuntimeError):
    pass


def default_framing(display_w: int, display_h: int, params: dict | FramingParams | None = None,
                    out_w: int = 1920, out_h: int = 1080) -> FramingRecipe:
    """Vertical/square => blurred_fill; landscape within 2% of the output aspect => fill_frame; any other landscape
    aspect (4:3, 3:2, scope) => blurred_fill. Never pillarbox or crop_reframe."""
    if isinstance(params, FramingParams):
        params = params.model_dump()
    p = FramingParams(**(params or {}))
    aspect = display_w / display_h
    if aspect > 1 and abs(aspect / (out_w / out_h) - 1) <= FILL_FRAME_TOLERANCE:
        return FramingRecipe(recipe_id="fill_frame@1", params=p)
    return FramingRecipe(recipe_id="blurred_fill@1", params=p)


def recipe_for(cfg, display_w: int, display_h: int) -> FramingRecipe:
    """The default recipe for a source, with the owner's `framing.params` overrides from project.yaml."""
    framing = getattr(cfg, "framing", None)
    return default_framing(display_w, display_h, params=getattr(framing, "params", None) or {})


class CoverFraming(BaseModel):
    """`cover@1` (vertical canvas only, `render.vertical`): scale the source to COVER the canvas (aspect preserved,
    never stretched) and crop the excess at (`centre_x`, `centre_y`) (0.5, 0.5 = centred). It is deliberately not a
    `FramingRecipe` (whose ids and schema golden are frozen) and is never chosen for the 16:9 cut. Duck-typed into
    `filtergraph` / `fg_box` / `render_framed` through `kind`, `recipe_id`, `digest()` and `model_dump()`."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    recipe_id: Literal["cover@1"] = "cover@1"
    centre_x: float = Field(default=0.5, ge=0, le=1)
    centre_y: float = Field(default=0.5, ge=0, le=1)

    @property
    def kind(self) -> str:
        return "cover"

    def digest(self) -> str:
        import hashlib
        import json
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()


def cover_geometry(src_w: int, src_h: int, out_w: int, out_h: int, centre_x: float = 0.5,
                   centre_y: float = 0.5) -> dict:
    """Scaled size (even, >= the canvas on both axes) and crop offset of a cover fit, plus the normalised source
    window that stays visible and the upscale factor (> 1 means the source is enlarged)."""
    s = max(out_w / src_w, out_h / src_h)
    sw, sh = max(out_w, _even(src_w * s)), max(out_h, _even(src_h * s))
    x = int(round((sw - out_w) * min(max(centre_x, 0.0), 1.0)))
    y = int(round((sh - out_h) * min(max(centre_y, 0.0), 1.0)))
    return {"scaled": (sw, sh), "crop_xy": (x, y), "upscale": round(s, 4),
            "window": (x / sw, y / sh, (x + out_w) / sw, (y + out_h) / sh),
            "kept_area": round(out_w * out_h / (sw * sh), 4)}


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _num(x: float) -> str:
    return f"{float(x):.6g}"


def fg_box(recipe: FramingRecipe, src_w: int, src_h: int, out_w: int = 1920, out_h: int = 1080
           ) -> tuple[int, int, int, int]:
    """(x, y, w, h) of the foreground in the output: fit inside the frame, aspect preserved, never upscaled beyond
    `fg_max_upscale`, even sizes and offsets (yuv420 chroma-aligned)."""
    if recipe.kind in ("fill_frame", "cover"):
        return 0, 0, out_w, out_h
    s = min(out_w / src_w, out_h / src_h, recipe.params.fg_max_upscale)
    w, h = min(_even(src_w * s), out_w), min(_even(src_h * s), out_h)
    return (out_w - w) // 4 * 2, (out_h - h) // 4 * 2, w, h


_CS = "out_color_matrix=bt709:out_range=tv"
_TAGS = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"


ROTATION_FIX_FILTERS = {0: "", 90: "transpose=1,", 180: "hflip,vflip,", 270: "transpose=2,"}


def rotation_fix_filter(deg: int) -> str:
    """Explicit display-rotation correction in CLOCKWISE degrees as the viewer sees it (90 = turn the picture a
    quarter turn clockwise; note FFmpeg's display-matrix angle is counter-clockwise), applied after the decoder's
    own autorotation."""
    d = int(deg) % 360
    if d not in ROTATION_FIX_FILTERS:
        raise FramingError(f"rotation fix {deg} is not a multiple of 90")
    return ROTATION_FIX_FILTERS[d]


def filtergraph(recipe: FramingRecipe, src_w: int, src_h: int, out_w: int = 1920, out_h: int = 1080, *,
                fps: str | None = None, preroll_frames: int = 0, rotate_fix_deg: int = 0) -> str:
    """Pure, deterministic filter_complex string: input `[0:v]` (display-oriented), output `[v]`.
    `fps` resamples to the delivery rate first (by real timestamps, so VFR is handled); `preroll_frames` are extra
    leading frames that only warm up the background's temporal mix and are trimmed from both branches.
    The background's temporal mix is centred (window t-c..t+c, c = (frames-1)//2) so it neither lags nor leads the
    foreground; past the source's last frame the background holds its edge frame."""
    # square pixels first (anamorphic SAR -> display pixels), so every geometry below is in display pixels
    # src_w/src_h are the dimensions AFTER the rotation fix (callers swap them for 90/270)
    head = ("[0:v]" + (f"fps={fps}:start_time=0," if fps else "") + rotation_fix_filter(rotate_fix_deg)
            + "scale='trunc(iw*sar/2)*2':ih,setsar=1,")
    trim = f"trim=start_frame={preroll_frames},setpts=PTS-STARTPTS," if preroll_frames else ""
    if recipe.kind == "cover":                     # vertical canvas (render.vertical): scale to cover, crop
        g = cover_geometry(src_w, src_h, out_w, out_h, recipe.centre_x, recipe.centre_y)
        (sw, sh), (cx, cy) = g["scaled"], g["crop_xy"]
        return (f"{head}{trim}scale={sw}:{sh}:flags=lanczos:{_CS},crop={out_w}:{out_h}:{cx}:{cy},setsar=1,"
                f"format=yuv420p,{_TAGS}[v]")
    p = recipe.params
    if recipe.kind == "crop_reframe":
        raise NotImplementedError("crop_reframe@1 is schema-only: intelligent cropping is out of scope by owner "
                                  "decision (use blurred_fill@1)")
    if recipe.kind == "fill_frame":
        aspect = (src_w / src_h) / (out_w / out_h)
        if abs(aspect - 1) > FILL_FRAME_TOLERANCE:
            raise ValueError(f"fill_frame@1 would crop {abs(aspect - 1):.1%} of a {src_w}x{src_h} source; it allows "
                             f"at most 2% (use blurred_fill@1)")
        return (f"{head}{trim}scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos:{_CS},"
                f"crop={out_w}:{out_h},setsar=1,format=yuv420p,{_TAGS}[v]")
    x, y, w, h = fg_box(recipe, src_w, src_h, out_w, out_h)
    fg = f"scale={w}:{h}:flags=lanczos:{_CS},setsar=1,format=yuv420p"
    if recipe.kind == "pillarbox":
        return f"{head}{trim}{fg},pad={out_w}:{out_h}:{x}:{y}:color=black,setsar=1,format=yuv420p,{_TAGS}[v]"
    # blurred_fill
    bw, bh = max(2, out_w // p.bg_scale_div), max(2, out_h // p.bg_scale_div)
    bg = [f"scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=area:{_CS}", f"crop={bw}:{bh}",
          "format=yuv444p"]
    ahead = tmix_lookahead(p)
    if p.bg_tmix_frames > 1:
        bg += [f"tpad=stop_mode=clone:stop={ahead}", f"tmix=frames={p.bg_tmix_frames}"]
    if preroll_frames + ahead:
        bg.append(f"trim=start_frame={preroll_frames + ahead},setpts=PTS-STARTPTS")
    if p.blur_sigma > 0:
        bg.append(f"gblur=sigma={_num(p.blur_sigma)}")
    bg.append(f"eq=brightness={_num(p.bg_brightness)}:saturation={_num(p.bg_saturation)}")
    if p.vignette > 0:
        # ffmpeg vignette: corner factor = cos(angle)^4  =>  angle for the requested corner darkening
        bg.append(f"vignette=angle={_num(math.acos((1 - p.vignette) ** 0.25))}")
    bg += [f"scale={out_w}:{out_h}:flags=bicubic", "format=yuv420p"]
    return (f"{head}split=2[fgsrc][bgsrc];"
            f"[bgsrc]{','.join(bg)}[bg];"
            f"[fgsrc]{trim}{fg}[fg];"
            f"[bg][fg]overlay={x}:{y}:eof_action=endall:format=yuv420,setsar=1,{_TAGS}[v]")


def tmix_lookahead(params: FramingParams) -> int:
    """Frames after t that the centred background mix reads (the rest of the window, frames-1-c, is before t)."""
    return (params.bg_tmix_frames - 1) // 2 if params.bg_tmix_frames > 1 else 0


def _probe_source(path: Path, ffprobe: str) -> dict:
    try:
        fp = run_ffprobe(path, ffprobe)
    except ToolError as exc:
        raise FramingError(str(exc)) from exc
    v = primary_video(parse_streams(fp))
    if v is None or not v.width or not v.height:
        raise FramingError(f"{Path(path).name}: no video stream")
    if (v.color_transfer or "") in _HDR_TRANSFERS:
        raise FramingError(f"{Path(path).name} is HDR ({v.color_transfer}); render from its SDR edit proxy "
                           f"(ingest.pipeline.edit_proxy_for)")
    raw = next((s for s in fp.get("streams", []) if s.get("index") == v.index), {})
    sar = Fraction(1)
    if raw.get("sample_aspect_ratio") not in (None, "N/A", "0:1", "1:1"):
        sar = Fraction(raw["sample_aspect_ratio"].replace(":", "/"))
    w, h = v.width, v.height
    if abs(v.rotation) % 180 == 90:                 # FFmpeg's autorotate transposes; the SAR inverts with it
        w, h, sar = h, w, 1 / sar
    if sar != 1:                                    # same arithmetic as the graph's square-pixel prefix
        w = int(w * sar) // 2 * 2
    dur = v.duration
    if dur is None:
        try:
            dur = float(fp.get("format", {}).get("duration"))
        except (TypeError, ValueError):
            dur = None
    def _t(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    # FFmpeg's input -ss is relative to the container start (earliest stream); start_s is relative to the video
    # stream's first frame, so the video stream's own offset is added to the seek.
    v_start, f_start = _t(raw.get("start_time")), _t(fp.get("format", {}).get("start_time"))
    offset = max(0.0, (v_start or 0.0) - (f_start or 0.0))
    return {"display": (w, h), "duration": dur, "start_offset": offset, "rotation": v.rotation, "sar": sar}


def _still_size(path: Path) -> tuple[int, int]:
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as im:
            orientation = im.getexif().get(0x0112, 1)
            size = im.size
    except (OSError, UnidentifiedImageError) as exc:
        raise FramingError(f"{Path(path).name}: not a readable image ({exc})") from exc
    if orientation not in (None, 1):
        raise FramingError(f"{Path(path).name} carries EXIF orientation {orientation}; frame a display-oriented "
                           f"preview instead")
    return size


def _encode_args(threads: int, crf: int) -> list[str]:
    return ["-an", "-sn", "-dn", "-fps_mode", "passthrough",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-threads", str(threads),
            "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-color_range", "tv", "-video_track_timescale", "30000",
            "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-movflags", "+faststart"]


def _run_count(cmd: list[str], tmp: Path, ffprobe: str, timeout: int) -> int:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise FramingError("ffmpeg timed out while framing") from exc
    if proc.returncode != 0:
        raise FramingError(f"ffmpeg failed: {proc.stderr.strip()[-400:]}")
    try:
        v = primary_video(parse_streams(run_ffprobe(tmp, ffprobe)))
    except ToolError as exc:
        raise FramingError(str(exc)) from exc
    return (v.frame_count or 0) if v is not None else 0


def _run_and_check(cmd: list[str], tmp: Path, n: int, ffprobe: str, timeout: int) -> None:
    got = _run_count(cmd, tmp, ffprobe, timeout)
    if got != n:
        raise FramingError(f"framed output has {got} frames, expected {n}")


def _check_request(start_s: float, dur_s: float, fps: Fraction) -> int:
    if start_s < 0 or dur_s <= 0:
        raise FramingError(f"invalid segment start={start_s} dur={dur_s}")
    n = round(Fraction(dur_s).limit_denominator(1_000_000) * fps)
    if n < 1:
        raise FramingError(f"segment of {dur_s}s is shorter than one frame")
    return n


def render_framed(src_path: Path, start_s: float, dur_s: float, recipe: FramingRecipe, out_path: Path,
                  fps: str = DELIVERY_FPS, out_w: int = 1920, out_h: int = 1080, *,
                  expect_display: Optional[tuple[int, int]] = None, ffmpeg: str = "ffmpeg",
                  ffprobe: str = "ffprobe", threads: int = 4, crf: int = 18, timeout: int = 3600,
                  rotate_fix_deg: int = 0) -> dict:
    """Render `dur_s` seconds of `src_path` from `start_s` into a framed 1920x1080 clip with exactly
    round(dur_s * fps) frames. Video only (audio is T15).

    Timing contract: `start_s` is real presentation time in seconds from the video stream's FIRST frame (its
    start_time, normalised even when the container/audio starts earlier). Output frame i shows the source frame
    nearest to start_s + i/fps (FFmpeg `fps` filter on real timestamps, so VFR and slo-mo files are timed by pts,
    not by nominal frame rate). The segment must lie inside the source (refused otherwise, never padded); only if
    FFmpeg's rounding leaves the last <= MAX_PAD_FRAMES (2) grid points without a source frame are they filled by
    holding the last frame, reported as `padded_frames` (and logged).
    `expect_display` (the asset's display size) guards against a proxy whose rotation was not applied.
    `rotate_fix_deg` (0 = none, the default and v1 behaviour) is an explicit EDL correction applied after the
    decoder's own autorotation (180 = hflip+vflip, 90/270 = transpose)."""
    src_path, out_path = Path(src_path), Path(out_path)
    rate = Fraction(fps)
    n = _check_request(start_s, dur_s, rate)
    info = _probe_source(src_path, ffprobe)
    sw, sh = info["display"]
    if int(rotate_fix_deg) % 180 == 90:
        if info["sar"] != 1:
            raise FramingError(f"{src_path.name}: a 90/270 rotation fix on an anamorphic source is not supported")
        sw, sh = sh, sw
    if expect_display is not None:
        ew, eh = expect_display
        if abs((sw / sh) / (ew / eh) - 1) > 0.01:
            raise FramingError(f"{src_path.name}: display aspect {sw}x{sh} does not match the asset's {ew}x{eh} "
                               f"(rotation not applied?)")
    end = start_s + n / rate
    if info["duration"] is not None and end > info["duration"] + 0.5 / float(rate):
        raise FramingError(f"{src_path.name}: segment {start_s:.3f}+{float(n / rate):.3f}s runs beyond the source "
                           f"({info['duration']:.3f}s)")
    k = ahead = 0
    if recipe.kind == "blurred_fill" and recipe.params.bg_tmix_frames > 1:
        ahead = tmix_lookahead(recipe.params)
        k = min(recipe.params.bg_tmix_frames - 1 - ahead, math.floor(start_s * rate))
    seek = max(0.0, start_s - float(k / rate)) + info["start_offset"]
    graph = filtergraph(recipe, sw, sh, out_w, out_h, fps=fps, preroll_frames=k, rotate_fix_deg=rotate_fix_deg)
    padded = 0
    t0 = time.monotonic()
    with atomic_output(out_path) as tmp:
        def cmd_for(pad: int) -> list[str]:
            g = graph if not pad else graph[:-len("[v]")] + f"[v0];[v0]tpad=stop_mode=clone:stop={pad}[v]"
            cmd = [ffmpeg, "-nostdin", "-v", "error", "-y"]
            if seek > 0:
                cmd += ["-ss", f"{seek:.6f}"]
            return cmd + ["-t", f"{float((k + n + ahead + 3) / rate):.6f}", "-i", str(src_path), "-filter_complex",
                          g, "-map", "[v]", "-frames:v", str(n)] + _encode_args(threads, crf) + [str(tmp)]
        got = _run_count(cmd_for(0), tmp, ffprobe, timeout)
        if n - MAX_PAD_FRAMES <= got < n:
            padded = n - got
            _log.warning("%s: last %d frame(s) of %.3f+%.3fs held from the final source frame (rounding slack)",
                         src_path.name, padded, start_s, float(n / rate))
            got = _run_count(cmd_for(padded), tmp, ffprobe, timeout)
        if got != n:
            raise FramingError(f"framed output has {got} frames, expected {n}")
    elapsed = time.monotonic() - t0
    return {"path": str(out_path), "frames": n, "fps": fps, "fg_box": list(fg_box(recipe, sw, sh, out_w, out_h)),
            "src_display": [sw, sh], "recipe_id": recipe.recipe_id, "recipe_digest": recipe.digest(),
            "recipe": recipe.model_dump(mode="json"), "start_s": start_s, "dur_s": dur_s, "seek_s": seek,
            "preroll_frames": k, "padded_frames": padded, "render_s": round(elapsed, 3),
            **({"rotate_fix_deg": int(rotate_fix_deg) % 360} if int(rotate_fix_deg) % 360 else {}),
            "speed_x": round(float(n / rate) / elapsed, 2) if elapsed > 0 else None}


def render_framed_still(image_path: Path, dur_s: float, recipe: FramingRecipe, out_path: Path,
                        move: Any = None, fps: str = DELIVERY_FPS, out_w: int = 1920, out_h: int = 1080, *,
                        ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe", threads: int = 4, crf: int = 18,
                        timeout: int = 600) -> dict:
    """A display-oriented still (photo preview) held for `dur_s`, framed with the same recipe. `move` is the T14
    photo-move hook; only a static hold exists now."""
    if move is not None:
        raise NotImplementedError("photo moves arrive in T14; render_framed_still is static for now")
    image_path, out_path = Path(image_path), Path(out_path)
    rate = Fraction(fps)
    n = _check_request(0.0, dur_s, rate)
    sw, sh = _still_size(image_path)
    graph = filtergraph(recipe, sw, sh, out_w, out_h)
    t0 = time.monotonic()
    with atomic_output(out_path) as tmp:
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", fps, "-i", str(image_path),
               "-filter_complex", graph, "-map", "[v]", "-frames:v", str(n)] + _encode_args(threads, crf) + [str(tmp)]
        _run_and_check(cmd, tmp, n, ffprobe, timeout)
    elapsed = time.monotonic() - t0
    return {"path": str(out_path), "frames": n, "fps": fps, "fg_box": list(fg_box(recipe, sw, sh, out_w, out_h)),
            "src_display": [sw, sh], "recipe_id": recipe.recipe_id, "recipe_digest": recipe.digest(),
            "recipe": recipe.model_dump(mode="json"), "dur_s": dur_s, "render_s": round(elapsed, 3)}
