"""Compare two VFX treatments (E1 T13): normalise, blind LEFT/RIGHT pair, objective diff report, optional review.

Lessons encoded:
- Absolute model scores are unreliable: the review is a BLIND pairwise comparison. The sides are only ever called
  LEFT and RIGHT; the order is random; `KEY.json` (the unblinding key) stays in the local compare dir and is never
  uploaded; the uploaded files live in `upload/` with neutral names (`sbs.mp4`, `sheet.jpg`).
- Gemini samples video at ~1 fps and misses sub-second transitions: the side-by-side plays the clip at normal speed
  and then the DENSE window again slowed (2x by default), plus a contact sheet of that window.
- Objective checks (frame counts, black/frozen frames, PSNR between the candidates) are measured locally and are
  reported separately from the model's opinion. `parse_verdict` returns None rather than guessing.
- Same display transform for both sides: SDR BT.709 tags are forced (`setparams` + x264 VUI);
  HDR (HLG/PQ) inputs are refused (tone-map them first, the same way for both).
"""
from __future__ import annotations

import json
import random
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from travelstudio.vfx import mediaqa, protect
from travelstudio.vfx.manifest import now
from travelstudio.vfx.review import TASK_PREFIX, _free

FPS = "30000/1001"
HDR_TRC = {"arib-std-b67", "smpte2084"}
BT709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
X264 = ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", "-map_metadata", "-1", "-map_chapters", "-1"]
SHEET_ROWS = 6
DEFAULT_CRITERIA = """Assess, citing timecodes (s):
1. Photorealism and integration with the real plates.  2. Spatial and camera continuity.
3. Believability of the motion.  4. Light, colour and refraction match.
5. Visible masks, seams, edges, texture stretching or glitches.  6. Overall impact at normal playback speed."""
VERDICT_RE = re.compile(r"WINNER:\s*(LEFT|RIGHT|NEITHER)\s*,\s*MARGIN:\s*(CLEAR|MARGINAL)\b", re.I)


def _ff(args: list[str]) -> None:
    p = subprocess.run([mediaqa.FFMPEG, "-nostdin", "-v", "error", *args], capture_output=True,
                       timeout=mediaqa.TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.decode(errors='replace')[-800:]}")


def _display(path: Path) -> dict:
    """Display width/height (rotation applied, as ffmpeg decodes it) and the transfer characteristic."""
    out = subprocess.run([mediaqa.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,color_transfer:stream_side_data=rotation", "-of", "json", str(path)],
                         capture_output=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}")
    s = (json.loads(out.stdout).get("streams") or [{}])[0]
    rot = next((int(d.get("rotation", 0)) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    w, h = int(s["width"]), int(s["height"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    return {"w": w, "h": h, "trc": s.get("color_transfer")}


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def normalise(a: Path, b: Path, out_dir: Path, *, fps: str = FPS, height: int = 960,
              interval: Optional[tuple[float, float]] = None) -> tuple[Path, Path]:
    """Same fps, frame size (A's aspect; B letterboxed if it differs), duration and BT.709 tags for both."""
    a, b, out_dir = Path(a), Path(b), Path(out_dir)
    da, db_ = _display(a), _display(b)
    for p, d in ((a, da), (b, db_)):
        if d["trc"] in HDR_TRC:
            raise ValueError(f"{p.name} is HDR ({d['trc']}): tone-map both sides the same way before comparing")
    w, h = _even(height * da["w"] / da["h"]), _even(height)
    if interval is not None:
        start, end = float(interval[0]), float(interval[1])
        if not end > start >= 0:
            raise ValueError(f"bad interval {interval}")
    else:
        pa, pb = mediaqa.probe(a), mediaqa.probe(b)
        start, end = 0.0, min(pa["video_s"], pb["video_s"])
    n = int(round((end - start) * Fraction(fps)))
    if n < 1:
        raise ValueError("interval shorter than one frame")
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for src, name in ((a, "a_norm.mp4"), (b, "b_norm.mp4")):
        dst = _free(out_dir / name)
        vf = (f"trim=start={start}:end={end},setpts=PTS-STARTPTS,fps={fps},"
              f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
              f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,{BT709},format=yuv420p")
        _ff(["-i", str(src), "-map", "0:v:0", "-vf", vf, "-frames:v", str(n), "-an", *X264, str(dst)])
        outs.append(dst)
    fa, fb = mediaqa.probe(outs[0])["frames"], mediaqa.probe(outs[1])["frames"]
    if fa is None or fb is None or abs(fa - fb) > 1:
        raise ValueError(f"frame counts differ after normalisation: {fa} vs {fb} (a source is shorter than the "
                         f"interval {start}-{end} s)")
    return outs[0], outs[1]


def _order(rng: random.Random) -> tuple[str, str]:
    return ("A", "B") if rng.random() < 0.5 else ("B", "A")


def _sheet(left: Path, right: Path, window: tuple[float, float], fps: str, out: Path) -> Path:
    p = mediaqa.probe(left)
    w, h = p["width"], p["height"]
    f0 = int(round(window[0] * Fraction(fps)))
    f1 = max(f0, min(int(round(window[1] * Fraction(fps))) - 1, (p["frames"] or 1) - 1))
    idx = sorted({int(round(x)) for x in np.linspace(f0, f1, SHEET_ROWS)})
    la, ra = mediaqa.frames_rgb(left, w, h, idx), mediaqa.frames_rgb(right, w, h, idx)
    rows = [np.concatenate([la[i], ra[i]], axis=1) for i in range(min(len(la), len(ra)))]
    Image.fromarray(np.concatenate(rows, axis=0)).save(_free(out), quality=90)
    return out


def blind_pair(a_n: Path, b_n: Path, out_dir: Path, *, rng: Optional[random.Random] = None,
               dense: Optional[tuple[float, float]] = None, slow: float = 2, fps: str = FPS) -> dict:
    """Random LEFT/RIGHT side-by-side (normal speed, then the dense window slowed) + contact sheet; KEY.json local."""
    rng = rng or random.SystemRandom()
    out_dir = Path(out_dir)
    up = out_dir / "upload"
    up.mkdir(parents=True, exist_ok=True)
    key_path = _free(out_dir / "KEY.json")
    cand = {"A": Path(a_n), "B": Path(b_n)}
    left, right = _order(rng)
    dur = mediaqa.probe(cand["A"])["video_s"]
    s, e = (0.0, dur) if dense is None else (float(dense[0]), float(dense[1]))
    if not e > s >= 0:
        raise ValueError(f"bad dense window {dense}")
    sbs = _free(up / "sbs.mp4")
    fc = (f"[0:v][1:v]hstack=inputs=2:shortest=1,split[n][d];[n]setpts=PTS-STARTPTS[ns];"
          f"[d]trim=start={s}:end={e},setpts={slow:g}*(PTS-STARTPTS)[ds];"
          f"[ns][ds]concat=n=2:v=1:a=0,fps={fps},{BT709},format=yuv420p[v]")
    _ff(["-i", str(cand[left]), "-i", str(cand[right]), "-filter_complex", fc, "-map", "[v]", "-an", *X264,
         str(sbs)])
    sheet = _sheet(cand[left], cand[right], (s, e), fps, up / "sheet.jpg")
    key = {"LEFT": {"candidate": left, "file": str(cand[left])}, "RIGHT": {"candidate": right, "file": str(cand[right])},
           "note": "unblinding key: local only, never uploaded"}
    key_path.write_text(json.dumps(key, indent=1))
    return {"key": str(key_path), "sbs": str(sbs), "sheet": str(sheet), "uploads": [str(sbs), str(sheet)],
            "labels": ["LEFT", "RIGHT"], "dense": [s, e], "slow": slow, "normal_s": dur}


def _label_png(text: str, out: Path, height: int) -> Path:
    size = max(10, height // 24)
    im = Image.new("RGBA", (size * max(2, len(text)) // 1 + 8, size + 8), (0, 0, 0, 160))
    ImageDraw.Draw(im).text((4, 2), text, fill=(255, 255, 255, 255))
    im.save(out)
    return out


def synced_ab(a: Path, b: Path, out: Path, labels: Sequence[str] = ("A", "B"), *, height: int = 960,
              fps: str = FPS) -> Path:
    """Labelled, frame-locked side-by-side for HUMAN review (labels are allowed here; never upload this)."""
    out = _free(Path(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    d = _display(Path(a))
    w, h = _even(height * d["w"] / d["h"]), _even(height)
    la = _label_png(str(labels[0]), out.with_name(out.stem + "_labelA.png"), h)
    lb = _label_png(str(labels[1]), out.with_name(out.stem + "_labelB.png"), h)
    side = (f"setpts=PTS-STARTPTS,fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1")
    fc = (f"[0:v]{side}[a];[1:v]{side}[b];[a][2:v]overlay=4:4[al];[b][3:v]overlay=4:4[bl];"
          f"[al][bl]hstack=inputs=2:shortest=1,{BT709},format=yuv420p[v]")
    try:
        _ff(["-i", str(a), "-i", str(b), "-i", str(la), "-i", str(lb), "-filter_complex", fc, "-map", "[v]", "-an",
             *X264, str(out)])
    finally:
        la.unlink(missing_ok=True)
        lb.unlink(missing_ok=True)
    return out


def step_sheet(a: Path, b: Path, frames: Sequence[int], out: Path) -> Path:
    """Full-resolution rows [A | B] at the listed frame indices (PNG, for 1:1 inspection)."""
    out = _free(Path(out))
    pa, pb = mediaqa.probe(a), mediaqa.probe(b)
    fa = mediaqa.frames_rgb(Path(a), pa["width"], pa["height"], list(frames))
    fb = mediaqa.frames_rgb(Path(b), pa["width"], pa["height"], list(frames))   # B scaled to A's size
    if len(fa) != len(frames) or len(fb) != len(frames):
        raise ValueError(f"frames {list(frames)} not all present (A {len(fa)}, B {len(fb)} decoded)")
    rows = [np.concatenate([fa[i], fb[i]], axis=1) for i in range(len(frames))]
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out)
    return out


def diff_report(a_n: Path, b_n: Path, *, max_w: int = 270) -> dict:
    """Objective, local measurements: frame counts, per-frame PSNR between candidates, black/frozen frames."""
    p = mediaqa.probe(a_n)
    w = min(max_w, p["width"])
    w -= w % 2
    h = _even(p["height"] * w / p["width"])
    fa, fb = mediaqa.frames_rgb(Path(a_n), w, h), mediaqa.frames_rgb(Path(b_n), w, h)
    n = min(len(fa), len(fb))
    ps = [round(mediaqa.psnr(fa[i], fb[i]), 2) for i in range(n)]
    side = lambda arr: {"black": mediaqa.black_frames(arr), "frozen": mediaqa.frozen_frames(arr) if len(arr) > 1 else [],
                        "clip_pct": mediaqa.clip_pct(arr)}
    return {"frames": [len(fa), len(fb)], "psnr_per_frame": ps, "psnr_min": min(ps) if ps else None,
            "psnr_mean": round(float(np.mean(ps)), 2) if ps else None,
            "identical": bool(ps) and all(x >= mediaqa.PSNR_CAP for x in ps) and len(fa) == len(fb),
            "a": side(fa), "b": side(fb), "decoded_size": [w, h]}


def parse_verdict(text: Optional[str]) -> Optional[dict]:
    """The exact closing line, or None. Several DIFFERENT verdicts are ambiguous -> None (never guessed)."""
    if not text:
        return None
    found = {(m.group(1).upper(), m.group(2).upper()) for m in VERDICT_RE.finditer(text.replace("*", "").replace("`", ""))}
    if len(found) != 1:
        return None
    w, m = found.pop()
    return {"winner": w, "margin": m}


def review_prompt(criteria: str, normal_s: float, dense: Sequence[float], slow: float) -> str:
    s, e = dense
    return f"""You are an exacting senior VFX supervisor. The silent clip shows two competing treatments of the same shot
SIDE BY SIDE (LEFT and RIGHT), frame-locked: first at normal speed (0-{normal_s:.2f} s), then the window {s:.2f}-{e:.2f} s
again slowed {slow:g}x so that you can inspect it densely (video is sampled at about one frame per second). The image is a
contact sheet of that window: each row is LEFT | RIGHT at the same moment.
{criteria}
For each criterion say LEFT, RIGHT or EQUAL with one sentence of evidence and timecodes. List the single worst defect of
each side. Do not give absolute scores. Then: which treatment is more convincing at normal playback speed, and is it
CLEARLY better or only marginally?
End with exactly: WINNER: <LEFT|RIGHT|NEITHER>, MARGIN: <CLEAR|MARGINAL>"""


def _md(res: dict) -> str:
    o = res["objective"]
    lines = ["# Compare", "", f"- A: `{res['a']}`", f"- B: `{res['b']}`",
             f"- dense window: {res['window'][0]}-{res['window'][1]} s (slowed {res['blind']['slow']}x in the upload)",
             f"- blind key: `{res['blind']['key']}` (local only)", "",
             "## Objective checks (measured locally)", "",
             f"- frames A/B: {o['frames'][0]} / {o['frames'][1]}",
             f"- PSNR A vs B: min {o['psnr_min']} dB, mean {o['psnr_mean']} dB (how different the treatments are, "
             "not which is better)",
             f"- black frames: A {o['a']['black'] or 'none'}; B {o['b']['black'] or 'none'}",
             f"- frozen frames: A {o['a']['frozen'] or 'none'}; B {o['b']['frozen'] or 'none'}", "",
             "## Model preference (blind pairwise; opinion, not measurement)", ""]
    rv = res["review"]
    if rv is None:
        lines.append("Review not run (no `--review`): no model opinion, no cloud cost.")
    else:
        v = rv["verdict"]
        if v is None:
            lines.append("Verdict line missing or ambiguous: NOT parsed (never guessed). Read `review/response.md`.")
        else:
            lines.append(f"- blind verdict: {v['winner']} ({v['margin']}) -> candidate "
                         f"**{rv['winner_candidate'] or 'NEITHER'}** after unblinding")
        lines.append(f"- cost: ${rv['cost_usd']:.4f}; full reasoning and trade-offs per criterion: `review/response.md`")
    lines += ["", "## Trade-offs", "",
              "The per-criterion LEFT/RIGHT/EQUAL evidence in the response is the trade-off list; objective flags above "
              "override model opinion where they conflict. A preference is not an approval: the owner decides."]
    return "\n".join(lines) + "\n"


def run_compare(a: Path, b: Path, out_dir: Path, *, window: tuple[float, float], criteria: str = DEFAULT_CRITERIA,
                review: bool = False, rng: Optional[random.Random] = None, fps: str = FPS, height: int = 960,
                interval: Optional[tuple[float, float]] = None, slow: float = 2,
                reviewer: Optional[Callable] = None) -> dict:
    """Normalise -> blind pair -> objective report -> (only if `review`) blind model review -> compare.json/COMPARE.md."""
    a, b, out_dir = Path(a), Path(b), Path(out_dir)
    if protect.is_protected(out_dir):
        raise PermissionError(f"{out_dir} is protected")
    if (out_dir / "compare.json").exists():
        raise FileExistsError(f"{out_dir} already holds a compare: use a fresh directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    a_n, b_n = normalise(a, b, out_dir / "normalised", fps=fps, height=height, interval=interval)
    bp = blind_pair(a_n, b_n, out_dir, rng=rng, dense=window, slow=slow, fps=fps)
    res = {"created": now(), "a": str(a), "b": str(b), "window": list(window),
           "interval": list(interval) if interval else None, "normalised": [str(a_n), str(b_n)], "blind": bp,
           "objective": diff_report(a_n, b_n), "review": None}
    if review:
        if reviewer is None:
            from travelstudio.vfx import review as _review
            reviewer = _review.call
        prompt = review_prompt(criteria, bp["normal_s"], bp["dense"], slow)
        r = reviewer([("video/mp4", Path(bp["sbs"]), "Side-by-side: LEFT | RIGHT"),
                      ("image/jpeg", Path(bp["sheet"]), "Contact sheet of the slowed window: LEFT | RIGHT")],
                     prompt, TASK_PREFIX + "compare", out_dir / "review")
        v = parse_verdict(r.get("text"))
        key = json.loads(Path(bp["key"]).read_text())
        wc = None if v is None else ("NEITHER" if v["winner"] == "NEITHER" else key[v["winner"]]["candidate"])
        res["review"] = {"out_dir": str(out_dir / "review"), "cost_usd": float(r.get("cost_usd") or 0.0),
                         "verdict": v, "winner_candidate": wc}
    (out_dir / "compare.json").write_text(json.dumps(res, indent=1))
    (out_dir / "COMPARE.md").write_text(_md(res))
    return res
