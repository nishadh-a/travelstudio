"""Gemini review for VFX (E1 T12) with its OWN ledger and cap ($3 by default; separate from the project's own cap).

- Ledger: `vfx_root()/ledger.sqlite` via `catalog.db.connect` (cost_ledger + upload_audit; the other tables are unused).
  Every row this module writes has a task starting with `vfx2:`; `spent()` sums only those rows.
- Model and prices: the demo-trip `project.yaml` inference block (`core.project.load_config`).
- `call()` order is load-bearing: estimate -> refuse over the cap -> refuse a non-derived/located upload ->
  audit row per part -> send -> ledger (the actual cost, or the ESTIMATE under `<task>:unconfirmed` on a transport
  error, then re-raise) -> prompt.txt / response.md / upload_log.json.
- The ADC token exists only inside `vertex_transport` (an HTTP header). It is never returned, logged or written.
- Uploads are derived, metadata-stripped clips only (`derive_clip` adds `-map_metadata -1 -map_chapters -1`):
  a part under a protected path (originals, frozen packages) is refused, and so is media with location tags.
- Gemini samples video at ~1 fps: sub-second transitions need the dense window slowed (`derive_clip(slow=...)`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from travelstudio.catalog import db
from travelstudio.inference.providers.vertex import adc_token, endpoint
from travelstudio.vfx import mediaqa, protect
from travelstudio.vfx.paths import vfx_root

VFX_BUDGET_USD = 3.0                      # default hard cap for paid reviews
TASK_PREFIX = "vfx2:"
POLICY = "owner_vfx_budget"
PROVIDER = "vertex_ai"
EST_IN, EST_OUT, EST_MARGIN = 12000, 9000, 1.5
TIMEOUT_S = 600
MEDIA_PREFIXES = ("video/", "image/", "audio/")
DEFAULT_PROJECT = Path.home() / "TravelStudio" / "projects" / "demo-trip"

Transport = Callable[[str, dict, float], dict]       # (url, body, timeout) -> parsed JSON response


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class ReviewConfig:
    model: str
    gcp_project: str
    gcp_location: str
    price_in: float                        # USD per 1M input tokens
    price_out: float                       # USD per 1M output tokens


def load_review_config(project_root: Optional[Path] = None) -> ReviewConfig:
    from travelstudio.core.project import ProjectPaths, load_config
    ic = load_config(ProjectPaths(Path(project_root or DEFAULT_PROJECT)).config).inference
    if ic.provider != PROVIDER or not ic.model or not ic.gcp_project:
        raise ValueError(f"project inference is not a pinned vertex_ai model (provider={ic.provider!r})")
    if ic.price_input_per_mtok is None or ic.price_output_per_mtok is None:
        raise ValueError("project inference has no prices: the cost cap cannot be enforced")
    return ReviewConfig(ic.model, ic.gcp_project, ic.gcp_location, ic.price_input_per_mtok, ic.price_output_per_mtok)


def ledger_path() -> Path:
    return vfx_root() / "ledger.sqlite"


def ledger():
    return db.connect(ledger_path())


def spent(conn=None) -> float:
    conn = conn or ledger()
    return float(conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM cost_ledger WHERE task LIKE ?",
                              (TASK_PREFIX + "%",)).fetchone()[0])


def remaining(conn=None) -> float:
    return VFX_BUDGET_USD - spent(conn)


def estimate(cfg: ReviewConfig) -> float:
    return (EST_IN * cfg.price_in + EST_OUT * cfg.price_out) / 1e6 * EST_MARGIN


def _task(task: str) -> str:
    return task if task.startswith(TASK_PREFIX) else TASK_PREFIX + task


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def default_privacy_check(path: Path, mime: str) -> None:
    """Derived uploads only: refuse protected paths (originals, frozen work) and media carrying location tags."""
    path = Path(path)
    if protect.is_protected(path):
        raise PermissionError(f"{path} is protected (originals/frozen): upload a derived copy instead")
    if mime.startswith(("video/", "image/", "audio/")):
        if mediaqa.location_tags(mediaqa.probe(path)):
            raise PermissionError(f"{path} carries location tags: derive it with -map_metadata -1")


def vertex_transport(url: str, body: dict, timeout: float) -> dict:
    """POST with an ADC bearer token. The token lives only in this frame's request header."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + adc_token(),
                                          "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def _write(path: Path, text: str) -> None:
    path.write_text(text)


def call(parts: Sequence[tuple[str, Path, Optional[str]]], prompt: str, task: str, out_dir: Path, *,
         media_res: str = "MEDIA_RESOLUTION_HIGH", transport: Optional[Transport] = None,
         config: Optional[ReviewConfig] = None, privacy_check: Callable[[Path, str], None] = default_privacy_check,
         timeout: float = TIMEOUT_S, video_fps: Optional[float] = None, json_response: bool = False,
         temperature: float = 0.3, est_in: Optional[int] = None) -> dict:
    """`video_fps`: frames per second the model samples from each video part (Gemini `videoMetadata.fps`; the API
    default is ~1 fps, which cannot judge motion). `json_response`: ask for application/json output. `est_in`: input-token
    estimate for the budget pre-check (dense video sampling sends far more than the default EST_IN)."""
    if not parts:
        raise ValueError("no parts to review")
    task = _task(task)
    out_dir = Path(out_dir)
    if protect.is_protected(out_dir):
        raise PermissionError(f"{out_dir} is protected")
    if (out_dir / "response.md").exists() or (out_dir / "upload_log.json").exists():
        raise FileExistsError(f"{out_dir} already holds a review: use a fresh directory (never overwrite)")
    cfg = config or load_review_config()
    transport = transport or vertex_transport
    ein = int(est_in) if est_in is not None else EST_IN
    est = (ein * cfg.price_in + EST_OUT * cfg.price_out) / 1e6 * EST_MARGIN
    conn = ledger()
    already = spent(conn)
    if already + est > VFX_BUDGET_USD:
        raise BudgetExceeded(f"VFX budget: spent ${already:.4f} + estimate ${est:.4f} > ${VFX_BUDGET_USD:.2f}")
    for mime, path, _ in parts:
        if not mime.startswith(MEDIA_PREFIXES):
            raise ValueError(f"unsupported mime {mime!r}")
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        privacy_check(Path(path), mime)
    datas = [Path(p).read_bytes() for _, p, _ in parts]
    uploads = [{"name": Path(p).name, "mime": m, "bytes": len(b), "sha256": _sha(b)}
               for (m, p, _), b in zip(parts, datas)]
    with db.tx(conn):                                      # audit BEFORE the send
        for u, (_, _, label) in zip(uploads, parts):
            db.add_audit(conn, None, "sha256:" + u["sha256"], POLICY, "allow",
                         f"{task}: derived {u['mime']} {u['name']} (metadata stripped)", None, PROVIDER,
                         f"VFX Studio review {task}" + (f" [{label}]" if label else ""), 1, u["bytes"])
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "prompt.txt", prompt)
    content = []
    for (mime, _, label), b in zip(parts, datas):
        if label:
            content.append({"text": label})
        part = {"inlineData": {"mimeType": mime, "data": base64.b64encode(b).decode()}}
        if video_fps is not None and mime.startswith("video/"):
            part["videoMetadata"] = {"fps": float(video_fps)}
        content.append(part)
    content.append({"text": prompt})
    gen = {"temperature": temperature, "maxOutputTokens": EST_OUT, "mediaResolution": media_res}
    if json_response:
        gen["responseMimeType"] = "application/json"
    body = {"contents": [{"role": "user", "parts": content}], "generationConfig": gen}
    log = {"model": cfg.model, "task": task, "media_resolution": media_res, "estimate_usd": round(est, 5),
           "video_fps": video_fps, "json_response": json_response, "temperature": temperature,
           "uploads": uploads, "cleanup": "inline payload only; no Files API storage"}
    t0 = time.time()
    try:
        r = transport(endpoint(cfg.gcp_project, cfg.gcp_location, cfg.model), body, timeout)
    except BaseException as exc:
        with db.tx(conn):
            db.add_cost(conn, PROVIDER, cfg.model, f"{task}:unconfirmed", None, ein, EST_OUT, est)
        log.update(status="unconfirmed", seconds=round(time.time() - t0, 1), cost_usd=round(est, 5),
                   error=type(exc).__name__)
        _write(out_dir / "upload_log.json", json.dumps(log, indent=1))
        raise
    u = r.get("usageMetadata", {}) or {}
    ti = int(u.get("promptTokenCount", 0) or 0)
    to = int(u.get("candidatesTokenCount", 0) or 0) + int(u.get("thoughtsTokenCount", 0) or 0)
    cost = (ti * cfg.price_in + to * cfg.price_out) / 1e6
    with db.tx(conn):
        db.add_cost(conn, PROVIDER, cfg.model, task, None, ti, to, cost)
    text = "".join(p.get("text", "") for c in r.get("candidates", []) or []
                   for p in (c.get("content", {}) or {}).get("parts", []) or [])
    _write(out_dir / "response.md", text)
    log.update(status="ok", seconds=round(time.time() - t0, 1), usage=u, cost_usd=round(cost, 6),
               spent_after=round(spent(conn), 6))
    _write(out_dir / "upload_log.json", json.dumps(log, indent=1))
    return {"text": text, "cost_usd": cost, "usage": u, "model": cfg.model, "task": task, "out_dir": str(out_dir)}


def _free(dst: Path) -> Path:
    dst = Path(dst)
    if protect.is_protected(dst):
        raise PermissionError(f"{dst} is protected")
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"{dst} exists: never overwritten")
    return dst


def derive_clip(src: Path, dst: Path, *, height: int = 960, window: Optional[tuple[float, float]] = None,
                slow: float = 1, audio: bool = True, run: Callable = subprocess.run) -> Path:
    """A derived, metadata-stripped H.264 upload copy: scale to `height`, optional trim `window` (s) and slow-down.
    A slowed clip carries no audio (a pitch-shifted track would mislead an audio review)."""
    dst = _free(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf, af = [], []
    if window is not None:
        a, b = float(window[0]), float(window[1])
        if not b > a >= 0:
            raise ValueError(f"bad window {window}")
        vf.append(f"trim=start={a}:end={b}")
        af.append(f"atrim=start={a}:end={b}")
    vf.append(f"setpts={slow:g}*(PTS-STARTPTS)" if slow != 1 else "setpts=PTS-STARTPTS")
    af.append("asetpts=PTS-STARTPTS")
    vf.append(f"scale=-2:{int(height)}:flags=lanczos")
    keep_audio = audio and slow == 1
    args = [mediaqa.FFMPEG, "-nostdin", "-v", "error", "-i", str(src), "-map", "0:v:0"]
    if keep_audio:
        args += ["-map", "0:a:0?"]
    args += ["-vf", ",".join(vf)]
    args += ["-af", ",".join(af), "-c:a", "aac", "-b:a", "160k"] if keep_audio else ["-an"]
    args += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-map_chapters", "-1",
             "-movflags", "+faststart", str(dst)]
    p = run(args, capture_output=True, timeout=mediaqa.TIMEOUT_S)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg derive failed: {(p.stderr or b'').decode(errors='replace')[-600:]}")
    return dst
