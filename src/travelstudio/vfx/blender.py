"""Blender adapter (E1 T9): render a scene script, save the .blend, reopen and reproduce the DELIVERED .blend.

Every Blender run goes through `blender_boot.py` (factory startup, Metal asserted, one JSON arg after `--`) and an
injected `run` (subprocess.run-compatible) so unit tests never launch Blender. A run is a failure when:
the exit code is not 0, OR the log contains a `Traceback` (`blender -b` exits 0 after a raising script), OR the
report is missing / `ok: false`. After a render every requested frame must exist and be newer than the run start
(catches "exit 0 but nothing rendered"); only then is the RenderManifest `complete`.

Never-overwrite: an `out_dir` that already holds ANY .png is refused (FileExistsError, nothing run): render into a
fresh version dir. The sequence DirRef must cover exactly the requested frames (files == len(frames)). Protected paths are refused; an existing `save` .blend is moved aside with `workspace.safe_output`.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from travelstudio.vfx import protect
from travelstudio.vfx.blender_boot import frame_name, parse_frames
from travelstudio.vfx.manifest import AppInfo, DirRef, FileRef, RenderManifest
from travelstudio.vfx.mediaqa import PSNR_CAP, psnr_rgba_over_grey
from travelstudio.vfx.paths import vfx_root
from travelstudio.vfx.workspace import safe_output

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
BOOT = Path(__file__).resolve().with_name("blender_boot.py")
TIMEOUT_S = 6 * 3600
SETTINGS_KEYS = ("engine", "samples", "seed", "view_transform", "film_transparent", "resolution")


class BlenderError(RuntimeError):
    pass


def _tail(text: str, n: int = 1500) -> str:
    return text[-n:]


def run_boot(args: dict, blend: Optional[Path] = None, run: Callable = subprocess.run, timeout: Optional[float] = None,
             env: Optional[dict] = None, log_path: Optional[Path] = None) -> dict:
    """Run blender_boot with `args`; return its report. Raises BlenderError on any failure signal."""
    args = dict(args)
    tmp = None
    if not args.get("report"):
        tmp = tempfile.mkdtemp(prefix="blender_boot_", dir=vfx_root())
        args["report"] = str(Path(tmp) / "report.json")
    report = Path(args["report"])
    report.unlink(missing_ok=True)
    cmd = [BLENDER, "-b", "--factory-startup"]
    if blend is not None:
        cmd.append(str(blend))
    cmd += ["--python-exit-code", "1", "-P", str(BOOT), "--", json.dumps(args)]
    kw = {"capture_output": True, "text": True, "timeout": timeout or TIMEOUT_S}
    if env is not None:
        kw["env"] = env
    try:
        p = run(cmd, **kw)
    except subprocess.TimeoutExpired as exc:
        raise BlenderError(f"Blender timed out after {kw['timeout']} s") from exc
    log = (p.stdout or "") + (p.stderr or "")
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(log)
    if p.returncode != 0:
        raise BlenderError(f"Blender exit {p.returncode}: {_tail(log)}")
    if "Traceback" in log:
        raise BlenderError(f"Traceback in the Blender log (exit code was 0): {_tail(log)}")
    if not report.is_file():
        raise BlenderError(f"no boot report at {report}: {_tail(log)}")
    rep = json.loads(report.read_text())
    if not rep.get("ok"):
        raise BlenderError(f"boot report not ok: {rep.get('error')}")
    return rep


def _check_frames(out_dir: Path, frames: list[int], start: float) -> list[Path]:
    paths = [out_dir / frame_name(f) for f in frames]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise BlenderError(f"frames missing after the run: {missing}")
    stale = [p.name for p in paths if p.stat().st_mtime < int(start)]
    if stale:
        raise BlenderError(f"frames older than the run start (not rendered by this run): {stale}")
    return paths


def _require_metal(rep: dict) -> None:
    if not str(rep.get("device") or "").startswith("METAL"):
        raise BlenderError(f"rendered on {rep.get('device')!r}, not Metal: CPU noise differs from the Metal renders")


def render(scene_script: Path, out_dir: Path, frames: list[int], *, save: Optional[Path] = None,
           env: Optional[dict] = None, run: Callable = subprocess.run, require_metal: bool = True) -> RenderManifest:
    scene_script, out_dir = Path(scene_script), Path(out_dir)
    frames = parse_frames(frames)
    if not frames:
        raise ValueError("no frames requested")
    if protect.is_protected(out_dir):
        raise PermissionError(f"{out_dir} is protected; outputs never go into a protected path")
    existing = sorted(p.name for p in out_dir.glob("*.png")) if out_dir.is_dir() else []
    if existing:                                          # ANY png: the sequence ref must hold only this run's frames
        raise FileExistsError(f"{out_dir} already holds png frames {existing[:5]}: render into a fresh version dir")
    if save is not None:
        save = safe_output(Path(save))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "_blender"
    meta.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    args = {"mode": "render", "scene_script": str(scene_script.resolve()), "out": str(out_dir.resolve()),
            "frames": frames, "save": str(save.resolve()) if save else None, "require_metal": require_metal,
            "report": str((meta / f"report_{stamp}.json").resolve())}
    log = meta / f"log_{stamp}.txt"
    start = time.time()
    rep = run_boot(args, run=run, env=env, log_path=log)
    if require_metal:
        _require_metal(rep)
    _check_frames(out_dir, frames, start)
    if rep.get("frames") != frames:
        raise BlenderError(f"report frames {rep.get('frames')} != requested {frames}")
    if save is not None and not save.is_file():
        raise BlenderError(f"the .blend was not saved to {save}")
    seq = DirRef.of(out_dir)
    want = sorted(frame_name(f) for f in frames)
    got = sorted(p.name for p in out_dir.glob("*.png"))
    if got != want or seq.files != len(frames):
        extra = sorted(set(got) - set(want))
        raise BlenderError(f"{out_dir} holds {len(got)} png files, requested {len(frames)} frames (extra: {extra})")
    return RenderManifest(
        app=AppInfo(name="blender", version=str(rep.get("blender")), device=rep.get("device"),
                    settings={k: rep.get(k) for k in SETTINGS_KEYS}),
        project=FileRef.of(save, role="project") if save else None,
        script=FileRef.of(scene_script, role="script"),
        sequences=[seq], frames=frames, complete=True, log=str(log.resolve()))


def _rgba(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGBA"))


def reproduce(blend: Path, frames: list[int], reference_dir: Path, *, tolerance_db: float = 60.0,
              run: Callable = subprocess.run, workdir: Optional[Path] = None) -> dict:
    """Reopen the DELIVERED .blend (factory + Metal, nothing saved), render `frames` into a temp dir and compare to the
    reference pass (alpha over mid grey). bit_identical = pixel arrays equal; within_tolerance = PSNR >= tolerance."""
    frames = parse_frames(frames)
    if not frames:
        raise ValueError("no frames requested")
    base = Path(workdir) if workdir is not None else vfx_root() / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="reproduce_", dir=base))
    args = {"mode": "reopen", "scene_script": None, "out": str(out), "frames": frames, "save": None,
            "require_metal": True, "report": str(out / "report.json")}
    start = time.time()
    rep = run_boot(args, blend=Path(blend), run=run, log_path=out / "log.txt")
    _require_metal(rep)
    _check_frames(out, frames, start)
    per, ident, within, failed = {}, [], [], []
    for f in frames:
        ref = Path(reference_dir) / frame_name(f)
        if not ref.is_file():
            per[f] = None
            failed.append(f)
            continue
        a, b = _rgba(out / frame_name(f)), _rgba(ref)
        db = round(psnr_rgba_over_grey(a, b), 2) if a.shape == b.shape else 0.0
        per[f] = db
        if a.shape == b.shape and np.array_equal(a, b):
            ident.append(f)
        elif db >= tolerance_db:
            within.append(f)
        else:
            failed.append(f)
    return {"ok": not failed, "per_frame_db": per, "bit_identical": ident, "within_tolerance": within,
            "failed": failed, "tolerance_db": tolerance_db, "device": rep.get("device"),
            "version": rep.get("blender"), "render_dir": str(out), "psnr_cap": PSNR_CAP}
