"""`travelstudio vfx ...`: VFX Studio 2.0 harness (E1 T16). Thin wrappers; every command prints JSON.

Exit codes: 0 ok; 1 error or a failed check (`protect check` not ok, `verify` not ok). `compare` never calls the
paid review unless `--review` is given (the PreToolUse hook asks before any `vfx review` / `vfx compare --review`).
Modules are imported inside the commands so `travelstudio --help` stays fast and app-free.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional

import typer

vfx_app = typer.Typer(no_args_is_help=True, add_completion=False)
protect_app = typer.Typer(no_args_is_help=True)
experiment_app = typer.Typer(no_args_is_help=True)
version_app = typer.Typer(no_args_is_help=True)
review_app = typer.Typer(no_args_is_help=True)
scene_app = typer.Typer(no_args_is_help=True)
vfx_app.add_typer(protect_app, name="protect", help="Protected-path registry and freeze/check.")
vfx_app.add_typer(experiment_app, name="experiment", help="Experiments (versioned workspaces).")
vfx_app.add_typer(version_app, name="version", help="Versions inside an experiment.")
vfx_app.add_typer(review_app, name="review", help="Paid review ledger (VFX budget).")
vfx_app.add_typer(scene_app, name="scene", help="E2 scene-artifact cache: read-only show / verify / size.")


class _Fail(Exception):
    pass


def _emit(obj, code: int = 0) -> None:
    typer.echo(json.dumps(obj, indent=1, default=str))
    if code:
        raise typer.Exit(code)


def _guard(fn):
    """Run `fn()`; known failures print {"error": ...} and exit 1 (never a traceback for expected errors)."""
    from travelstudio.vfx.review import BudgetExceeded
    from travelstudio.vfx.workspace import PromotionError
    try:
        return fn()
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError, RuntimeError, PromotionError,
            BudgetExceeded, KeyError, _Fail) as exc:
        _emit({"error": f"{type(exc).__name__}: {exc}"}, 1)


def _pair(text: Optional[str], what: str) -> Optional[tuple[float, float]]:
    if text is None:
        return None
    try:
        a, b = (float(x) for x in text.split(","))
    except ValueError:
        raise _Fail(f"{what} must be 'START,END' in seconds, got {text!r}") from None
    if not b > a >= 0:
        raise _Fail(f"{what} end must be > start >= 0")
    return a, b


@vfx_app.command("doctor")
def doctor_cmd():
    """Capability matrix: app versions, Metal device, AE/Resolve reachability."""
    from travelstudio.vfx import doctor as D
    _emit(D.doctor(run=D.default_run, resolve_connect=D._resolve_connect, ae_plist_version=D._ae_plist_version))


# --- protect ----------------------------------------------------------------------------------------------------
@protect_app.command("list")
def protect_list():
    from travelstudio.vfx import protect
    _emit(protect.load())


@protect_app.command("add")
def protect_add(path: Path, reason: str = typer.Option(..., help="originals|frozen_final|approved_dependency|approved")):
    from travelstudio.vfx import protect
    _guard(lambda: protect.add_path(path, reason))
    _emit({"added": str(Path(path).expanduser().resolve()), "reason": reason})


@protect_app.command("freeze")
def protect_freeze(directory: Path, reason: str = typer.Option("approved", help="registry reason")):
    from travelstudio.vfx import protect
    _emit(_guard(lambda: protect.freeze(directory, reason)))


@protect_app.command("check")
def protect_check(directory: Path):
    from travelstudio.vfx import protect
    res = _guard(lambda: protect.check_frozen(directory))
    _emit(res, 0 if res["ok"] else 1)


# --- preflight --------------------------------------------------------------------------------------------------
@vfx_app.command("preflight")
def preflight_cmd(brief: str = typer.Option(...), project: str = typer.Option("demo-trip"),
                  must_include: List[str] = typer.Option([], "--must-include"),
                  out: Optional[Path] = typer.Option(None, "--out"), top: int = typer.Option(8),
                  scene: bool = typer.Option(False, "--scene", help="measure camera motion of the candidate pool (E2, local, cached)"),
                  range_: List[str] = typer.Option([], "--range", help="FILE:IN:OUT_EXCL explicit source range (measured handles)")):
    """Catalog shortlist + measured facts + risks. Never renders, never calls the cloud."""
    from travelstudio.core.project import resolve_project
    from travelstudio.vfx import preflight as PF
    root = _guard(lambda: resolve_project(project))

    def parse():
        out_r = {}
        for r in range_:
            f, a, b = r.rsplit(":", 2); out_r[f] = [int(a), int(b)]
        return out_r
    ranges = _guard(parse)
    _emit(_guard(lambda: PF.preflight(brief, root, must_include=list(must_include), out_dir=out, top=top,
                                      ranges=ranges or None, scene=scene)))


# --- experiments ------------------------------------------------------------------------------------------------
@experiment_app.command("new")
def experiment_new(reel: str, exp_id: str):
    from travelstudio.vfx import workspace as W
    _emit({"path": str(_guard(lambda: W.new_experiment(reel, exp_id)))})


@version_app.command("new")
def version_new(exp_dir: Path):
    from travelstudio.vfx import workspace as W
    _emit({"path": str(_guard(lambda: W.new_version(exp_dir)))})


@vfx_app.command("promote")
def promote_cmd(version_dir: Path, approval: Path = typer.Option(..., "--approval", help="approval.json")):
    from travelstudio.vfx import workspace as W
    from travelstudio.vfx.manifest import Approval
    appr = _guard(lambda: Approval.model_validate_json(Path(approval).read_text()))
    _emit({"path": str(_guard(lambda: W.promote(version_dir, appr)))})


@vfx_app.command("rollback")
def rollback_cmd(exp_dir: Path, n: int):
    from travelstudio.vfx import workspace as W
    _emit({"path": str(_guard(lambda: W.rollback(exp_dir, n)))})


# --- compare / review / verify ----------------------------------------------------------------------------------
@vfx_app.command("compare")
def compare_cmd(a: Path, b: Path, window: str = typer.Option(..., help="dense window START,END (s)"),
                out: Path = typer.Option(..., "--out"), review: bool = typer.Option(False, "--review",
                                                                                   help="paid blind review (asks)"),
                interval: Optional[str] = typer.Option(None, help="compare only START,END (s)"),
                criteria: Optional[str] = typer.Option(None, help="criteria text (default: VFX criteria)"),
                height: int = typer.Option(960), seed: Optional[int] = typer.Option(None, help="L/R seed (tests)")):
    """Normalise + blind LEFT/RIGHT pair + objective report; the model review runs ONLY with --review."""
    from travelstudio.vfx import compare as C
    w = _guard(lambda: _pair(window, "--window"))
    iv = _guard(lambda: _pair(interval, "--interval"))
    kw = dict(window=w, review=bool(review), height=height, interval=iv,
              rng=random.Random(seed) if seed is not None else None)
    if criteria:
        kw["criteria"] = criteria
    _emit(_guard(lambda: C.run_compare(a, b, out, **kw)))


@review_app.command("spent")
def review_spent():
    from travelstudio.vfx import review as R
    s = R.spent()
    _emit({"spent_usd": round(s, 6), "remaining_usd": round(R.VFX_BUDGET_USD - s, 6), "budget_usd": R.VFX_BUDGET_USD,
           "ledger": str(R.ledger_path())})


@review_app.command("blind")
def review_blind(video: Path, brief: Path = typer.Option(..., "--brief", help="brief.json (never sent to Pass 1)"),
                 out: Path = typer.Option(..., "--out", help="fresh run dir"),
                 gate: str = typer.Option(..., help="hero_proof|full_reel"),
                 technical: str = typer.Option(..., help="PASS|FAIL|NOT_RUN (vfx verify / QA result)"),
                 technical_ref: str = typer.Option("", help="path of the technical report"),
                 fps: float = typer.Option(8.0, help="frames/s the model samples"),
                 height: int = typer.Option(960), pass1_only: bool = typer.Option(False, "--pass1-only"),
                 media_res: str = typer.Option("MEDIA_RESOLUTION_HIGH", help="Gemini mediaResolution (same for both passes)")):
    """PAID two-pass creative review: blind Pass 1 (silent, opaque clip, no brief), frozen; then intent Pass 2."""
    from travelstudio.vfx import blind_review as BR

    def run():
        b = BR.Brief.model_validate_json(Path(brief).read_text())
        prep = BR.prepare(video, out, height=height)
        (Path(out) / "key" / "brief.json").write_text(b.model_dump_json(indent=1))   # local record, never uploaded
        r1 = BR.pass1(prep, out, b, fps=fps, media_res=media_res)
        res = {"run": str(out), "pass1_frozen": r1["frozen"]}
        if not pass1_only:
            r2 = BR.pass2(prep, out, b)
            res["pass2"] = r2["meta"]
            res["gate"] = BR.decide(gate, technical, technical_ref, out).model_dump()
        return res
    try:
        _emit(_guard(run))
    except BR.ReviewError as exc:
        _emit({"error": f"ReviewError: {exc}"}, 1)


@review_app.command("blind-pass2")
def review_blind_pass2(run_dir: Path, brief: Path = typer.Option(..., "--brief"),
                       gate: str = typer.Option(..., help="hero_proof|full_reel"),
                       technical: str = typer.Option(..., help="PASS|FAIL|NOT_RUN"), technical_ref: str = typer.Option("")):
    """PAID Pass 2 for a run whose Pass 1 is already frozen (lets the owner compare blind Pass 1 reports first)."""
    from travelstudio.vfx import blind_review as BR

    def run():
        b = BR.Brief.model_validate_json(Path(brief).read_text())
        prep = json.loads((Path(run_dir) / "key" / "KEY.json").read_text())
        (Path(run_dir) / "key" / "brief.json").write_text(b.model_dump_json(indent=1))
        r2 = BR.pass2(prep, run_dir, b)
        return {"run": str(run_dir), "pass2": r2["meta"], "gate": BR.decide(gate, technical, technical_ref, run_dir).model_dump()}
    try:
        _emit(_guard(run))
    except BR.ReviewError as exc:
        _emit({"error": f"ReviewError: {exc}"}, 1)


@vfx_app.command("verify")
def verify_cmd(pkg_dir: Path, out: Optional[Path] = typer.Option(None, "--out")):
    """Verify the DELIVERED copy (package.json spec). Exit 1 unless every check passed (skipped is not ok)."""
    from travelstudio.vfx import verify as V
    res = _guard(lambda: V.verify_package(pkg_dir, out_dir=out))
    _emit(res, 0 if res["ok"] else 1)


# --- scene (E2, read-only) ------------------------------------------------------------------------------------
def _scene_entry(key: str):
    from travelstudio.vfx.scene.artifacts import SceneCache
    c = SceneCache(); hits = c.find(key)
    if len(hits) != 1:
        raise _Fail(f"{len(hits)} cache entries match {key!r} (give a longer key prefix)")
    return c, hits[0]


@scene_app.command("show")
def scene_show(key: str = typer.Argument(..., help="artifact key or unique prefix")):
    """Print an artifact manifest + the CURRENT camera metadata (re-resolved). Reads only."""
    from travelstudio.vfx.scene import producers as P
    from travelstudio.vfx.scene.artifacts import SceneArtifact
    c, d = _guard(lambda: _scene_entry(key))
    art = SceneArtifact.model_validate_json((d / "artifact.json").read_text())
    out = {"entry": str(d), "verify": c.verify(d, full=False), "manifest": json.loads(art.model_dump_json(by_alias=True))}
    mf = art.uncertainty.get("model_fit") or {}
    if mf:                                           # camera summary first: pin model, jumps, switches, worst step
        out["camera_summary"] = {"pin_model": mf.get("recommended_pin_model"), "similarity_adequate": mf.get("similarity_adequate"),
                                 "continuity": mf.get("continuity"), "support_hull_frame_frac": mf.get("support_hull_frame_frac"),
                                 "trajectory": art.uncertainty.get("trajectory")}
    try:
        out["camera_now"] = P.current_camera_meta(art)
    except Exception as exc:                        # descriptive only; never fails the show
        out["camera_now"] = {"error": str(exc)}
    _emit(out)


@scene_app.command("verify")
def scene_verify(key: Optional[str] = typer.Argument(None, help="artifact key prefix; omit to verify every entry"),
                 full: bool = typer.Option(True, "--full/--fast", help="re-hash the source (default) or trust its fingerprint")):
    """Integrity check: manifest, key, roles, confined paths, no undeclared files, output hashes, source. Reads only."""
    from travelstudio.vfx.scene.artifacts import SceneCache
    if key:
        c, d = _guard(lambda: _scene_entry(key)); res = [c.verify(d, full=full)]
    else:
        c = SceneCache(); res = [c.verify(d, full=full) for d in c.entries()]
    bad = [r for r in res if not r["ok"]]
    _emit({"checked": len(res), "ok": len(res) - len(bad), "failed": bad, "results": res}, 1 if bad else 0)


@scene_app.command("size")
def scene_size():
    """Cache size by kind (+ quarantine, stale tmp dirs). Reads only; there is no deletion command (retention policy undefined)."""
    from travelstudio.vfx.scene.artifacts import SceneCache
    _emit(SceneCache().size_report())


@scene_app.command("retention-plan")
def scene_retention_plan(items: bool = typer.Option(False, "--items", help="list every item, not only the summary")):
    """DRY RUN: classify cache items (protected / reproducible / failed_or_superseded / legacy) and show what WOULD be
    eligible under the proposed thresholds. Deletes nothing; there is no deletion command."""
    from travelstudio.vfx.scene.artifacts import SceneCache
    rep = SceneCache().retention_plan()
    if not items:
        rep.pop("items")
    _emit(rep)
