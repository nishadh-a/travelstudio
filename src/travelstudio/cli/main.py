"""`travelstudio` CLI. Runs standalone; Claude Code is not a runtime dependency."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer

from travelstudio.core.project import ProjectPaths, create_project, projects_root, resolve_project

app = typer.Typer(no_args_is_help=True, add_completion=False)
project_app = typer.Typer(no_args_is_help=True)
app.add_typer(project_app, name="project", help="Create and inspect projects.")

from travelstudio.cli.vfx import vfx_app  # noqa: E402  (sub-app; its commands import lazily)

app.add_typer(vfx_app, name="vfx", help="VFX Studio 2.0 harness.")


@project_app.command("create")
def project_create(name: str = typer.Option(...), slug: str = typer.Option(...),
                   input: List[Path] = typer.Option(..., "--input", help="Input media folder (repeatable)"),
                   root: Optional[Path] = typer.Option(None, help="Projects root (default ~/TravelStudio/projects)")):
    try:
        path = create_project(name=name, slug=slug, inputs=list(input), projects_root=root or projects_root())
    except (FileExistsError, ValueError, FileNotFoundError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"created {path}")


@app.command()
def ingest(project: str = typer.Option(..., help="Project slug or path")):
    from travelstudio.ingest.pipeline import ingest as run_ingest
    try:
        root = resolve_project(project)
        rep = run_ingest(root, log=typer.echo)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"assets: {rep.assets_total} (new {rep.new_assets}, relinked {rep.relinked}, offline assets {rep.offline}, offline paths {rep.offline_paths})")
    typer.echo(f"by device: {rep.by_device}\nby status: {rep.by_status}\nproxies: {rep.lrf}")
    typer.echo(f"jobs: executed {rep.jobs_executed}, skipped {rep.jobs_skipped}, failed {rep.jobs_failed}")
    for p in rep.clock_proposals:
        typer.echo(f"clock proposal: {p}")
    typer.echo(f"errors this run: {len(rep.errors)} (total recorded: {rep.errors_total})", err=True)
    for e in rep.errors[:20]:
        typer.echo(f"error: {e}", err=True)
    typer.echo(f"contact sheet: {ProjectPaths(root).reviews / 'contact_sheet.html'}")
    if rep.jobs_failed > 0:
        raise typer.Exit(2)


@app.command()
def analyze(project: str = typer.Option(..., help="Project slug or path"),
            l2: str = typer.Option("off", help="off | dry-run | pilot | full"),
            pilot_limit: int = typer.Option(10, "--pilot-limit", help="Shots for --l2 pilot")):
    from travelstudio.analysis.pipeline import analyze as run_analyze
    try:
        root = resolve_project(project)
        rep = run_analyze(root, l2=l2, pilot_limit=pilot_limit, log=typer.echo)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"videos: {rep.videos}  shots: {rep.shots}")
    typer.echo(f"analyses: {rep.analyses}")
    typer.echo(f"jobs: executed {rep.jobs_executed}, skipped {rep.jobs_skipped}, failed {rep.jobs_failed}")
    typer.echo(f"artifact failures: {rep.artifact_failures}  missing proxies: {rep.missing_proxies}")
    typer.echo(f"stage seconds: {rep.stage_seconds}")
    if rep.l2:
        typer.echo(f"l2: {rep.l2}")
    for e in rep.errors[:20]:
        typer.echo(f"error: {e}", err=True)
    if rep.jobs_failed > 0 or rep.artifact_failures > 0 or rep.missing_proxies > 0:
        raise typer.Exit(2)


@app.command()
def proxies(project: str = typer.Option(..., help="Project slug or path"),
            role: str = typer.Option(..., help="edit (hlg2sdr@3 editorial proxies)")):
    """Build editorial proxies. Analysis proxies are built (and only ever changed) by `ingest`."""
    if role != "edit":
        typer.echo(f"error: --role {role!r} not supported here; only 'edit' (analysis proxies come from ingest)",
                   err=True)
        raise typer.Exit(1)
    from travelstudio.ingest.pipeline import build_edit_proxies
    try:
        rep = build_edit_proxies(resolve_project(project), log=typer.echo)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    for e in rep.errors[:20]:
        typer.echo(f"error: {e}", err=True)
    if rep.failed > 0:
        raise typer.Exit(2)


@app.command()
def moments(project: str = typer.Option(..., help="Project slug or path"),
            recipe: str = typer.Option("moments@3", help="moments@3 (default) | moments@2 | moments@1")):
    """signals (if needed) + rule-based moment detection for every analysed shot (local, no cloud)."""
    from travelstudio.analysis.moments import RECIPES, run_moments
    if recipe not in RECIPES:
        typer.echo(f"error: unknown recipe {recipe!r}; one of {sorted(RECIPES)}", err=True)
        raise typer.Exit(1)
    try:
        rep = run_moments(resolve_project(project), log=lambda m: None, recipe=RECIPES[recipe])
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    sig = rep["signals"]
    typer.echo(f"recipe: {recipe}")
    typer.echo(f"signals: executed {sig['executed']}, skipped {sig['skipped']}, failed {sig['failed']}")
    typer.echo(f"moments: {rep['moments']} from {rep['shots']} shots (jobs: executed {rep['executed']}, "
               f"skipped {rep['skipped']}, failed {rep['failed']}; shots without signals {rep['missing_signals']}; "
               f"sub-second shots skipped {rep['skipped_subsecond']}; stale shots cleared {rep['dropped_stale']})")
    typer.echo(f"by kind: {rep['by_kind']}")
    typer.echo("by shot length: " + ", ".join(f"{k}: {v['shots']} shots / {v['moments']} moments"
                                               for k, v in rep["by_length"].items()))
    typer.echo(f"mean moment length: {rep['mean_len_s']} s")
    pct = "n/a" if rep["long_multi_pct"] is None else f"{rep['long_multi_pct']}%"
    typer.echo(f"shots >= 20 s with >= 2 moments: {pct} of {rep['long_shots']}")
    if rep["failed"] or sig["failed"]:
        raise typer.Exit(2)


@app.command("audit-view")
def audit_view(project: str = typer.Option(..., help="Project slug or path"),
               provider: str = typer.Option(..., help="e.g. anthropic"),
               purpose: str = typer.Option(..., help="why the media was inspected"),
               files: List[Path] = typer.Argument(...)):
    from travelstudio.catalog import db
    missing = [str(f) for f in files if not f.is_file()]
    if missing:   # all-or-nothing: record no inspections if any path is wrong (non-path refs unsupported here)
        typer.echo(f"error: not a file: {', '.join(missing)}", err=True)
        raise typer.Exit(1)
    try:
        paths = ProjectPaths(resolve_project(project))
        n = db.record_media_view(db.connect(paths.db), provider, purpose, [str(f) for f in files])
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"recorded {n} inspection(s) for {provider}: {purpose}")


@app.command()
def doctor(resolve_live: bool = typer.Option(False, "--resolve-live", help="Connect to a running Resolve"),
           json_out: bool = typer.Option(False, "--json")):
    from travelstudio.doctor import format_table, run_doctor, to_json
    checks = run_doctor(live_resolve=resolve_live)
    typer.echo(to_json(checks) if json_out else format_table(checks))


@app.command()
def graph(project: str = typer.Option(..., help="Project slug or path")):
    from travelstudio.analysis.embeddings import embed_missing
    from travelstudio.catalog import db
    from travelstudio.core.atomic import exclusive_lock
    from travelstudio.core.project import load_config
    from travelstudio.graph.relationships import build_graph
    try:
        root = resolve_project(project)
        paths = ProjectPaths(root)
        with exclusive_lock(paths.root / "catalog" / ".lock"):
            conn = db.connect(paths.db)
            try:
                emb = embed_missing(conn, load_config(paths.config).tools.ffmpeg)
                counts = build_graph(conn)
            finally:
                conn.close()
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"embeddings added: {emb}")
    typer.echo(f"graph: {counts}")


if __name__ == "__main__":
    app()
