"""`travelstudio analyze` (spec §6): shots -> visual (L0 technical + L1 faces) -> speech (L1) -> salience (L1)
[-> L2 in Task 19]. Jobs are idempotent via inputs_hash. Workers write JSON artifacts atomically; only this (main)
thread writes SQLite. One failing asset never stops the run."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

from travelstudio.analysis.faces import FaceDetector
from travelstudio.analysis import speech as speech_mod
from travelstudio.analysis.salience import SALIENCE_RECIPE, select_frames
from travelstudio.analysis.shots import SHOTS_RECIPE, detect_shots
from travelstudio.analysis.speech import SPEECH_RECIPE, analyze_speech
from travelstudio.analysis.visual import VISUAL_RECIPE, analyze_visual
from travelstudio.catalog import db
from travelstudio.core.atomic import atomic_output, cleanup_partials, exclusive_lock
from travelstudio.core.jobs import JobRunner, inputs_hash
from travelstudio.core.models import Analysis, AssetKind, AssetStatus, Evidence, ModelRun, Shot
from travelstudio.core.project import YUNET_MODEL, ProjectPaths, load_config
from travelstudio.ingest.pipeline import _proxy_identity, resolve_proxy_path, short_id

L2_MODES = ("off", "dry-run", "pilot", "full")


@dataclass
class AnalyzeReport:
    videos: int = 0
    shots: int = 0
    analyses: dict = field(default_factory=dict)        # "kind:status" -> count
    jobs_executed: int = 0
    jobs_skipped: int = 0
    jobs_failed: int = 0
    artifact_failures: int = 0                          # done/skipped jobs whose artifact could not be loaded/stored
    missing_proxies: int = 0
    errors: list = field(default_factory=list)          # this run only
    stage_seconds: dict = field(default_factory=dict)
    l2: dict = field(default_factory=dict)


def analyze(root, l2: str = "off", pilot_limit: int = 10, log=lambda m: None, transport=None,
            l2_refresh: bool = False) -> AnalyzeReport:
    if l2 not in L2_MODES:
        raise ValueError(f"l2 must be one of {L2_MODES}, got {l2!r}")
    paths = ProjectPaths(Path(root))
    with exclusive_lock(paths.root / "catalog" / ".lock"):
        return _analyze(paths, l2, pilot_limit, log, transport, l2_refresh)


def _write_json(path: Path, obj) -> str:
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(obj))
    return str(path)


def _load(o, runner, stage, recipe, fn, h):
    """Artifact of a done/skipped job. A skipped job whose artifact vanished is re-run once."""
    if o.status == "skipped" and not Path((o.outputs or {}).get("path", "")).exists():
        runner.conn.execute("DELETE FROM jobs WHERE stage=? AND job_key=? AND recipe_version=?", (stage, o.key, recipe))
        o = runner.run(stage, o.key, recipe, fn, inputs_hash=h)
    if o.status == "failed":
        return o, None
    return o, json.loads(Path(o.outputs["path"]).read_text())


def _shots_hash(proxy_rec, acfg) -> str:
    """Location-independent: moving/relinking the project must not invalidate shots."""
    return inputs_hash(_proxy_identity(proxy_rec), acfg.min_shot_seconds)


def _speech_hash(shots, proxy_rec, acfg) -> str:
    """Full shot dumps (a span change under the same shot_id re-runs) + proxy identity + Whisper settings."""
    return inputs_hash([s.model_dump(mode="json") for s in shots], _proxy_identity(proxy_rec),
                       acfg.whisper_model, acfg.whisper_compute, SPEECH_RECIPE)


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return f"unreadable:{type(exc).__name__}"


def _stage(conn, runner, rep, art, name, recipe, items, work, hash_of, workers, sink):
    t0 = time.monotonic()
    fns, hashes = {}, {}
    for a, proxy in items:
        out = art / name / f"{short_id(a.asset_id)}.json"
        fns[a.asset_id] = (lambda a=a, proxy=proxy, out=out: {"path": _write_json(out, work(a, proxy))})
        hashes[a.asset_id] = hash_of(a)
    for o in runner.run_many(name, recipe, list(fns.items()), workers=workers, inputs_hashes=hashes):
        try:
            o, data = _load(o, runner, name, recipe, fns[o.key], hashes[o.key])
            if data is None:
                db.add_error(conn, name, o.key, None, (o.error or "failed").splitlines()[0])
                continue
            sink(o.key, data)
        except Exception as exc:   # corrupt artifact / schema mismatch: isolate to this asset, keep going
            rep.artifact_failures += 1
            db.add_error(conn, name, o.key, None, f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
    rep.stage_seconds[name] = round(time.monotonic() - t0, 1)


def _put_analyses(conn):
    def sink(_key, data):
        with db.tx(conn):
            for d in data:
                an = Analysis.model_validate(d)
                if db.get_analysis(conn, an.shot_id, an.kind) != an:     # skip identical rewrites
                    db.put_analysis(conn, an)
    return sink


def _analyze(paths: ProjectPaths, l2: str, pilot_limit: int, log, transport,
             l2_refresh: bool = False) -> AnalyzeReport:
    cfg = load_config(paths.config)
    acfg, tools = cfg.analysis, cfg.tools
    conn = db.connect(paths.db)
    cleanup_partials(paths.root)
    runner = JobRunner(conn)
    runner.recover_interrupted()
    rep, art = AnalyzeReport(), paths.root / "analysis"
    prior_errors = len(db.errors(conn))

    videos = []
    for a in db.all_assets(conn):
        if a.status is not AssetStatus.OK or a.kind is not AssetKind.VIDEO or not a.frame_count or not a.rate:
            continue
        proxy = resolve_proxy_path(conn, db.get_proxy(conn, a.asset_id))
        if proxy is None or not proxy.exists():
            db.add_error(conn, "analyze", a.asset_id, None, "proxy missing")
            rep.missing_proxies += 1
            continue
        videos.append((a, proxy))
    rep.videos = len(videos)
    log(f"analyze: {len(videos)} videos")

    # 1. shots
    def shots_sink(aid, data):
        new = [Shot.model_validate(s) for s in data]
        if db.shots_for(conn, aid) != new:
            db.replace_shots(conn, aid, new)

    _stage(conn, runner, rep, art, "shots", SHOTS_RECIPE, videos,
           lambda a, p: [s.model_dump(mode="json") for s in detect_shots(a, p, acfg, tools.ffmpeg)],
           lambda a: _shots_hash(db.get_proxy(conn, a.asset_id), acfg),
           cfg.workers, shots_sink)
    shots_by = {a.asset_id: db.shots_for(conn, a.asset_id) for a, _ in videos}     # main thread, before workers
    items = [(a, p) for a, p in videos if shots_by[a.asset_id]]

    # 2. visual: L0 technical + L1 faces, one decode pass per asset
    yunet = Path(tools.yunet) if tools.yunet else YUNET_MODEL
    yunet_sha = _file_sha256(yunet)                   # the file actually used, hashed once on the main thread
    vis_cfg = acfg.model_dump(include={"sample_fps", "face_low", "face_high", "face_long_edge", "flow_long_edge"})
    _stage(conn, runner, rep, art, "visual", VISUAL_RECIPE, items,
           lambda a, p: analyze_visual(a, p, shots_by[a.asset_id], acfg, tools.ffmpeg,
                                       FaceDetector(yunet, acfg.face_low)),
           lambda a: inputs_hash([s.model_dump(mode="json") for s in shots_by[a.asset_id]], vis_cfg, yunet_sha),
           acfg.ml_workers, _put_analyses(conn))

    # 3. speech (local Whisper)
    _stage(conn, runner, rep, art, "speech", SPEECH_RECIPE, items,
           lambda a, p: analyze_speech(a, p, shots_by[a.asset_id], acfg, tools.ffmpeg,
                                       model_loader=lambda n, c: speech_mod.load_whisper(n, c)),  # late-bound
           lambda a: _speech_hash(shots_by[a.asset_id], db.get_proxy(conn, a.asset_id), acfg),
           acfg.ml_workers, _put_analyses(conn))

    # 4. salience (pure, main thread; deterministic provenance so unchanged rows are not rewritten)
    t0 = time.monotonic()
    for a, _ in items:
        rate = Fraction(a.rate)
        for s in shots_by[a.asset_id]:
            tech = db.get_analysis(conn, s.shot_id, "technical")
            if tech is None or tech.payload is None:
                continue
            faces = db.get_analysis(conn, s.shot_id, "faces")
            speech = db.get_analysis(conn, s.shot_id, "speech")
            sp = select_frames(s, tech.payload, faces.payload if faces else None,
                               speech.payload if speech else None, rate, acfg)
            run = ModelRun(provider="local", model="rules", params={"recipe": SALIENCE_RECIPE},
                           input_hashes=[tech.analysis_id, faces.analysis_id if faces else "",
                                         speech.analysis_id if speech else ""],
                           created_at=tech.provenance.created_at)
            an = Analysis(analysis_id=f"{s.shot_id}|salience", shot_id=s.shot_id, asset_id=a.asset_id, level="L1",
                          kind="salience", payload=sp, confidence=1.0, provenance=run, recipe_version=SALIENCE_RECIPE,
                          evidence=[Evidence(frame=f, t=float(Fraction(f) / rate)) for f in sp.candidate_frames])
            if db.get_analysis(conn, s.shot_id, "salience") != an:
                db.put_analysis(conn, an)
    rep.stage_seconds["salience"] = round(time.monotonic() - t0, 1)

    # 5. L2 semantic (gateway) or dry-run estimate
    if l2 == "dry-run":
        from travelstudio.analysis.semantic import estimate_l2
        rep.l2 = estimate_l2(conn, paths, cfg)
    elif l2 in ("pilot", "full"):
        from travelstudio.analysis.semantic import run_l2
        t0 = time.monotonic()
        rep.l2 = run_l2(conn, cfg, l2, pilot_limit, transport, log, paths=paths, refresh=l2_refresh)
        rep.stage_seconds["l2"] = round(time.monotonic() - t0, 1)

    rep.shots = sum(len(v) for v in shots_by.values())
    rep.analyses = {f"{r['kind']}:{r['status']}": r["n"] for r in conn.execute(
        "SELECT kind, status, COUNT(*) AS n FROM analyses GROUP BY kind, status ORDER BY kind, status")}
    rep.jobs_executed, rep.jobs_skipped, rep.jobs_failed = runner.executed, runner.skipped, runner.failed
    rep.errors = [f"{e.stage}: {e.asset_id}: {e.message}" for e in db.errors(conn)[prior_errors:]]
    _write_json(paths.manifests / "analyze_report.json", asdict(rep))
    return rep
