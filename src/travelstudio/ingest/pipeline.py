"""Ingest orchestration. Every step is a job; reruns skip finished work; errors never stop the run."""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from travelstudio.catalog import db
from travelstudio.color.hlg_lut import LUT_ID, LUT_ID_V3, cube_bytes, write_cube
from travelstudio.core.atomic import atomic_output, cleanup_partials, exclusive_lock
from travelstudio.core.jobs import JobRunner, inputs_hash
from travelstudio.core.models import AssetKind, AssetStatus, MediaAsset, ProxyRecord
from travelstudio.core.project import ProjectPaths, check_no_overlap, load_config
from travelstudio.ingest.color import apply_flatness_check, classify_color, classify_photo_color, signalstats
from travelstudio.ingest.device import detect_device
from travelstudio.ingest.hashing import sha256_file
from travelstudio.ingest.probe import (ToolError, parse_streams, run_exiftool_batch, run_ffprobe, scrub_ffprobe,
                                       split_private, summarize_video, tool_version)
from travelstudio.ingest.photo_geometry import photo_geometry
from travelstudio.ingest.proxy import (PROXY_RECIPE, ProxyError, generate_proxy, proxy_filter, validate_lrf,
                                      wants_edit_transform)
from travelstudio.ingest.rules import apply_rules
from travelstudio.ingest.scan import iter_files, pair_sidecars, sniff
from travelstudio.ingest.thumbs import THUMB_RECIPE, animation_thumb, photo_thumb, video_thumbs
from travelstudio.ingest.timeinfo import extract_time, resolve_times
from travelstudio.review.contact_sheet import write_contact_sheet

_log = logging.getLogger(__name__)
PROBE_RECIPE = "probe@1"
EDIT_PROXY_RECIPE = "proxy_edit@1"
COLORCHECK_RECIPE = "colorcheck@1"
_SIDECAR_EXT = {".LRF", ".AAE"}


@dataclass
class IngestReport:
    files_seen: int = 0
    assets_total: int = 0
    new_assets: int = 0
    relinked: int = 0
    offline: int = 0            # assets whose status is OFFLINE after the refresh
    unsettled: int = 0          # files skipped this run because they were modified within scan_settle_seconds
    offline_paths: int = 0      # paths newly marked offline this run
    by_device: dict = field(default_factory=dict)
    by_kind: dict = field(default_factory=dict)
    by_status: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)   # this run's error events only
    errors_total: int = 0                        # cumulative error events in the catalog
    clock_proposals: list = field(default_factory=list)
    lrf: dict = field(default_factory=dict)
    jobs_executed: int = 0
    jobs_skipped: int = 0
    jobs_failed: int = 0


def short_id(asset_id: str) -> str:
    return asset_id.split(":", 1)[1][:16]


def _proxy_identity(rec: ProxyRecord | None) -> dict | None:
    """Proxy record minus its location, so relinking/moving the project does not invalidate thumbnails."""
    return rec.model_dump(mode="json", exclude={"path"}) if rec else None


def resolve_proxy_path(conn, rec: ProxyRecord | None) -> Path | None:
    if rec is None:
        return None
    if rec.method == "generated":
        return Path(rec.path)
    online = db.online_paths(conn, rec.source_asset_id)
    return Path(online[0]) if online else None


def pinned_lut(asset: MediaAsset, pins: dict[str, str] | None) -> str | None:
    """The owner's per-clip LUT pin (project.yaml `color.edit_lut_pins`), by asset_id or by original file name."""
    if not pins:
        return None
    if asset.asset_id in pins:
        return pins[asset.asset_id]
    for p in asset.paths:
        if Path(p).name in pins:
            return pins[Path(p).name]
    return None


def edit_proxy_for(conn, asset: MediaAsset, lut_id: str = LUT_ID_V3,
                   pins: dict[str, str] | None = None) -> ProxyRecord | None:
    """The proxy editorial work (framing, previews, rough cut) should read: the `edit` proxy for HLG clips once built,
    otherwise the analysis proxy (SDR / DJI / unknown clips reuse it; no new file). Analysis never calls this.
    A clip the owner pinned to @1 resolves to its analysis proxy quietly. A stale edit proxy (made with another LUT
    id) or one whose file is gone falls back to analysis, with a warning."""
    if wants_edit_transform(asset.color) and pinned_lut(asset, pins) != LUT_ID:
        rec = db.get_proxy(conn, asset.asset_id, role="edit")
        if rec is not None:
            path = resolve_proxy_path(conn, rec)
            if rec.transform != lut_id:
                _log.warning("edit proxy for %s is stale (%s, expected %s); using the analysis proxy",
                             short_id(asset.asset_id), rec.transform, lut_id)
            elif path is None or not path.exists():
                _log.warning("edit proxy file for %s is missing (%s); using the analysis proxy",
                             short_id(asset.asset_id), path)
            else:
                return rec
    return db.get_proxy(conn, asset.asset_id)


def _probe_one(conn, cfg, aid, entry, exif_raw, is_sidecar, ffprobe, versions) -> dict:
    kind, fmt = sniff(entry.path)
    if is_sidecar or entry.path.suffix.upper() in _SIDECAR_EXT:
        kind = AssetKind.SIDECAR
    public, gps = split_private(exif_raw or {})
    device = detect_device(public)
    errors, streams, summary, fp = [], [], None, None
    if kind is AssetKind.VIDEO or (kind is AssetKind.SIDECAR and fmt.startswith("isobmff")):
        try:
            fp = scrub_ffprobe(run_ffprobe(entry.path, ffprobe))
            streams = parse_streams(fp)
            summary = summarize_video(streams, fp.get("format", {}))
        except ToolError as exc:
            errors.append(str(exc))
        if kind is AssetKind.VIDEO and summary is None:
            errors.append("no decodable video stream")
    color = None
    if summary:
        color = classify_color(summary["stream"], device)
    elif kind is AssetKind.PHOTO:
        color = classify_photo_color(public)
    extra = {k: v for k, v in (summary or {}).items() if k != "stream"}
    asset = MediaAsset(asset_id=aid, paths=[str(entry.path)], size=entry.size, kind=kind, format=fmt, device=device,
                       streams=streams, color=color, time=extract_time(device, entry.path.name, public),
                       status=AssetStatus.ERROR if errors else AssetStatus.OK,
                       status_reason=errors[0] if errors else None, errors=errors, **extra)
    asset = apply_rules(asset, cfg)
    db.upsert_asset(conn, asset)
    db.put_raw_metadata(conn, aid, "exiftool", versions["exiftool"], public)
    if fp is not None:
        db.put_raw_metadata(conn, aid, "ffprobe", versions["ffprobe"], fp)
    if gps:
        db.put_private_gps(conn, aid, gps["lat"], gps["lon"], gps["alt"])
    if errors:
        db.add_error(conn, "probe", aid, str(entry.path), "; ".join(errors))
    return {"kind": kind.value, "status": asset.status.value}


def ingest(root: Path, log=lambda msg: None) -> IngestReport:
    """One ingest per project at a time: the catalog lock is held for the whole run, before any partial cleanup."""
    paths = ProjectPaths(Path(root))
    with exclusive_lock(paths.root / "catalog" / ".lock"):
        return _ingest(paths, log)


def _ingest(paths: ProjectPaths, log) -> IngestReport:
    cfg = load_config(paths.config)
    check_no_overlap(paths.root, cfg.inputs)
    tools = cfg.tools
    conn = db.connect(paths.db)
    cleanup_partials(paths.root)
    runner = JobRunner(conn)
    runner.recover_interrupted()
    rep = IngestReport()
    prior_errors = len(db.errors(conn))   # error_events is append-only, ordered by id

    # 1. scan + hash (stat cache: unchanged size+mtime is not re-hashed)
    unsettled: list[str] = []
    entries = iter_files(cfg.inputs, cfg.scan_settle_seconds, unsettled)
    rep.files_seen = len(entries)
    rep.unsettled = len(unsettled)
    sidecars = pair_sidecars([e.path for e in entries])
    seen, new, path_to_aid = set(unsettled), {}, {}   # unsettled: present but still changing; keep state
    for e in entries:
        rec = db.path_record(conn, str(e.path))
        if rec and rec["size"] == e.size and rec["mtime_ns"] == e.mtime_ns:
            aid = rec["asset_id"]
        else:
            try:
                aid = sha256_file(e.path)
            except OSError as exc:
                db.add_error(conn, "hash", None, str(e.path), f"{type(exc).__name__}: {exc}")
                continue
            if rec is None and db.get_asset(conn, aid) is not None:
                rep.relinked += 1
        db.record_path(conn, str(e.path), aid, e.size, e.mtime_ns)
        seen.add(str(e.path))
        path_to_aid[str(e.path)] = aid
        if db.get_asset(conn, aid) is None and aid not in new:
            new[aid] = e
    rep.offline_paths = db.mark_unseen_offline(conn, seen)
    log(f"scanned {rep.files_seen} files, {len(new)} new assets")

    # 2. probe new assets (one batched exiftool call)
    if new:
        versions = {"exiftool": tool_version([tools.exiftool, "-ver"]),
                    "ffprobe": tool_version([tools.ffprobe, "-version"])}
        exif_failed: dict[str, str] = {}
        try:
            exif = run_exiftool_batch([e.path for e in new.values()], tools.exiftool)
        except ToolError:
            exif = {}
            for e in new.values():          # isolate the offending file: one exiftool call per file
                try:
                    exif.update(run_exiftool_batch([e.path], tools.exiftool))
                except ToolError as exc:
                    exif_failed[str(e.path)] = str(exc)
        for aid, e in new.items():
            if str(e.path) in exif_failed:
                db.add_error(conn, "exiftool", aid, str(e.path), exif_failed[str(e.path)])
            out = runner.run("probe", aid, PROBE_RECIPE,
                             lambda aid=aid, e=e: _probe_one(conn, cfg, aid, e, exif.get(str(e.path)),
                                                             str(e.path) in sidecars, tools.ffprobe, versions))
            if out.status == "failed":
                db.add_error(conn, "probe", aid, str(e.path), out.error.splitlines()[0])
    rep.new_assets = len(new)

    # 3. refresh paths/status, rules, sidecar links
    for a in db.all_assets(conn):
        online = db.online_paths(conn, a.asset_id)
        if a.status is AssetStatus.ERROR:
            b = a.model_copy(update={"paths": online}) if online else a
        else:
            b = a.model_copy(update={"paths": online} if online else {})
            if online and b.status is AssetStatus.OFFLINE:                       # 1. back online
                b = b.model_copy(update={"status": AssetStatus.OK, "status_reason": None})
            b = apply_rules(b, cfg)                                              # 2. rules (re-evaluable)
            if b.kind is AssetKind.PHOTO:
                geo = photo_geometry(db.get_raw_metadata(conn, b.asset_id, "exiftool") or {})
                flags = [f for f in b.flags if f not in ("mirrored_orientation", "unknown_orientation")]
                if geo:
                    if geo.pop("mirrored"):
                        flags.append("mirrored_orientation")
                    if geo.pop("unknown_orientation"):
                        flags.append("unknown_orientation")
                    b = b.model_copy(update={**geo, "flags": flags})
                elif flags != b.flags:
                    b = b.model_copy(update={"flags": flags})
            if not online and b.status is not AssetStatus.EXCLUDED:              # 3. offline on top
                b = b.model_copy(update={"status": AssetStatus.OFFLINE, "status_reason": "no online path"})
        if b != a:
            db.upsert_asset(conn, b)
    for side_path, primary_path in sidecars.items():
        s_aid, p_aid = path_to_aid.get(side_path), path_to_aid.get(primary_path)
        side, prim = db.get_asset(conn, s_aid), db.get_asset(conn, p_aid)
        if side and prim:
            if side.sidecar_of != p_aid:
                db.upsert_asset(conn, side.model_copy(update={"sidecar_of": p_aid}))
            if s_aid not in prim.sidecars:
                db.upsert_asset(conn, prim.model_copy(update={"sidecars": prim.sidecars + [s_aid]}))

    # 4. time normalisation across all assets
    assets = db.all_assets(conn)
    resolved, rep.clock_proposals = resolve_times(assets, cfg.clock)
    for before, after in zip(assets, resolved):
        if before != after:
            db.upsert_asset(conn, after)

    videos = [a for a in db.all_assets(conn) if a.kind is AssetKind.VIDEO and a.status is AssetStatus.OK]

    # 5. DJI flatness check (flags only)
    dji = [a for a in videos if a.color and a.color.classification == "dji_normal_rec709_10bit"]
    outs = runner.run_many("colorcheck", COLORCHECK_RECIPE,
                           [(a.asset_id, lambda a=a: signalstats(Path(a.paths[0]), (a.duration or 0) / 2, tools.ffmpeg))
                            for a in dji], workers=cfg.workers)
    for o in outs:
        if o.status in ("done", "skipped"):
            a = db.get_asset(conn, o.key)
            checked = a.model_copy(update={"color": apply_flatness_check(a.color, o.outputs)})
            if checked != a:
                db.upsert_asset(conn, checked)

    # 6. proxies
    lut = paths.cache / "luts" / f"{LUT_ID}.cube"
    if not lut.exists():
        with atomic_output(lut) as tmp:
            write_cube(tmp)

    # Workers must not touch the sqlite connection (db.connect contract: main thread only), so every DB read the
    # worker closures need is resolved here, on the main thread.
    lrf_for: dict[str, tuple[str | None, str | None]] = {}
    for a in videos:
        lrf_for[a.asset_id] = (None, None)
        for sid in a.sidecars:
            side_paths = db.online_paths(conn, sid) if db.get_asset(conn, sid) else []
            if side_paths and side_paths[0].upper().endswith(".LRF"):
                lrf_for[a.asset_id] = (side_paths[0], sid)
                break

    def make_proxy(a: MediaAsset) -> dict:
        summary = {"rate": a.rate, "frame_count": a.frame_count, "duration": a.duration,
                   "display_width": a.display_width, "display_height": a.display_height, "rotation": a.rotation}
        lrf_path, sid = lrf_for[a.asset_id]
        lrf_checks = {}
        if lrf_path:
            check = validate_lrf(Path(a.paths[0]), summary, Path(lrf_path), tools.ffprobe, tools.ffmpeg)
            if check.ok:
                return ProxyRecord(asset_id=a.asset_id, method="lrf_reuse", source_asset_id=sid,
                                   checks=check.checks, frame_count=a.frame_count,
                                   recipe_version=PROXY_RECIPE).model_dump(mode="json")
            lrf_checks = {f"lrf_{k}": v for k, v in check.checks.items()}
        info = generate_proxy(Path(a.paths[0]), paths.proxies / f"{short_id(a.asset_id)}.mp4", a.color, lut,
                              a.frame_count, tools.ffmpeg, tools.ffprobe)
        return ProxyRecord(asset_id=a.asset_id, method="generated", path=info["path"], transform=info["transform"],
                           checks=lrf_checks, frame_count=info["frame_count"],
                           recipe_version=PROXY_RECIPE).model_dump(mode="json")

    for o in runner.run_many("proxy", PROXY_RECIPE, [(a.asset_id, lambda a=a: make_proxy(a)) for a in videos],
                             workers=cfg.workers,
                             # default long_edge is fine: the source is content-addressed; LUT_ID stands in for the path
                             inputs_hashes={a.asset_id: inputs_hash(proxy_filter(a.color, LUT_ID), lrf_for[a.asset_id][1])
                                            for a in videos}):
        if o.status in ("done", "skipped") and o.outputs:
            rec = ProxyRecord.model_validate(o.outputs)
            if db.get_proxy(conn, rec.asset_id) != rec:
                db.put_proxy(conn, rec)
        elif o.status == "failed":
            db.add_error(conn, "proxy", o.key, None, o.error.splitlines()[0])

    # 7. thumbnails
    proxy_rec = {a.asset_id: db.get_proxy(conn, a.asset_id) for a in videos}  # main thread
    proxy_for = {aid: resolve_proxy_path(conn, rec) for aid, rec in proxy_rec.items()}

    def make_thumbs(a: MediaAsset) -> dict:
        sid = short_id(a.asset_id)
        if a.kind is AssetKind.VIDEO:
            proxy = proxy_for.get(a.asset_id)
            if proxy is None:
                raise RuntimeError("no proxy for thumbnails")
            return video_thumbs(proxy, a.duration or 0, paths.thumbs, sid, tools.ffmpeg)
        if a.kind is AssetKind.PHOTO:
            return {"photo": photo_thumb(Path(a.paths[0]), paths.thumbs / f"{sid}_photo.jpg", tools.sips)}
        return {"first": animation_thumb(Path(a.paths[0]), paths.thumbs / f"{sid}_first.jpg", tools.ffmpeg)}

    thumbable = [a for a in db.all_assets(conn) if a.status is AssetStatus.OK
                 and a.kind in (AssetKind.VIDEO, AssetKind.PHOTO, AssetKind.ANIMATION)
                 and (a.kind is not AssetKind.VIDEO or proxy_rec.get(a.asset_id))]
    for o in runner.run_many("thumbs", THUMB_RECIPE, [(a.asset_id, lambda a=a: make_thumbs(a)) for a in thumbable],
                             workers=cfg.workers,
                             inputs_hashes={a.asset_id: inputs_hash(_proxy_identity(proxy_rec.get(a.asset_id)), a.duration)
                                            for a in thumbable}):
        if o.status in ("done", "skipped"):
            for kind, p in (o.outputs or {}).items():
                db.put_thumbnail(conn, o.key, kind, p)
        else:
            db.add_error(conn, "thumbs", o.key, None, o.error.splitlines()[0])

    # 8. report + contact sheet
    final = db.all_assets(conn)
    rep.assets_total = len(final)
    rep.by_device = dict(Counter(a.device.value for a in final))
    rep.by_kind = dict(Counter(a.kind.value for a in final))
    rep.by_status = dict(Counter(a.status.value for a in final))
    all_errors = db.errors(conn)
    rep.errors_total = len(all_errors)
    rep.errors = [f"{e.stage}: {Path(e.path).name if e.path else e.asset_id}: {e.message}"
                  for e in all_errors[prior_errors:]]
    rep.offline = sum(1 for a in final if a.status is AssetStatus.OFFLINE)
    proxies = [db.get_proxy(conn, a.asset_id) for a in videos]
    rep.lrf = dict(Counter(p.method for p in proxies if p))
    rep.jobs_executed, rep.jobs_skipped, rep.jobs_failed = runner.executed, runner.skipped, runner.failed
    thumbs = {a.asset_id: db.thumbnails_for(conn, a.asset_id) for a in final}
    shown = [a for a in final if a.kind is not AssetKind.SIDECAR]
    write_contact_sheet(shown, thumbs, paths.reviews / "contact_sheet.html", f"{cfg.name} — ingest")
    with atomic_output(paths.manifests / "ingest_report.json") as tmp:
        tmp.write_text(json.dumps(asdict(rep), indent=2, default=str))
    return rep


# --- editorial proxies (M3 T1) -------------------------------------------------------------------------------
@dataclass
class EditProxyReport:
    built: int = 0
    skipped: int = 0
    failed: int = 0
    reused_analysis: int = 0       # SDR / DJI / unknown videos with an analysis proxy: it is their edit proxy
    pinned: int = 0                # HLG clips the owner pinned to hlg2sdr@1: skipped, nothing removed
    errors: list = field(default_factory=list)


def edit_inputs_hash(color, frame_count, lut_id: str, lut_digest: str) -> str:
    """Edit path only (the ingest/@1 hash is unchanged): the cube's content digest makes any LUT change re-run."""
    return inputs_hash(proxy_filter(color, lut_id), lut_id, lut_digest, frame_count)


def build_edit_proxies(root: Path, log=lambda msg: None, lut_id: str = LUT_ID_V3) -> EditProxyReport:
    """`role: edit` proxies for classified HLG clips into <project>/proxies/edit/. Analysis proxies, their rows and
    every M2 job input are left untouched (separate table, separate files, separate job stage)."""
    paths = ProjectPaths(Path(root))
    with exclusive_lock(paths.root / "catalog" / ".lock"):
        return _build_edit_proxies(paths, log, lut_id)


def _build_edit_proxies(paths: ProjectPaths, log, lut_id: str) -> EditProxyReport:
    cfg = load_config(paths.config)
    tools = cfg.tools
    conn = db.connect(paths.db)
    out_dir = paths.proxies / "edit"
    if out_dir.exists():
        cleanup_partials(out_dir)
    runner = JobRunner(conn)
    runner.recover_interrupted()
    rep = EditProxyReport()
    lut = paths.cache / "luts" / f"{lut_id}.cube"
    expected = cube_bytes(lut_id=lut_id)
    if not lut.exists() or lut.read_bytes() != expected:      # missing, stale or corrupt: regenerate (edit LUT only)
        with atomic_output(lut) as tmp:
            write_cube(tmp, lut_id=lut_id)
    lut_digest = hashlib.sha256(expected).hexdigest()
    videos = [a for a in db.all_assets(conn) if a.kind is AssetKind.VIDEO and a.status is AssetStatus.OK]
    pins = cfg.color.edit_lut_pins
    hlg = [a for a in videos if wants_edit_transform(a.color)]
    targets = [a for a in hlg if pinned_lut(a, pins) != LUT_ID]
    rep.pinned = len(hlg) - len(targets)
    rep.reused_analysis = sum(1 for a in videos
                              if not wants_edit_transform(a.color) and db.get_proxy(conn, a.asset_id) is not None)

    def make(a: MediaAsset) -> dict:
        if not a.frame_count:
            raise ProxyError("original frame count unknown; cannot validate the edit proxy")
        info = generate_proxy(Path(a.paths[0]), out_dir / f"{short_id(a.asset_id)}.mp4", a.color, lut, a.frame_count,
                              tools.ffmpeg, tools.ffprobe, lut_id=lut_id)
        return ProxyRecord(asset_id=a.asset_id, method="generated", path=info["path"], transform=info["transform"],
                           frame_count=info["frame_count"], recipe_version=EDIT_PROXY_RECIPE).model_dump(mode="json")

    outs = runner.run_many("proxy_edit", EDIT_PROXY_RECIPE, [(a.asset_id, lambda a=a: make(a)) for a in targets],
                           workers=cfg.workers,
                           inputs_hashes={a.asset_id: edit_inputs_hash(a.color, a.frame_count, lut_id, lut_digest)
                                          for a in targets})
    for o in outs:
        if o.status in ("done", "skipped") and o.outputs:
            rec = ProxyRecord.model_validate(o.outputs)
            if db.get_proxy(conn, rec.asset_id, role="edit") != rec:
                db.put_proxy(conn, rec, role="edit")
            if o.status == "done":
                rep.built += 1
            else:
                rep.skipped += 1
        elif o.status == "failed":
            rep.failed += 1
            msg = o.error.splitlines()[0]
            rep.errors.append(f"{short_id(o.key)}: {msg}")
            db.add_error(conn, "proxy_edit", o.key, None, msg)
    log(f"edit proxies ({lut_id}): built {rep.built}, skipped {rep.skipped}, failed {rep.failed}, "
        f"reusing analysis proxy {rep.reused_analysis}, pinned to {LUT_ID} {rep.pinned}")
    return rep
