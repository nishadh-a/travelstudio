"""L2 semantic analysis (spec §6) through the gateway. Only L1-eligible shots; frames chosen by L1 salience; the
face status is computed on exactly the frames sent; evidence refs are validated; unknowns stay null."""
from __future__ import annotations

import html
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction

from travelstudio.analysis.faces import face_status
from travelstudio.analysis.frames import read_frames
from travelstudio.catalog import db
from travelstudio.core.atomic import atomic_output
from travelstudio.core.config import InferenceConfig, Privacy
from travelstudio.core.models import (Analysis, AssetKind, AssetStatus, Evidence, ModelRun, PhotoSemanticPayload,
                                      SemanticPayload)
from travelstudio.core.project import inference_cache_root
from travelstudio.inference.budget import subcap_budget, task_spent
from travelstudio.inference.cache import InferenceCache
from travelstudio.inference.gateway import Gateway
from travelstudio.inference.payload import encode_jpeg, frames_payload
from travelstudio.inference.policy import switch_decision
from travelstudio.inference.registry import build_provider
from travelstudio.inference.term_scan import scan_flags
from travelstudio.inference.tasks import PHOTO_INFERENCE_OVERRIDES, PHOTO_SEMANTIC_TASK, SEMANTIC_TASK
from travelstudio.inference.types import Payload, Usage, UrllibTransport
from travelstudio.ingest.pipeline import resolve_proxy_path, short_id

SEMANTIC_RECIPE = SEMANTIC_TASK.ref          # follows the prompt version (semantic@2)


def eligible(conn) -> list:
    out = []
    for a in db.all_assets(conn):
        if a.status is not AssetStatus.OK or a.kind is not AssetKind.VIDEO:
            continue
        for s in db.shots_for(conn, a.asset_id):
            sal = db.get_analysis(conn, s.shot_id, "salience")
            if sal and sal.payload and sal.payload.l2_eligible and sal.payload.candidate_frames:
                out.append((a, s, sal.payload))
    out.sort(key=lambda t: (t[0].time.corrected_utc.isoformat() if t[0].time.corrected_utc else "~",
                            t[0].asset_id, t[1].index))
    return out


def _faces(conn, shot_id):
    a = db.get_analysis(conn, shot_id, "faces")
    return a.payload if a else None


def to_analysis(shot, payload: Payload, res) -> Analysis:
    base = dict(analysis_id=f"{shot.shot_id}|semantic", shot_id=shot.shot_id, asset_id=shot.asset_id, level="L2",
                kind="semantic", provenance=res.run, recipe_version=SEMANTIC_RECIPE)
    if res.status != "ok":
        return Analysis(**base, status=res.status, reason=res.reason, confidence=0.0)
    d, flags = res.data, []
    refs = list(dict.fromkeys(d["evidence_frames"]))         # de-duplicate, keep order
    ev = [f for f in refs if f in payload.frame_refs]
    conf = float(d["confidence"])
    if not ev or len(ev) != len(refs):
        flags.append("invalid_or_missing_evidence")
        conf = 0.0
    expressions = list(d["expressions"])
    if d.get("expression_visibility") in ("unknown", "no_faces") and expressions:
        expressions = []                                     # faces unreadable: keep the paid answer, drop the claim
        flags.append("expressions_dropped_unclear_faces")
    sp = SemanticPayload(description=d["description"], location_candidate=d["location_candidate"],
                         location_evidence=d["location_evidence"], subjects=d["subjects"], actions=d["actions"],
                         expressions=expressions, gestures=d.get("gestures", []),
                         interactions=d.get("interactions", []),
                         emotional_reactions=d.get("emotional_reactions", []),
                         expression_visibility=d.get("expression_visibility"), emotional_beat=d["emotional_beat"],
                         narrative_relevance=d["narrative_relevance"], composition=d["composition"],
                         evidence_frames=ev, flags=flags)
    return Analysis(**base, status="ok", payload=sp, confidence=conf,
                    evidence=[Evidence(frame=f, t=float(Fraction(f) / shot.rate)) for f in ev])


def _group(todo):
    groups: dict[str, list] = {}
    for item in todo:
        groups.setdefault(item[0].asset_id, []).append(item)
    return list(groups.items())


FACE_ORDER = ("present", "uncertain", "none")
VARIANCE_STOP = 1.5         # a non-cached call costing more than this x its estimate stops the batch


def _speech_bearing(conn, shot) -> bool:
    sp = db.get_analysis(conn, shot.shot_id, "speech")
    return bool(sp and sp.payload and (sp.payload.segments or sp.payload.speech_ratio > 0))


def pilot_select(todo: list, limit: int, face_of=lambda s: "uncertain", speech_of=lambda s: False) -> list:
    """A stratified, deterministic pilot sample of `todo` (time-ordered (asset, shot, salience) tuples): at least one
    speech-bearing and one action_reaction shot when any exist, then round-robin across devices and, within each
    device, across face statuses (present, uncertain, none); from each bucket the shot farthest in time from those
    already picked. Returned in the original (time) order."""
    if limit <= 0:
        return []
    if len(todo) <= limit:
        return list(todo)
    order = {id(t): i for i, t in enumerate(todo)}
    picked: list = []

    def take(t):
        if len(picked) < limit and all(t is not p for p in picked):
            picked.append(t)

    for pred in (lambda t: speech_of(t[1]), lambda t: t[2].action_reaction):
        hits = [t for t in todo if pred(t)]
        if hits:
            take(hits[len(hits) // 2])                         # the middle one: leaves the edges to the strata
    buckets: dict = {}
    for t in todo:
        st = face_of(t[1])
        buckets.setdefault(t[0].device.value, {}).setdefault(st if st in FACE_ORDER else "uncertain", []).append(t)

    def farthest(q):        # time spread: the bucket item farthest (in time order) from everything picked so far
        return max(q, key=lambda t: (min((abs(order[id(t)] - order[id(p)]) for p in picked), default=len(todo)),
                                     -order[id(t)]))

    cursor = dict.fromkeys(buckets, 0)
    while len(picked) < limit:
        progressed = False
        for dev in sorted(buckets):
            for k in range(len(FACE_ORDER)):
                f = FACE_ORDER[(cursor[dev] + k) % len(FACE_ORDER)]
                q = [t for t in buckets[dev].get(f, []) if all(t is not p for p in picked)]
                if q:
                    take(farthest(q))
                    cursor[dev] = (cursor[dev] + k + 1) % len(FACE_ORDER)
                    progressed = True
                    break
            if len(picked) >= limit:
                break
        if not progressed:
            break
    return sorted(picked, key=lambda t: order[id(t)])


def _estimate_cost(provider, payload, task=SEMANTIC_TASK):
    if provider.kind != "remote":
        return 0.0
    try:
        c = provider.cost(provider.estimate(task, payload))
    except Exception:
        return None
    return float(c) if isinstance(c, (int, float)) and math.isfinite(c) else None


def _metric(shot_id, status, run=None, est=None, reason=None) -> dict:
    return {"shot_id": shot_id, "status": status, "cache_hit": bool(run and run.cache_hit),
            "tokens_in": run.tokens_in if run else 0, "tokens_out": run.tokens_out if run else 0,
            "cost": run.cost_usd if run else 0.0, "estimate_cost": est, "latency_s": round(run.latency_s, 3) if run else 0.0,
            "reason": reason}


def _totals(metrics: list) -> dict:
    return {"calls": len(metrics), "cache_hits": sum(1 for m in metrics if m["cache_hit"]),
            "tokens_in": sum(m["tokens_in"] for m in metrics), "tokens_out": sum(m["tokens_out"] for m in metrics),
            "cost_usd": round(sum(m["cost"] for m in metrics), 6),
            "estimate_cost_usd": round(sum(m["estimate_cost"] or 0.0 for m in metrics), 6),
            "latency_s": round(sum(m["latency_s"] for m in metrics), 3)}


def _identity(provider) -> str:
    """The provider's cache identity: model plus every generation setting that changes the answer (Vertex: media
    resolution, thinking level, max output tokens). The same value the gateway puts in the cache key."""
    return str(getattr(provider, "cache_identity", provider.model))


def _pinned(prior, recipe: str, provider) -> bool:
    """A paid `ok` result for this task ref, provider and cache identity: never re-bought because an upstream local
    analysis wobbled (only a prompt revision, i.e. a new task ref, a changed generation config, or an explicit
    refresh re-sends). Rows written before the identity was recorded fall back to task ref + provider id + model,
    and to whichever generation params their provenance did record (media_resolution, thinking_level)."""
    if not (prior is not None and prior.status == "ok" and prior.recipe_version == recipe
            and prior.provenance is not None and prior.provenance.provider == provider.id
            and prior.provenance.model == provider.model):
        return False
    params = prior.provenance.params or {}
    if "cache_identity" in params:
        return params["cache_identity"] == _identity(provider)
    return all(params[k] == getattr(provider, k) for k in ("media_resolution", "thinking_level")
               if k in params and hasattr(provider, k))


def _stamp(an: Analysis, provider) -> Analysis:
    """Record the cache identity in the row's provenance params so the pin key covers the generation config."""
    if an.provenance is None:
        return an
    run = an.provenance.model_copy(update={"params": {**an.provenance.params, "cache_identity": _identity(provider)}})
    return an.model_copy(update={"provenance": run})


def _store(conn, an: Analysis, prior, kept: list) -> bool:
    """Write `an` unless it would downgrade an `ok` row: a failure never replaces a paid result (it is reported in
    `kept` instead)."""
    if an.status != "ok" and prior is not None and prior.status == "ok":
        kept.append({"shot_id": an.shot_id, "status": an.status, "reason": an.reason,
                     "kept_recipe": prior.recipe_version})
        return False
    db.put_analysis(conn, an)
    return True


def _pin_check(prior, payload, stale: list) -> None:
    if payload is not None and payload.payload_hash not in (prior.provenance.input_hashes or []):
        stale.append(prior.shot_id)        # surfaced, never acted on: the paid result stays


def _pin_report(pinned: int, stale: list, kept: list, unchecked: int = 0) -> dict:
    """`pinned_stale_inputs` is null (with `pinned_stale_check` != "complete") when some pinned items were skipped
    without rebuilding their payload (pilot pre-filter, undecoded frames): unknown is never reported as 0."""
    check = "complete" if not unchecked else "not_checked" if unchecked >= pinned else "partial"
    return {"pinned": pinned, "pinned_unchecked": unchecked, "pinned_stale_check": check,
            "pinned_stale_inputs": len(stale) if not unchecked else None, "pinned_stale_ids": stale,
            "not_downgraded": kept}


def run_l2(conn, cfg, mode: str, limit: int = 10, transport=None, log=lambda m: None, cache_root=None,
           paths=None, refresh: bool = False, check_stale: bool = False) -> dict:
    """semantic@N over the L1-eligible shots. A shot with a paid `ok` row for this task ref + provider + cache
    identity is pinned (skipped; never sent). `refresh=True` re-sends pinned shots through the gateway: with
    unchanged inputs that is a cache hit (the cached answer at $0); only changed inputs are billed (budget-capped).
    Pinned shots' frames are not decoded unless `check_stale=True` (the no-send check), which rebuilds their payloads
    and lists those whose inputs changed since the paid call (`pinned_stale_ids`; surfaced, never acted on)."""
    provider = build_provider(cfg.inference, cfg.tools)
    if transport is None and provider.kind == "remote":
        transport = UrllibTransport()
    gw = Gateway(conn, provider, cfg.privacy, cfg.budget_usd, InferenceCache(cache_root or inference_cache_root()),
                 transport, cfg.inference)
    todo, pre_pinned = eligible(conn), 0
    if mode == "pilot":
        if not refresh:                 # a pilot samples only unpinned shots (pinned ones are never re-bought)
            keep = [t for t in todo if not _pinned(db.get_analysis(conn, t[1].shot_id, "semantic"), SEMANTIC_RECIPE,
                                                   provider)]
            pre_pinned, todo = len(todo) - len(keep), keep
        todo = pilot_select(todo, limit, face_of=lambda s: face_status(_faces(conn, s.shot_id),
                                                                       _cands(conn, s.shot_id)),
                            speech_of=lambda s: _speech_bearing(conn, s))
    counts, stopped, metrics, shown = Counter(), None, [], []
    pinned, stale, kept, unchecked = pre_pinned, [], [], pre_pinned
    acfg, ffmpeg = cfg.analysis, cfg.tools.ffmpeg
    for aid, items in _group(todo):
        rows = [(a, s, sal, prior, not refresh and _pinned(prior, SEMANTIC_RECIPE, provider))
                for a, s, sal in items for prior in (db.get_analysis(conn, s.shot_id, "semantic"),)]
        need = {f for _, _, sal, _, pin in rows if check_stale or not pin for f in sal.candidate_frames}
        frames, frame_err = {}, None
        if provider.kind != "null" and need:    # null, or every shot pinned: nothing to decode
            try:
                proxy = resolve_proxy_path(conn, db.get_proxy(conn, aid))
                if proxy is None or not proxy.exists():
                    raise FileNotFoundError("proxy missing")
                frames = read_frames(proxy, need, acfg.payload_long_edge, ffmpeg)
            except Exception as exc:    # one bad proxy never stops the run
                frame_err = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        for a, s, sal, prior, pin in rows:
            if pin and not check_stale:     # paid result kept; frames not decoded, staleness not checked
                pinned += 1
                unchecked += 1
                continue
            faces = _faces(conn, s.shot_id)
            if provider.kind != "null" and (frame_err or not set(sal.candidate_frames) <= set(frames)):
                if pin:                 # inputs can't be rebuilt: still pinned, staleness unknown
                    pinned += 1
                    unchecked += 1
                    continue
                reason = f"frames unavailable ({frame_err or 'decode returned fewer frames'})"
                db.add_error(conn, "l2", aid, None, reason)
                run = ModelRun(provider=provider.id, model=provider.model, prompt_id=SEMANTIC_TASK.id,
                               prompt_version=SEMANTIC_TASK.version, created_at=datetime.now(timezone.utc))
                _store(conn, Analysis(analysis_id=f"{s.shot_id}|semantic", shot_id=s.shot_id, asset_id=aid,
                                      level="L2", kind="semantic", status="error", reason=reason,
                                      confidence=0.0, provenance=run, recipe_version=SEMANTIC_RECIPE), prior, kept)
                counts["error"] += 1
                metrics.append(_metric(s.shot_id, "error", reason=reason))
                continue
            if provider.kind != "null":
                payload = frames_payload(aid, s.shot_id, {f: frames[f] for f in sal.candidate_frames}, faces,
                                         acfg.payload_long_edge)
            else:
                payload = Payload(asset_id=aid, shot_id=s.shot_id, kind="frames", mime="image/jpeg", parts=(),
                                  frame_refs=tuple(sorted(sal.candidate_frames)),
                                  face_status=face_status(faces, sal.candidate_frames))
            if pin:
                pinned += 1
                _pin_check(prior, payload, stale)
                continue
            ctx = {k: (an.payload if (an := db.get_analysis(conn, s.shot_id, k)) else None)
                   for k in ("technical", "faces", "speech")}
            est = _estimate_cost(provider, payload)
            res = gw.infer(SEMANTIC_TASK, payload, context=ctx)
            an = _stamp(to_analysis(s, payload, res), provider)
            _store(conn, an, prior, kept)
            counts[res.status] += 1
            metrics.append(_metric(s.shot_id, res.status, res.run, est, res.reason))
            if mode == "pilot":
                shown.append((a, s, payload, an))
            if res.status == "blocked_budget":
                stopped = "budget"
                log("L2 stopped: budget cap reached")
                break
            if (not res.run.cache_hit and est and res.run.cost_usd > VARIANCE_STOP * est):
                stopped = "cost_variance"
                log(f"L2 stopped: cost variance on {s.shot_id} (actual ${res.run.cost_usd:.6f} > "
                    f"{VARIANCE_STOP} x estimate ${est:.6f})")
                break
        if stopped:
            break
    out = {"mode": mode, "shots": len(todo), "by_status": dict(counts), "calls": gw.calls,
           "cache_hits": gw.cache_hits, "cost_total_usd": round(db.cost_total(conn), 6), "cap_usd": cfg.budget_usd,
           "provider": provider.id, "model": provider.model, "stopped": stopped,
           **_pin_report(pinned, stale, kept, unchecked),
           "call_metrics": metrics, "totals": _totals(metrics)}
    if mode == "pilot" and paths is not None:
        with atomic_output(paths.manifests / "l2_pilot.json") as tmp:
            tmp.write_text(json.dumps(out, indent=2))
        _pilot_page(paths, shown, out)
    return out


def _cands(conn, shot_id):
    sal = db.get_analysis(conn, shot_id, "salience")
    return sal.payload.candidate_frames if sal and sal.payload else []


def _esc(v) -> str:
    return html.escape(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))


def _pilot_page(paths, shown, out):
    """Local-only review page: the exact JPEG bytes sent per shot (frame-labelled, cited evidence outlined) and every
    SemanticPayload field. Every model- or catalog-derived string is html-escaped."""
    img_dir = paths.reviews / "l2_pilot"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.jpg"):       # only our own previous pilot images
        old.unlink()
    fields = list(SemanticPayload.model_fields)
    fields = [f for f in fields if f not in ("schema_version", "kind")]
    rows = []
    for a, s, payload, an in shown:
        ev = set(an.payload.evidence_frames) if an.payload else set()
        cells = []
        for n, jpg in zip(payload.frame_refs, payload.parts):
            name = f"{short_id(a.asset_id)}_{s.index}_{n}.jpg"
            (img_dir / name).write_bytes(jpg)
            cls = ' class="ev"' if n in ev else ""
            cells.append(f'<figure{cls}><img src="l2_pilot/{html.escape(name)}" height="160">'
                         f"<figcaption>frame {int(n)}</figcaption></figure>")
        dump = an.payload.model_dump(mode="json") if an.payload else {}
        trs = "".join(f"<tr><th>{html.escape(f)}</th><td>{_esc(dump.get(f))}</td></tr>" for f in fields)
        rows.append(f"<section><h2>{html.escape(s.shot_id)}</h2>"
                    f"<p>{html.escape(a.device.value)} &middot; status: {html.escape(an.status)} &middot; "
                    f"confidence: {an.confidence:.2f} &middot; faces: {html.escape(payload.face_status)} &middot; "
                    f"reason: {_esc(an.reason)}</p><div class='frames'>{''.join(cells)}</div>"
                    f"<table>{trs}</table></section>")
    t = out["totals"]
    page = ("<!doctype html><meta charset='utf-8'><title>L2 pilot review</title>"
            "<style>body{font:13px -apple-system,sans-serif;background:#111;color:#ddd}"
            "figure{display:inline-block;margin:4px;padding:3px;border:3px solid transparent}"
            "figure.ev{border-color:#4c4}th{text-align:left;padding-right:12px;color:#999}"
            "section{border-top:1px solid #333;padding:8px 0}</style>"
            f"<h1>L2 pilot (local only): {html.escape(str(out['provider']))} / {html.escape(str(out['model']))}</h1>"
            f"<p>calls {t['calls']} &middot; tokens {t['tokens_in']} in / {t['tokens_out']} out &middot; "
            f"cost ${t['cost_usd']:.4f} (estimate ${t['estimate_cost_usd']:.4f}) &middot; "
            f"stopped: {_esc(out['stopped'])}</p>"
            "<p>Outlined frames are the ones the model cited as evidence.</p>" + "".join(rows))
    with atomic_output(paths.reviews / "l2_pilot.html") as tmp:
        tmp.write_text(page, encoding="utf-8")


def estimate_l2(conn, paths, cfg, samples: int = 12) -> dict:
    """Dry run: counts, tokens, $ (only when prices are pinned; per shot and in total). A remote provider's own
    estimate() gives the bound (no credential is fetched: that happens only in build_request); null/local use the
    configured formula. Also: predicted policy decisions now and under the CP2
    proposal, and a local page with the exact JPEGs that would be sent. No network, no gateway."""
    icfg = cfg.inference
    todo = eligible(conn)
    provider = build_provider(icfg, cfg.tools)       # never fetches a credential: that happens in build_request
    remote = provider.kind == "remote"
    priced = icfg.price_input_per_mtok is not None and icfg.price_output_per_mtok is not None
    per_shot = []
    for a, s, sal in todo:
        refs = tuple(sorted(set(sal.candidate_frames)))
        if remote:      # the provider's own bound; image tokens depend on the part count, not the bytes
            stub = Payload(asset_id=a.asset_id, shot_id=s.shot_id, kind="frames", mime="image/jpeg",
                           parts=(b"",) * len(refs), frame_refs=refs, face_status="uncertain")
            u = provider.estimate(SEMANTIC_TASK, stub)
            c = float(provider.cost(u))
        else:           # null/local: the configured formula (2 x expected = the registry's max_output_tokens)
            u = Usage(icfg.prompt_overhead_tokens + len(refs) * icfg.tokens_per_image, 2 * icfg.expected_output_tokens)
            c = (u.tokens_in / 1e6 * icfg.price_input_per_mtok + u.tokens_out / 1e6 * icfg.price_output_per_mtok
                 if priced else None)
        per_shot.append({"shot_id": s.shot_id, "frames": list(refs), "images": len(refs), "tokens_in": u.tokens_in,
                         "tokens_out": u.tokens_out, "cost_usd": c})
    images = sum(p["images"] for p in per_shot)
    tokens_in = sum(p["tokens_in"] for p in per_shot)
    tokens_out = sum(p["tokens_out"] for p in per_shot)
    cost = sum(p["cost_usd"] for p in per_shot) if (remote or priced) else None
    proposal = Privacy(cloud_vision=True, cloud_faces=True)
    statuses, now, cp2 = Counter(), Counter(), Counter()
    for a, s, sal in todo:
        st = face_status(_faces(conn, s.shot_id), sal.candidate_frames)
        statuses[st] += 1
        # switches + face status only: content checks run on the real bytes in the gateway
        now["allow" if switch_decision(cfg.privacy, "frames", st).allowed else "deny"] += 1
        cp2["allow" if switch_decision(proposal, "frames", st).allowed else "deny"] += 1
    est = {"shots": len(todo), "images": images, "tokens_in": tokens_in, "tokens_out": tokens_out,
           "cost_usd": math.ceil(cost * 1e4) / 1e4 if cost is not None else None, "cap_usd": cfg.budget_usd,
           "within_cap": (cost <= cfg.budget_usd) if cost is not None else None, "model": icfg.model,
           "tokens_per_image": getattr(provider, "tokens_per_image", icfg.tokens_per_image),
           "estimator": f"provider:{provider.id}" if remote else "formula", "per_shot": per_shot,
           "face_status": dict(statuses), "decisions_now": dict(now),
           "decisions_cp2_proposal": dict(cp2),
           "action_reaction_shots": sum(1 for *_, sal in todo if sal.action_reaction),
           "segments": "deferred (not built in M2)",
           "decisions_note": "predicted from privacy switches and face status only; byte-level checks at send "
                             "time (metadata, decodability, part counts) can still deny"}
    _sample_page(conn, paths, cfg, todo, samples)
    with atomic_output(paths.manifests / "l2_estimate.json") as tmp:
        tmp.write_text(json.dumps(est, indent=2))
    return est


def _sample_page(conn, paths, cfg, todo, samples):
    out_dir = paths.reviews / "l2_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):     # only our own previous samples; nothing else in the dir is touched
        old.unlink()
    step = max(1, len(todo) // max(1, samples))
    rows = []
    for a, s, sal in todo[::step][:samples]:
        try:
            proxy = resolve_proxy_path(conn, db.get_proxy(conn, a.asset_id))
            frames = read_frames(proxy, sal.candidate_frames, cfg.analysis.payload_long_edge, cfg.tools.ffmpeg)
        except Exception:       # a broken proxy must not abort the dry run; that shot just has no samples
            frames = {}
        cells = []
        for f in sorted(frames):
            name = f"{short_id(a.asset_id)}_{f}.jpg"
            (out_dir / name).write_bytes(encode_jpeg(frames[f], cfg.analysis.payload_long_edge))
            cells.append(f'<img src="l2_samples/{html.escape(name)}" height="160">')
        st = face_status(_faces(conn, s.shot_id), sal.candidate_frames)
        rows.append(f"<tr><td>{html.escape(s.shot_id)}<br>{html.escape(a.device.value)}<br>faces: {st}</td>"
                    f"<td>{''.join(cells)}</td></tr>")
    page = ("<!doctype html><meta charset='utf-8'><title>L2 dry run: sample payloads</title>"
            "<body style='font:13px -apple-system,sans-serif;background:#111;color:#ddd'>"
            "<h1>Exactly what would be sent (local only, not uploaded)</h1><table>" + "".join(rows) + "</table>")
    with atomic_output(paths.reviews / "l2_dryrun.html") as tmp:
        tmp.write_text(page, encoding="utf-8")


# ---------- photo_semantic@1 (M3 T3b, owner approval A4) ----------------------------------------------------------
# Photos have no shots: rows are keyed by the pseudo shot id `photo:<hex16>` (core.models.make_photo_pid), which the
# audit and the cost ledger record too. Same gateway as run_l2: policy + audit, cache, budget, bounded retries,
# conservative timeout reservation, ledger, schema validation.
PHOTO_RECIPE = PHOTO_SEMANTIC_TASK.ref
PHOTO_SUBCAP_USD = 0.80                 # A4: maximum incremental spend for photo L2
PHOTO_PAYLOAD_LONG_EDGE = 512
PHOTO_PILOT_MAX = 20                    # a pilot is a sample, never a batch
PHOTO_PILOT_MIN_CALLS = 5               # `full` needs at least this many confirmed, priced pilot calls


def photo_inference(icfg: InferenceConfig) -> InferenceConfig:
    """The project's inference config with this task's settings (MEDIUM, 1000 output tokens); re-validated so derived
    values (Vertex image tokens) follow."""
    return InferenceConfig.model_validate({**icfg.model_dump(mode="json"), **PHOTO_INFERENCE_OVERRIDES})


def photo_to_analysis(asset_id: str, payload: Payload, res) -> Analysis:
    pid = payload.shot_id
    base = dict(analysis_id=f"{pid}|photo_semantic", shot_id=pid, asset_id=asset_id, level="L2",
                kind="photo_semantic", provenance=res.run, recipe_version=PHOTO_RECIPE)
    if res.status != "ok":
        return Analysis(**base, status=res.status, reason=res.reason or res.status, confidence=0.0)
    d, flags = res.data, []
    refs = list(dict.fromkeys(d["evidence_frames"]))
    ev = [f for f in refs if f in payload.frame_refs]
    conf = float(d["confidence"])
    if not ev or len(ev) != len(refs):
        flags.append("invalid_or_missing_evidence")
        conf = 0.0
    expressions = list(d["expressions"])
    if d.get("expression_visibility") in ("unknown", "no_faces") and expressions:
        expressions = []                                     # faces unreadable: keep the paid answer, drop the claim
        flags.append("expressions_dropped_unclear_faces")
    keep = ("description", "subjects", "actions", "gestures", "interactions", "emotional_reactions",
            "expression_visibility", "location_candidate", "location_evidence", "composition", "quality_notes",
            "emotional_beat", "narrative_relevance")
    sp = PhotoSemanticPayload(**{k: d.get(k) for k in keep if d.get(k) is not None}, expressions=expressions,
                              evidence_frames=ev, flags=flags)
    sp = sp.model_copy(update={"flags": flags + scan_flags(sp)})   # surfaced for review, never silently dropped
    return Analysis(**base, status="ok", payload=sp, confidence=conf,
                    evidence=[Evidence(frame=f, t=0.0) for f in ev])


def photo_payload(asset_id: str, preview, face_status_: str, long_edge: int = PHOTO_PAYLOAD_LONG_EDGE) -> Payload:
    """One fresh JPEG re-encoded from the preview's decoded pixels: no metadata can survive (policy re-checks)."""
    from PIL import Image
    import numpy as np
    from travelstudio.core.models import make_photo_pid
    with Image.open(preview) as im:
        rgb = np.asarray(im.convert("RGB"))
    return Payload(asset_id=asset_id, shot_id=make_photo_pid(asset_id), kind="frames", mime="image/jpeg",
                   parts=(encode_jpeg(rgb, long_edge),), frame_refs=(0,), face_status=face_status_)


def _spread(items: list, limit: int) -> list:
    """`limit` items evenly spaced over a ranked list (deterministic): the pilot sees the whole ranking."""
    if limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    idx = sorted({round(i * (len(items) - 1) / (limit - 1)) for i in range(limit)}) if limit > 1 else [0]
    return [items[i] for i in idx]


def _photo_strict(provider, icfg) -> tuple[float | None, Usage | None]:
    """The strict per-call bound (all photo payloads are one image, so one stub is exact for every candidate)."""
    stub = Payload(asset_id="sha256:" + "0" * 64, shot_id="photo:0000000000000000", kind="frames",
                   mime="image/jpeg", parts=(b"",), frame_refs=(0,), face_status="uncertain")
    if provider.kind == "remote":                  # the provider's own bound; never fetches a credential
        u = provider.estimate(PHOTO_SEMANTIC_TASK, stub)
        return float(provider.cost(u)), u
    if icfg.price_input_per_mtok is None or icfg.price_output_per_mtok is None:
        return None, None
    u = Usage(icfg.prompt_overhead_tokens + icfg.tokens_per_image, 2 * icfg.expected_output_tokens)
    return u.tokens_in / 1e6 * icfg.price_input_per_mtok + u.tokens_out / 1e6 * icfg.price_output_per_mtok, u


def _price(provider, icfg):
    pin = getattr(provider, "price_in", icfg.price_input_per_mtok)
    pout = getattr(provider, "price_out", icfg.price_output_per_mtok)
    return pin, pout


def photo_pilot_mean(conn) -> tuple[float | None, int]:
    """Mean actual cost of confirmed photo calls so far (pilot data); unconfirmed reservations are excluded."""
    r = conn.execute("SELECT AVG(cost_usd), COUNT(*) FROM cost_ledger WHERE task = ? AND cost_usd > 0",
                     (PHOTO_RECIPE,)).fetchone()
    return (float(r[0]) if r[1] else None), int(r[1])


def _expected(conn, provider, icfg, strict_usd, strict_u) -> tuple[float | None, str]:
    """Expected per-photo cost: the pilot mean when there is one; else an M2-derived figure (text at ~4 bytes per
    token + the fixed image tokens in; the mean semantic@2 output tokens out, capped at the strict bound)."""
    mean, n = photo_pilot_mean(conn)
    if mean is not None:
        return mean, "pilot_mean"
    r = conn.execute("SELECT AVG(tokens_out), COUNT(*) FROM cost_ledger WHERE task LIKE 'semantic@%' "
                     "AND task NOT LIKE '%:unconfirmed' AND tokens_out > 0").fetchone()
    pin, pout = _price(provider, icfg)
    if not r[1] or strict_u is None or pin is None or pout is None:
        return None, "none"
    tpi = getattr(provider, "tokens_per_image", icfg.tokens_per_image)
    tin = max(0, strict_u.tokens_in - tpi) / 4 + min(tpi, strict_u.tokens_in)
    tout = min(float(r[0]), strict_u.tokens_out)
    return tin / 1e6 * pin + tout / 1e6 * pout, "m2_output_tokens_mean+text_bytes/4"


def _fits(remaining: float, per: float | None) -> int | None:
    return int(remaining // per + 1e-9) if per else None
