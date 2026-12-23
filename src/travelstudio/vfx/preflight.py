"""VFX preflight (E1 T14): brief -> catalog shortlist with MEASURED source facts, handles and a risk checklist.

It reads the project catalog READ-ONLY (sqlite `mode=ro`; `catalog.db.connect` would run migrations, i.e. write),
never renders, never launches an application and never calls the cloud. Without `scene=True` the items only E2 can
measure are reported explicitly as `not_assessed`, never guessed. With `scene=True` (E2-C) the candidate pool gets
MEASURED camera evidence from validated scene artifacts (travelstudio.vfx.scene.preflight_scene): motion, tracking
confidence, independent motion, untrackable regions, calibration status and geometric warnings; pair camera-motion
risk then comes from the measured trajectories at the join. Depth and segmentation stay not_assessed here (they need
an object prompt).

Handles (E2-C fix): a handle is the source material outside the chosen range. A catalog shot that spans the whole
clip has NO chosen edit range yet, so its handles are `unknown` (not 0 s); pass `ranges={file: [in, out_excl]}` to get
measured handles. A missing asset frame count also gives an unknown handle.

Matching is deliberately simple and explainable: case-insensitive token overlap between the brief and the catalog's
existing semantic text (description, subjects, actions, composition, location candidate, flags).
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from typing import Iterable, Optional

from travelstudio.catalog import db
from travelstudio.core.models import AssetStatus
from travelstudio.vfx import protect
from travelstudio.vfx.paths import vfx_root

E2 = "E2 (camera solve / depth / segmentation)"
DEFAULT_TARGET = {"w": 1080, "h": 1920, "fps": "30000/1001", "seconds": [15, 22]}
MIN_HANDLE_S = 1.0
PAIR_POOL = 4
PROOF = "3-5 s composite of the transition on the real plates, at target resolution, before any full render"
STOP = {"the", "and", "for", "with", "from", "into", "onto", "between", "real", "footage", "shot", "shots", "clip",
        "clips", "transition", "testing", "test", "harness", "second", "seconds", "that", "this", "over", "under",
        "through", "very", "some", "one", "two", "three", "four", "five", "its", "are", "was", "were", "has", "have"}
TECH = ("motion_mean", "shake", "sharpness", "exposure_mean", "clip_low_pct", "clip_high_pct", "noise")
STRATEGIES = {
    "camera_motion_mismatch": "match the move: stabilise/lock one side or re-time it, or hide the join in a fast "
                              "occluding element (water sheet, whip)",
    "camera_motion": "measure the camera motion first (E2 solve not available): prefer the calmer plate as the base",
    "resolution_mismatch": "conform both to the target in the finish; keep the lower-resolution plate small or "
                           "behind the effect",
    "fps_mismatch": "conform frame rates before compositing (no blend retime across the join)",
    "short_handles": "choose a longer source range or extend with a time-remap hold; the effect needs >= 1 s of "
                     "handle on each side",
    "excluded_or_unprocessed": "do not use until the owner re-includes it and the catalog has analysed it",
    "none": "direct prototype: match cut / effect transition on the real plates",
}


def _u(v) -> str:
    return "unknown" if v is None else str(v)


def tokens(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(w) < 3 or w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def _ro(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"no catalog at {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _tc(frame: int, rate: Fraction) -> str:
    fps = max(1, round(rate))
    s, f = divmod(int(frame), fps)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def _semantic_text(p) -> str:
    parts = [p.description or "", p.composition or "", p.location_candidate or ""]
    parts += list(p.subjects) + list(p.actions) + list(p.flags)
    return " ".join(parts)


def _handles(src_in: int, src_out: int, total: Optional[int], rate: Fraction, basis: str) -> dict:
    """before/after = frames available outside [src_in, src_out). None = unknown (never reported as 0)."""
    reason = None
    if total is None:
        before, after, reason = src_in, None, "asset frame count unknown"
    elif basis == "catalog_shot" and src_in == 0 and src_out >= total:
        before = after = None
        reason = "whole-clip shot: no edit range chosen yet, so the handles are unknown (pass an explicit range)"
    else:
        before, after = src_in, total - src_out
    sec = lambda f: None if f is None else round(float(f / rate), 3)
    return {"before_frames": before, "after_frames": after, "before_s": sec(before), "after_s": sec(after),
            "basis": basis if reason is None else "unknown", **({"reason": reason} if reason else {})}


def _candidate(conn, shot, terms: set[str], must: set[str], ranges: Optional[dict] = None) -> Optional[dict]:
    sem = db.get_analysis(conn, shot.shot_id, "semantic")
    tech = db.get_analysis(conn, shot.shot_id, "technical")
    sp = sem.payload if sem is not None and sem.status == "ok" else None
    tp = tech.payload if tech is not None and tech.status == "ok" else None
    stoks = tokens(_semantic_text(sp)) if sp is not None else set()
    matched = sorted(terms & stoks)
    if not matched:
        return None
    asset = db.get_asset(conn, shot.asset_id)
    rate = Fraction(shot.rate)
    total = asset.frame_count if asset is not None else None
    fname = Path(asset.paths[0]).name if asset and asset.paths else None
    src_in, src_out, basis = shot.src_in, shot.src_out, "catalog_shot"
    if ranges and fname in ranges:
        src_in, src_out = int(ranges[fname][0]), int(ranges[fname][1]); basis = "explicit_range"
        if total is not None and not (0 <= src_in < src_out <= total):
            raise ValueError(f"range {ranges[fname]} for {fname} is outside the asset (0..{total})")
    w = (asset.display_width or asset.width) if asset else None
    h = (asset.display_height or asset.height) if asset else None
    facts = {"resolution": [w, h] if w and h else None, "fps": f"{rate.numerator}/{rate.denominator}",
             "duration_s": round(float((src_out - src_in) / rate), 3),
             "asset_frames": total, "rotation": asset.rotation if asset else None,
             **{k: (getattr(tp, k) if tp is not None else None) for k in TECH}}
    status = asset.status.value if asset is not None else "missing"
    risks = []
    if asset is None or asset.status != AssetStatus.OK or sp is None or tp is None:
        why = [] if asset is not None else ["asset missing from catalog"]
        if asset is not None and asset.status != AssetStatus.OK:
            why.append(f"asset {status}" + (f": {asset.status_reason}" if asset.status_reason else ""))
        if tp is None:
            why.append("no technical analysis")
        if sp is None:
            why.append("no semantic analysis")
        risks.append({"risk": "excluded_or_unprocessed", "detail": "; ".join(why)})
    return {
        "shot_id": shot.shot_id, "asset_id": shot.asset_id,
        "file": Path(asset.paths[0]).name if asset and asset.paths else None,
        "path": asset.paths[0] if asset and asset.paths else None,
        "src_in": src_in, "src_out": src_out, "src_in_tc": _tc(src_in, rate),
        "src_out_tc": _tc(src_out, rate), "range_basis": basis, "status": status,
        "description": sp.description if sp is not None else None, "matched": matched,
        "score": len(matched) + 2 * len(must & stoks),
        "narrative_relevance": sp.narrative_relevance if sp is not None else None,
        "facts": facts,
        "handles": _handles(src_in, src_out, total, rate, basis),
        "risks": risks, "_tokens": stoks,
    }


def _pair(a: dict, b: dict, target: dict) -> dict:
    risks = []
    ma, mb = a["facts"]["motion_mean"], b["facts"]["motion_mean"]
    measured = None
    if a.get("scene") and b.get("scene"):
        from travelstudio.vfx.scene.preflight_scene import pair_camera_risk
        measured = pair_camera_risk(a["scene"]["camera"], b["scene"]["camera"])
    if measured is not None:
        risks.append(measured)
    elif ma is None or mb is None:
        risks.append({"risk": "camera_motion", "status": "unknown", "detail": "no motion signal in the catalog"})
    elif abs(ma - mb) > max(1.0, 0.5 * max(ma, mb)):
        risks.append({"risk": "camera_motion_mismatch", "status": "risk", "detail": f"motion_mean {ma} vs {mb}"})
    ra, rb = a["facts"]["resolution"], b["facts"]["resolution"]
    tw, th = target.get("w"), target.get("h")
    if ra != rb or any(r is None or (tw and th and (min(r) < min(tw, th) or max(r) < max(tw, th)))
                       for r in (ra, rb)):
        risks.append({"risk": "resolution_mismatch", "status": "risk", "detail": f"{ra} vs {rb}; target {tw}x{th}"})
    fa, fb = Fraction(a["facts"]["fps"]), Fraction(b["facts"]["fps"])
    tf = Fraction(target.get("fps", "30000/1001"))
    if fa != fb or fa != tf:
        risks.append({"risk": "fps_mismatch", "status": "risk", "detail": f"{a['facts']['fps']} vs "
                                                                          f"{b['facts']['fps']}; target {tf}"})
    ah, bh = a["handles"]["after_s"], b["handles"]["before_s"]
    if ah is None or bh is None:
        why = "; ".join(x for x in (a["handles"].get("reason"), b["handles"].get("reason")) if x)
        risks.append({"risk": "short_handles", "status": "unknown",
                      "detail": f"A after {_u(ah)} s, B before {_u(bh)} s: handle unknown ({why})"})
    elif ah < MIN_HANDLE_S or bh < MIN_HANDLE_S:
        risks.append({"risk": "short_handles", "status": "risk",
                      "detail": f"A after {ah} s, B before {bh} s (< {MIN_HANDLE_S} s)"})
    for c, side in ((a, "A"), (b, "B")):
        for r in c["risks"]:
            risks.append({**r, "status": "risk", "detail": f"{side}: {r['detail']}"})
    open_risks = [r for r in risks if r.get("status") != "ok"]
    keys = [r["risk"] for r in open_risks] or ["none"]
    n = len(open_risks)
    na = E2 if measured is None else "E2 depth / segmentation (camera motion measured)"
    return {"a": a["shot_id"], "b": b["shot_id"], "a_file": a["file"], "b_file": b["file"], "risks": risks,
            "strategies": sorted({STRATEGIES[k] for k in keys}), "not_assessed": na,
            "proof_required": PROOF, "complexity": "S" if n <= 1 else ("M" if n <= 3 else "L")}


def _md(rep: dict) -> str:
    L = [f"# VFX preflight", "", f"- brief: {rep['brief']}", f"- project: `{rep['project']}`",
         f"- target: {rep['target']}", f"- not_assessed: {rep['not_assessed']} (camera solve, depth, segmentation "
         "are NOT measured in E1)", ""]
    if rep["must_include_missing"]:
        L += [f"- must_include terms with no match: {', '.join(rep['must_include_missing'])}", ""]
    L += ["## Shortlist (catalog facts)", "", "| # | file | range (tc) | dur s | res | fps | motion | handles s "
          "(before/after) | matched | status |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(rep["shortlist"], 1):
        f = c["facts"]
        L.append(f"| {i} | {c['file']} | {c['src_in_tc']}-{c['src_out_tc']} (f{c['src_in']}-{c['src_out']}) | "
                 f"{f['duration_s']} | {f['resolution']} | {f['fps']} | {f['motion_mean']} | "
                 f"{_u(c['handles']['before_s'])}/{_u(c['handles']['after_s'])} | {', '.join(c['matched'])} | {c['status']} |")
    scened = [c for c in rep["shortlist"] if c.get("scene")]
    if scened:
        L += ["", "## Measured camera evidence (E2 scene artifacts, validated)", ""]
        for c in scened:
            ev = c["scene"]["camera"]
            L.append(f"### {c['file']} f{c['src_in']}-{c['src_out']} ({c['range_basis']})")
            if ev.get("status") != "assessed":
                L += [f"- camera: not_assessed ({ev.get('reason', '')})", ""]; continue
            if ev.get("note"):
                L.append(f"- {ev['note']}")
            for name, w in ev["windows"].items():
                if w.get("status") != "assessed":
                    L.append(f"- {name}: not_assessed ({w.get('reason')})"); continue
                m, t = w["motion"], w["trajectory"]
                L += [f"- **{name}** frames {w['range'][0]}+{w['range'][1]} | artifact `{w['artifact'][:12]}` (verified) | "
                      f"tracking confidence {w['tracking_confidence']} | trajectory {t['by_status']} in {t['segments']} segment(s)",
                      (f"  - motion: {m['dominant']}; mean {m.get('mean_speed_px_per_frame')} px/frame; "
                       f"sum ({m.get('sum_dx_px')}, {m.get('sum_dy_px')}) px; scale {m.get('scale_total')}" if m.get("measured_frames")
                       else f"  - motion: {m['dominant']} - not measured, NOT zero"),
                      f"  - independent motion (median): {w['independent_motion']['median']}; untrackable flat area (median): "
                      f"{w['untrackable']['flat_frac_median']}",
                      f"  - camera model: {w['camera_model']}", f"  - solve: {w['solve_feasibility']}",
                      f"  - pin model (from this shot's evidence): {w.get('pin_model')}; continuity "
                      + "; ".join(f"{k}: {v['anchor_switches']} switches, worst step {v['step_vs_perstep_px_max']} px, "
                                  f"{len(v['jump_frames'] or [])} jumps" for k, v in (w.get('continuity') or {}).items()),
                      f"  - calibration ({w['recording_mode']}): {w['calibration'].get('status')}"
                      + (" + UNVALIDATED_SINGLE_CLIP estimate (diagnostic only)" if w['calibration'].get('unvalidated_single_clip') else "")]
                L += [f"  - warning: {x}" for x in w["geometric_warnings"]]
            L.append("")
    L += ["", "## Candidate pairs (A -> B)", ""]
    for p in rep["pairs"]:
        L.append(f"### {p['a_file']} -> {p['b_file']}  (complexity {p['complexity']})")
        L += [f"- risk: {r['risk']} ({r['status']}): {r['detail']}" for r in p["risks"]] or ["- risk: none measured"]
        L += [f"- strategy: {s}" for s in p["strategies"]]
        L += [f"- not_assessed: {p['not_assessed']}", f"- proof required: {p['proof_required']}", ""]
    L += ["Inspect the shortlisted frames before choosing (run `travelstudio audit-view` first). "
          "Nothing here was rendered or uploaded."]
    return "\n".join(L) + "\n"


def _shortlist(cands: list[dict], terms: set[str], top: int) -> list[dict]:
    """Coverage first, then score: a transition brief names two sides (A and B); without this the side with more
    footage fills the whole shortlist. Each term (rarest first) gets its best candidate, then the rest by score."""
    by_term = {t: [c for c in cands if t in c["_tokens"]] for t in terms}
    chosen: list[dict] = []
    for t in sorted((t for t in by_term if by_term[t]), key=lambda t: (len(by_term[t]), t)):
        if len(chosen) >= top:
            break
        if any(t in c["_tokens"] for c in chosen):
            continue
        chosen.append(by_term[t][0])
    chosen += [c for c in cands if c not in chosen][: max(0, top - len(chosen))]
    return chosen


def preflight(brief: str, project_root: Path, target: Optional[dict] = None, must_include: Iterable[str] = (),
              out_dir: Optional[Path] = None, top: int = 8, ranges: Optional[dict] = None, scene: bool = False,
              scene_cache=None) -> dict:
    project_root = Path(project_root)
    target = {**DEFAULT_TARGET, **(target or {})}
    terms = tokens(brief)
    must = set().union(*(tokens(m) for m in must_include)) if must_include else set()
    if not terms and not must:
        raise ValueError("the brief has no searchable terms")
    if out_dir is None:
        out_dir = vfx_root() / "preflight" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_dir = Path(out_dir)
    if protect.is_protected(out_dir):
        raise PermissionError(f"{out_dir} is protected")
    if (out_dir / "preflight.json").exists():
        raise FileExistsError(f"{out_dir} already holds a preflight: use a fresh directory")
    conn = _ro(project_root / "catalog" / "catalog.db")
    try:
        cands = [c for c in (_candidate(conn, s, terms | must, must, ranges) for s in db.all_shots(conn)) if c]
    finally:
        conn.close()
    cands.sort(key=lambda c: (-c["score"], -(c["narrative_relevance"] or 0), c["shot_id"]))
    short = _shortlist(cands, terms | must, top)
    found = set().union(*(c["_tokens"] for c in short)) if short else set()
    missing = sorted(m for m in must if m not in found)
    pool = short[:PAIR_POOL]
    if scene:
        from travelstudio.vfx.scene.preflight_scene import camera_evidence
        for c in pool:
            c["scene"] = {"camera": camera_evidence(c["path"], c["src_in"], c["src_out"], cache=scene_cache)
                          if c["path"] else {"status": "not_assessed", "reason": "no path"},
                          "depth": "not_assessed (needs an object/region prompt)",
                          "segmentation": "not_assessed (needs an object prompt)"}
    pairs = [_pair(a, b, target) for a, b in permutations(pool, 2)]
    for c in short:
        c.pop("_tokens")
    rep = {"created": datetime.now(timezone.utc).isoformat(), "brief": brief, "project": str(project_root),
           "terms": sorted(terms), "must_include": sorted(must), "must_include_missing": missing, "target": target,
           "not_assessed": ({"camera_solve": E2, "depth": E2, "segmentation": E2} if not scene else
                            {"depth": E2, "segmentation": E2,
                             "camera": "measured for the candidate pool (2D camera_cv); 3D solve per solve_feasibility"}),
           "scene_analysis": bool(scene),
           "shortlist": short, "pairs": pairs, "rendered": False, "cloud_calls": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preflight.json").write_text(json.dumps(rep, indent=1))
    (out_dir / "PREFLIGHT.md").write_text(_md(rep))
    rep["out_dir"] = str(out_dir)
    return rep
