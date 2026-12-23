"""Shot relationship graph (spec §8). Edges are built over candidate pairs only: consecutive shots of an asset,
shots within ±10 min of corrected time, and the top-k visual neighbours per embedding provider. Every edge records
method + version. Scores are rule-based measurements, not judgements of quality."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction

import numpy as np

from travelstudio.analysis.embeddings import providers as embedding_providers
from travelstudio.catalog import db
from travelstudio.core.models import AssetStatus, ShotRelationship

VERSION = "1"
WINDOW_S = 600
TOP_K = 5
PRIMARY_VISUAL = ("hist_phash", "1")      # only this provider drives match_cut: other providers' scales differ
# (valence, arousal) per beat: the emotional_progression rule's only input besides the beats themselves
BEATS = {"calm": (0.3, 0.2), "joyful": (0.8, 0.6), "excited": (0.7, 0.9), "tender": (0.7, 0.3), "awe": (0.7, 0.6),
         "curious": (0.5, 0.5), "reflective": (0.4, 0.2), "tired": (0.2, 0.1), "tense": (-0.3, 0.7),
         "neutral": (0.5, 0.4)}
_MAX_BEAT_DIST = math.hypot(1.1, 0.8)


@dataclass
class View:
    shot: object
    asset: object
    t: datetime | None
    tech: object
    faces: object
    speech: object
    sem: object


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _payload(conn, sid, kind):
    a = db.get_analysis(conn, sid, kind)
    return a.payload if a is not None and a.status == "ok" else None


def load_views(conn) -> dict:
    views = {}
    for a in db.all_assets(conn):
        if a.status is not AssetStatus.OK:
            continue
        for s in db.shots_for(conn, a.asset_id):
            t = None
            if a.time.applied and a.time.corrected_utc is not None:
                t = a.time.corrected_utc + timedelta(seconds=float(Fraction(s.src_in) / s.rate))
            views[s.shot_id] = View(s, a, t, _payload(conn, s.shot_id, "technical"), _payload(conn, s.shot_id, "faces"),
                                    _payload(conn, s.shot_id, "speech"), _payload(conn, s.shot_id, "semantic"))
    return views


def candidate_pairs(views: dict, vectors: list, window_s: int = WINDOW_S, k: int = TOP_K) -> set:
    pairs = set()

    def add(x, y):
        if x != y:
            pairs.add(tuple(sorted((x, y))))

    by_asset: dict = {}
    for v in views.values():
        by_asset.setdefault(v.asset.asset_id, []).append(v)
    for vs in by_asset.values():
        vs.sort(key=lambda v: v.shot.index)
        for x, y in zip(vs, vs[1:]):
            add(x.shot.shot_id, y.shot.shot_id)
    timed = sorted((v for v in views.values() if v.t is not None), key=lambda v: v.t)
    j = 0
    for i, v in enumerate(timed):
        while (v.t - timed[j].t).total_seconds() > window_s:
            j += 1
        for w in timed[j:i]:
            add(w.shot.shot_id, v.shot.shot_id)
    for provider, vecs in vectors:
        ids = [s for s in vecs if s in views]
        for s in ids:
            for _, o in sorted((provider.distance(vecs[s], vecs[o]), o) for o in ids if o != s)[:k]:
                add(s, o)
    return pairs


def _faces_any(v):
    return None if v.faces is None else any(f.count > 0 for f in v.faces.frames)


def visual_edge(x, y, va, vb, provider) -> ShotRelationship:
    d = provider.distance(va, vb)
    return ShotRelationship(a=x, b=y, kind="visual_similarity", score=_clamp(1 - d), directional=False,
                            evidence={"distance": round(d, 4)}, method=provider.id, version=provider.version)


def subject_edge(a: View, b: View) -> ShotRelationship | None:
    fa, fb = _faces_any(a), _faces_any(b)
    jac = None
    if a.sem is not None and b.sem is not None:
        sa, sb = {s.lower() for s in a.sem.subjects}, {s.lower() for s in b.sem.subjects}
        jac = len(sa & sb) / len(sa | sb) if sa | sb else None
    if jac is None and (fa is None or fb is None or not (fa or fb)):
        return None
    # faces only count when at least one side has any: two faceless shots "agreeing" is not subject continuity
    face_match = None if fa is None or fb is None or not (fa or fb) else float(fa == fb)
    if jac is not None and face_match is not None:
        score = 0.7 * jac + 0.3 * face_match
    elif jac is not None:
        score = jac
    else:
        score = 0.3 * face_match
    x, y = sorted((a.shot.shot_id, b.shot.shot_id))
    return ShotRelationship(a=x, b=y, kind="subject_continuity", score=_clamp(score), directional=False,
                            evidence={"jaccard": None if jac is None else round(jac, 3), "faces_a": fa, "faces_b": fb},
                            method="l2_subjects_faces", version=VERSION)


def motion_edge(a: View, b: View) -> ShotRelationship | None:
    if a.tech is None or b.tech is None or not a.tech.motion or not b.tech.motion:
        return None
    va = np.mean([[m.dx, m.dy] for m in a.tech.motion[-2:]], axis=0)
    vb = np.mean([[m.dx, m.dy] for m in b.tech.motion[:2]], axis=0)
    ma, mb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if ma < 0.3 and mb < 0.3:
        score = 0.9                                    # both static: compatible
    else:
        cos = float(va @ vb) / (ma * mb + 1e-9)
        agree = 1 - abs(ma - mb) / (ma + mb + 1e-9)
        score = 0.7 * (cos + 1) / 2 + 0.3 * agree
    return ShotRelationship(a=a.shot.shot_id, b=b.shot.shot_id, kind="motion_compat", score=_clamp(score),
                            directional=True, evidence={"tail_mag": round(ma, 3), "head_mag": round(mb, 3)},
                            method="flow_tail_head", version=VERSION)


def chrono_edge(a: View, b: View) -> ShotRelationship | None:
    same_next = a.asset.asset_id == b.asset.asset_id and b.shot.index == a.shot.index + 1
    timed = None
    if a.t is not None and b.t is not None:
        gap = (b.t - (a.t + timedelta(seconds=float(a.shot.seconds())))).total_seconds()
        if gap >= -1 or same_next:
            timed = math.exp(-max(gap, 0.0) / WINDOW_S)
    if same_next:
        score = max(0.95, timed or 0.0)
        gap = 0.0 if timed is None else gap
    else:
        if timed is None:
            return None                                # untimed, or b starts before a ends: not a forward continuation
        score = timed
    return ShotRelationship(a=a.shot.shot_id, b=b.shot.shot_id, kind="chrono_continuity", score=_clamp(score),
                            directional=True, evidence={"gap_s": round(gap, 1), "same_asset_next": same_next},
                            method="corrected_time", version=VERSION)


def emotional_edge(a: View, b: View) -> ShotRelationship | None:
    if a.sem is None or b.sem is None or a.sem.emotional_beat is None or b.sem.emotional_beat is None:
        return None
    (va, aa), (vb, ab) = BEATS[a.sem.emotional_beat], BEATS[b.sem.emotional_beat]
    smooth = 1 - math.hypot(va - vb, aa - ab) / _MAX_BEAT_DIST
    score = smooth * (1.0 if ab >= aa - 0.25 else 0.8)
    return ShotRelationship(a=a.shot.shot_id, b=b.shot.shot_id, kind="emotional_progression", score=_clamp(score),
                            directional=True, evidence={"from": a.sem.emotional_beat, "to": b.sem.emotional_beat},
                            method="beat_valence_arousal", version=VERSION)


def _speech_near(v: View, t: float, before: bool) -> bool:
    if v.speech is None:
        return False
    for g in v.speech.segments:
        if before and g.end > t - 1.0 and g.start < t:
            return True
        if not before and g.start < t + 1.0 and g.end > t:
            return True
    return False


def transition_edge(a: View, b: View, pair_edges: list) -> ShotRelationship:
    x, y = a.shot.shot_id, b.shot.shot_id
    vis = next((e.score for e in pair_edges if e.kind == "visual_similarity"
                and (e.method, e.version) == PRIMARY_VISUAL), None)
    mot = next((e.score for e in pair_edges if e.kind == "motion_compat" and e.a == x and e.b == y), None)
    chrono = next((e for e in pair_edges if e.kind == "chrono_continuity" and e.a == x and e.b == y), None)
    gap = chrono.evidence.get("gap_s") if chrono else None
    tail = _speech_near(a, float(Fraction(a.shot.src_out) / a.shot.rate), before=True)
    head = _speech_near(b, float(Fraction(b.shot.src_in) / b.shot.rate), before=False)
    if vis is not None and vis >= 0.8 and (mot or 0) >= 0.7:
        kind, score = "match_cut", 0.5 * vis + 0.5 * mot
    elif tail or head:
        kind, score = "j_l_cut", 0.7
    elif gap is not None and gap > 1800:
        kind, score = "dissolve", 0.6
    else:
        kind, score = "cut", 0.5 + 0.25 * (mot if mot is not None else 0.5)
    return ShotRelationship(a=x, b=y, kind="transition_suitability", score=_clamp(score), directional=True,
                            evidence={"transition": kind, "visual": vis, "motion": mot, "gap_s": gap,
                                      "speech_tail": tail, "speech_head": head},
                            method="rules", version=VERSION)


def build_graph(conn) -> dict:
    views = load_views(conn)
    vecs = [(p, db.embeddings(conn, p.id, p.version)) for p in embedding_providers()]
    pairs = candidate_pairs(views, vecs)
    edges = []
    for x, y in sorted(pairs):
        a, b = views[x], views[y]
        pair = [visual_edge(x, y, vv[x], vv[y], p) for p, vv in vecs if x in vv and y in vv]
        se = subject_edge(a, b)
        if se is not None:
            pair.append(se)
        for src, dst in ((a, b), (b, a)):
            for fn in (motion_edge, chrono_edge, emotional_edge):
                e = fn(src, dst)
                if e is not None:
                    pair.append(e)
        for src, dst in ((a, b), (b, a)):
            pair.append(transition_edge(src, dst, pair))
        edges.extend(pair)
    with db.tx(conn):
        conn.execute("DELETE FROM relationships")          # derived data: rebuilt whole, never merged
        for e in edges:
            db.put_relationship(conn, e)
    return {"pairs": len(pairs), **Counter(e.kind for e in edges)}


def other_end(rel, shot_id: str) -> str:
    return rel.b if rel.a == shot_id else rel.a


def neighbours(conn, shot_id: str, kind: str, k: int = 5) -> list:
    rels = [r for r in db.relationships(conn, shot_id=shot_id, kind=kind) if not r.directional or r.a == shot_id]
    return sorted(rels, key=lambda r: -r.score)[:k]


def path_score(conn, seq: list) -> dict:
    scores, missing = [], []
    for x, y in zip(seq, seq[1:]):
        e = next((r for r in db.relationships(conn, shot_id=x, kind="transition_suitability")
                  if r.a == x and r.b == y), None)
        if e is None:
            missing.append((x, y))
            scores.append(0.0)
        else:
            scores.append(e.score)
    return {"pairs": len(scores), "score": float(np.mean(scores)) if scores else 0.0, "missing": missing}
