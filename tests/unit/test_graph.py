from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from travelstudio.analysis.embeddings import register, unregister
from travelstudio.catalog import db
from travelstudio.core.models import (Analysis, AssetKind, FaceFrame, FacesPayload, MediaAsset, ModelRun, MotionSample,
                                      SemanticPayload, Shot, SpeechPayload, SpeechSegment, TechnicalPayload, TimeInfo,
                                      make_shot_id)
from travelstudio.graph.relationships import build_graph, neighbours, path_score

T0 = datetime(2025, 3, 15, 4, 0, tzinfo=timezone.utc)
RUN = ModelRun(provider="local", model="t", created_at=T0)
KINDS = {"visual_similarity", "motion_compat", "subject_continuity", "chrono_continuity", "emotional_progression",
         "transition_suitability"}


def add_asset(conn, n, when):
    aid = "sha256:" + f"{n:016x}" + "0" * 48          # shot ids use the first 16 hex chars
    t = TimeInfo(original_local=datetime(2025, 3, 15, 12), corrected_utc=when, applied=when is not None)
    db.upsert_asset(conn, MediaAsset(asset_id=aid, paths=[f"/x/{n}.mp4"], size=1, kind=AssetKind.VIDEO, format="mp4",
                                     rate="30", frame_count=300, duration=10.0, time=t))
    return aid


def add_shot(conn, aid, idx, a, b, beat, subjects, faces, dx, speech_at=None):
    s = Shot(shot_id=make_shot_id(aid, a), asset_id=aid, index=idx, src_in=a, src_out=b, rate="30",
             boundary_method="scdet", recipe_version="shots@1")
    db.replace_shots(conn, aid, db.shots_for(conn, aid) + [s])
    frames = list(range(a, b, 15))
    tech = TechnicalPayload(sample_frames=frames, has_audio=True, motion_mean=abs(dx),
                            motion=[MotionSample(frame=f, dx=dx, dy=0, mag=abs(dx)) for f in frames])
    fp = FacesPayload(detector="x", low=0.5, high=0.8,
                      frames=[FaceFrame(frame=f, checked=True, max_score=0.9 if faces else 0.1, count=int(faces))
                              for f in frames])
    segs = [SpeechSegment(start=speech_at, end=speech_at + 1, text="hi", avg_logprob=-0.2, no_speech_prob=0.1)] \
        if speech_at is not None else []
    sem = SemanticPayload(description="d", subjects=subjects, emotional_beat=beat, evidence_frames=frames[:1])
    for kind, level, p in (("technical", "L0", tech), ("faces", "L1", fp),
                           ("speech", "L1", SpeechPayload(model="m", segments=segs, speech_ratio=0.3 if segs else 0)),
                           ("semantic", "L2", sem)):
        db.put_analysis(conn, Analysis(analysis_id=f"{s.shot_id}|{kind}", shot_id=s.shot_id, asset_id=aid, level=level,
                                       kind=kind, payload=p, confidence=1.0, provenance=RUN, recipe_version="t@1"))
    db.put_embedding(conn, s.shot_id, "hist_phash", "1",
                     np.concatenate([np.full(128, 1 / 128, np.float32), np.zeros(64, np.float32)]))
    return s.shot_id


@pytest.fixture
def graph_db(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    a1 = add_asset(conn, 1, T0)
    a2 = add_asset(conn, 2, T0 + timedelta(seconds=120))
    a3 = add_asset(conn, 3, None)                                  # unplaced
    ids = {
        "a1s0": add_shot(conn, a1, 0, 0, 150, "calm", ["street", "adult"], True, 2.0),
        "a1s1": add_shot(conn, a1, 1, 150, 300, "joyful", ["street", "child"], True, 2.2, speech_at=5.2),
        "a2s0": add_shot(conn, a2, 0, 0, 300, "joyful", ["child"], False, -1.0),
        "a3s0": add_shot(conn, a3, 0, 0, 300, "tense", ["temple"], False, 0.0),
    }
    return conn, ids


def test_a6_all_six_kinds_with_method_and_version(graph_db):
    conn, ids = graph_db
    counts = build_graph(conn)
    edges = db.relationships(conn)
    assert {e.kind for e in edges} == KINDS and counts["pairs"] > 0
    assert all(e.method and e.version for e in edges)


def test_chrono_only_for_placed_or_same_asset(graph_db):
    conn, ids = graph_db
    build_graph(conn)
    chrono = db.relationships(conn, kind="chrono_continuity")
    assert all(ids["a3s0"] not in (e.a, e.b) for e in chrono)
    assert any(e.a == ids["a1s0"] and e.b == ids["a1s1"] and e.score >= 0.95 for e in chrono)


def test_neighbours_sorted_and_path_score_reports_missing(graph_db):
    conn, ids = graph_db
    build_graph(conn)
    nb = neighbours(conn, ids["a1s0"], "transition_suitability", k=5)
    assert nb and all(e.a == ids["a1s0"] for e in nb)
    assert [e.score for e in nb] == sorted((e.score for e in nb), reverse=True)
    ps = path_score(conn, [ids["a1s0"], ids["a1s1"], ids["a3s0"]])
    assert ps["pairs"] == 2 and 0 <= ps["score"] <= 1
    assert (ids["a1s1"], ids["a3s0"]) in ps["missing"] or ps["missing"] == []


class Dummy:
    id, version, dim, modality = "dummy", "1", 3, "image"

    def embed(self, images):
        return np.zeros((len(images), 3), np.float32)

    def distance(self, a, b):
        return float(np.linalg.norm(a - b))


def test_a19_second_provider_adds_edges_without_schema_change(graph_db):
    conn, ids = graph_db
    schema_before = conn.execute("SELECT sql FROM sqlite_master WHERE name='relationships'").fetchone()[0]
    for sid in ids.values():
        db.put_embedding(conn, sid, "dummy", "1", np.zeros(3, np.float32))
    register(Dummy())
    try:
        build_graph(conn)
    finally:
        unregister(Dummy())
    methods = {e.method for e in db.relationships(conn, kind="visual_similarity")}
    assert {"hist_phash", "dummy"} <= methods
    assert conn.execute("SELECT sql FROM sqlite_master WHERE name='relationships'").fetchone()[0] == schema_before


def test_match_cut_ignores_non_primary_provider(graph_db):
    conn, ids = graph_db
    # make the primary (hist_phash) look dissimilar for a1s0 -> a1s1, the non-primary provider says identical
    db.put_embedding(conn, ids["a1s1"], "hist_phash", "1", np.concatenate([np.zeros(128, np.float32),
                                                                         np.full(64, 1 / 64, np.float32)]))
    for sid in ids.values():
        db.put_embedding(conn, sid, "dummy", "1", np.zeros(3, np.float32))
    register(Dummy())
    try:
        build_graph(conn)
    finally:
        unregister(Dummy())
    ts = [e for e in db.relationships(conn, kind="transition_suitability") if e.a == ids["a1s0"] and e.b == ids["a1s1"]]
    vis = [e for e in db.relationships(conn, kind="visual_similarity") if {e.a, e.b} == {ids["a1s0"], ids["a1s1"]}]
    assert any(e.method == "dummy" and e.score == 1.0 for e in vis)            # stored (A19) ...
    assert ts and ts[0].evidence["visual"] is not None and ts[0].evidence["visual"] < 0.8
    assert ts[0].evidence["transition"] != "match_cut"                          # ... but does not drive match_cut


def test_subject_edge_faceless_pair_gets_no_face_credit(graph_db):
    from travelstudio.graph.relationships import load_views, subject_edge
    conn, ids = graph_db
    views = load_views(conn)
    e = subject_edge(views[ids["a2s0"]], views[ids["a3s0"]])        # both faceless, disjoint subjects
    assert e is not None and e.score == 0.0 and e.evidence["jaccard"] == 0.0


def test_other_end():
    from travelstudio.core.models import ShotRelationship
    from travelstudio.graph.relationships import other_end
    r = ShotRelationship(a="x", b="y", kind="visual_similarity", score=0.5, directional=False, method="m", version="1")
    assert other_end(r, "x") == "y" and other_end(r, "y") == "x"


def test_cli_graph_help_runs_as_module():
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-m", "travelstudio.cli.main", "graph", "--help"], capture_output=True,
                       text=True)
    assert p.returncode == 0 and "--project" in p.stdout
