"""T26a: semantic@2 prompt (expressions, gestures, interactions, visibility), schema, migration and provenance."""
import json
from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from travelstudio.analysis.semantic import to_analysis
from travelstudio.catalog import db
from travelstudio.core.config import InferenceConfig, Privacy
from travelstudio.core.models import SCHEMA_VERSIONS, Analysis, ModelRun, SemanticPayload, Shot, make_shot_id
from travelstudio.inference.cache import InferenceCache, cache_key
from travelstudio.inference.gateway import Gateway
from travelstudio.inference.payload import encode_jpeg
from travelstudio.inference.providers.local import LocalHeuristicProvider
from travelstudio.inference.providers.vertex import VertexAIProvider
from travelstudio.inference.tasks import PROMPT_V1, PROMPT_V2, SEMANTIC_TASK, SemanticResponse
from travelstudio.inference.types import HttpResponse, Payload, Result, Task

AID = "sha256:" + "ee" * 32


def pl(face="present"):
    img = encode_jpeg(np.zeros((32, 32, 3), np.uint8))
    return Payload(asset_id=AID, shot_id="s", kind="frames", mime="image/jpeg", parts=(img, img),
                   frame_refs=(10, 40), face_status=face)


BASE = {"description": "d", "narrative_relevance": 0.5, "confidence": 0.5, "evidence_frames": [10],
        "expression_visibility": "clear"}


def resp(**kw):
    return SemanticResponse.model_validate({**BASE, **kw})


# ---------- prompt ----------

def test_v2_ref_and_v1_rules_kept():
    assert SEMANTIC_TASK.version == "2" and SEMANTIC_TASK.ref == "semantic@2" and SEMANTIC_TASK.prompt == PROMPT_V2
    p = PROMPT_V2
    for rule in ("Never identify", "Never write a person's name", "Do not infer ethnicity, religion, health",
                 "location_candidate only when visible evidence", "evidence_frames",
                 "only numbers you were given", "lower it; never invent"):
        assert rule in p, rule
    assert PROMPT_V1 != PROMPT_V2


def test_v2_prompt_new_guidance():
    p = PROMPT_V2
    for s in ("expressions", "child smiling", "adult laughing", "gestures", "waving", "pointing", "clapping",
              "hugging", "holding hands", "selfie", "interactions", "two children talking",
              "adult holding a child's hand", "expression_visibility", '"clear"', '"partial"', '"unknown"',
              '"no_faces"', "too small, occluded or unclear", "emotional_reactions", "cheering at fireworks"):
        assert s in p, s
    assert "family trip" not in p.lower() and "a personal trip" in p
    assert "arms raised" in p and "cheering crowd" in p and "never facial" in p


def test_v2_top_level_rule_covers_every_field():
    p = PROMPT_V2
    head, fields = p.split("\nFields:\n", 1)          # the global rules precede every per-field rule
    assert "EVERY field (description, subjects, expressions, gestures, interactions, emotional_reactions)" in head
    for s in ("NEVER relationship labels (mother, son, wife", "family member", "NEVER identities or names",
              "NEVER hidden or inner emotions"):
        assert s in head, s
    assert "NEVER" not in fields                          # not buried under a single field any more


# ---------- response schema ----------

@pytest.mark.parametrize("field,cap", [("gestures", 8), ("interactions", 8), ("emotional_reactions", 8),
                                       ("expressions", 10), ("subjects", 10), ("actions", 10)])
def test_lists_are_bounded(field, cap):
    assert resp(**{field: ["x" * 80] * cap})
    with pytest.raises(ValidationError):
        resp(**{field: ["x" * 81]})
    with pytest.raises(ValidationError):
        resp(**{field: ["x"] * (cap + 1)})


def test_visibility_literal_and_required():
    with pytest.raises(ValidationError):
        resp(expression_visibility="blurry")
    with pytest.raises(ValidationError):
        SemanticResponse.model_validate({k: v for k, v in BASE.items() if k != "expression_visibility"})


@pytest.mark.parametrize("vis", ["unknown", "no_faces"])
def test_unclear_faces_with_expressions_is_schema_valid(vis):    # lenient: the paid answer is never rejected
    assert resp(expression_visibility=vis, expressions=["child smiling"]).expressions == ["child smiling"]


@pytest.mark.parametrize("vis", ["clear", "partial"])
def test_clear_or_partial_allows_expressions(vis):
    assert resp(expression_visibility=vis, expressions=["adult laughing"]).expressions == ["adult laughing"]


def test_schema_sent_to_model_lists_new_fields():
    from travelstudio.inference.providers.gemini import inline_schema
    s = inline_schema(SemanticResponse)
    for f in ("gestures", "interactions", "emotional_reactions", "expression_visibility"):
        assert f in s["properties"]
    assert "expression_visibility" in s["required"]


# ---------- local heuristic ----------

@pytest.mark.parametrize("face,vis", [("none", "no_faces"), ("present", "unknown"), ("uncertain", "unknown")])
def test_local_provider_v2_never_invents(face, vis):
    out = SemanticResponse.model_validate(LocalHeuristicProvider().run(SEMANTIC_TASK, pl(face), {}))
    assert out.expression_visibility == vis
    assert out.expressions == out.gestures == out.interactions == out.emotional_reactions == []


# ---------- models: payload fields + migration ----------

def test_payload_defaults_and_versions():
    sp = SemanticPayload()
    assert sp.gestures == sp.interactions == sp.emotional_reactions == [] and sp.expression_visibility is None
    assert SCHEMA_VERSIONS["SemanticPayload"] == "1.1.0" and SCHEMA_VERSIONS["Analysis"] == "1.3.0"


def _old_row():
    return {"schema_version": "1.0.0", "analysis_id": "x|semantic", "shot_id": "x", "asset_id": AID, "level": "L2",
            "kind": "semantic", "status": "ok", "confidence": 0.4, "recipe_version": "semantic@1",
            "provenance": {"schema_version": "1.0.0", "provider": "vertex_ai", "model": "m",
                           "created_at": "2025-03-20T00:00:00+00:00"},
            "evidence": [{"schema_version": "1.0.0", "frame": 10, "t": 0.33}],
            "payload": {"schema_version": "1.0.0", "kind": "semantic", "description": "d",
                        "expressions": ["smiling"], "evidence_frames": [10], "flags": []}}


def test_old_analysis_row_with_semantic_payload_migrates():
    row = _old_row()
    a = Analysis.model_validate_json(json.dumps(row))
    assert a.schema_version == "1.3.0" and a.payload.schema_version == "1.1.0"
    assert a.payload.expressions == ["smiling"] and a.payload.gestures == [] and a.payload.interactions == []
    assert a.payload.emotional_reactions == [] and a.payload.expression_visibility is None
    assert row["schema_version"] == "1.0.0"          # caller's row untouched


def test_old_non_semantic_and_blocked_rows_migrate():
    row = _old_row()
    row.update(status="blocked_privacy", reason="faces", payload=None)
    assert Analysis.model_validate(row).schema_version == "1.3.0"
    tech = {"schema_version": "1.0.0", "analysis_id": "x|technical", "shot_id": "x", "asset_id": AID, "level": "L0",
            "kind": "technical", "status": "ok", "confidence": 1.0, "recipe_version": "t@1",
            "provenance": _old_row()["provenance"],
            "payload": {"schema_version": SCHEMA_VERSIONS["TechnicalPayload"], "kind": "technical",
                        "sample_frames": [10], "has_audio": False}}
    a = Analysis.model_validate(tech)
    assert a.schema_version == "1.3.0" and a.payload.kind == "technical"


def test_old_row_roundtrips_through_db(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    row = _old_row()
    conn.execute("INSERT INTO analyses(analysis_id, shot_id, asset_id, level, kind, status, data) "
                 "VALUES (?,?,?,?,?,?,?)", ("x|semantic", "x", AID, "L2", "semantic", "ok", json.dumps(row)))
    a = db.get_analysis(conn, "x", "semantic")
    assert a.schema_version == "1.3.0" and a.payload.gestures == []


# ---------- to_analysis ----------

def test_to_analysis_maps_new_fields():
    s = Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=60, rate="30",
             boundary_method="whole_clip", recipe_version="shots@1")
    p = Payload(asset_id=AID, shot_id=s.shot_id, kind="frames", mime="image/jpeg", parts=(), frame_refs=(10, 20),
                face_status="present")
    data = resp(expressions=["child smiling"], gestures=["waving"], interactions=["two children talking"],
                emotional_reactions=["cheering at fireworks"], expression_visibility="partial").model_dump(mode="json")
    run = ModelRun(provider="x", model="y", created_at=datetime.now(timezone.utc))
    an = to_analysis(s, p, Result("ok", data, run))
    sp = an.payload
    assert an.recipe_version == "semantic@2"
    assert sp.expressions == ["child smiling"] and sp.gestures == ["waving"]
    assert sp.interactions == ["two children talking"] and sp.emotional_reactions == ["cheering at fireworks"]
    assert sp.expression_visibility == "partial"


def _shot_payload():
    s = Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=60, rate="30",
             boundary_method="whole_clip", recipe_version="shots@1")
    p = Payload(asset_id=AID, shot_id=s.shot_id, kind="frames", mime="image/jpeg", parts=(), frame_refs=(10, 20),
                face_status="present")
    return s, p


@pytest.mark.parametrize("vis", ["unknown", "no_faces"])
def test_to_analysis_drops_expressions_when_faces_unclear(vis):
    s, p = _shot_payload()
    data = resp(expressions=["child smiling"], gestures=["waving"], emotional_reactions=["arms raised"],
                expression_visibility=vis).model_dump(mode="json")
    run = ModelRun(provider="x", model="y", created_at=datetime.now(timezone.utc))
    an = to_analysis(s, p, Result("ok", data, run))
    assert an.status == "ok" and an.confidence == 0.5                 # paid result kept
    assert an.payload.expressions == [] and an.payload.flags == ["expressions_dropped_unclear_faces"]
    assert an.payload.gestures == ["waving"] and an.payload.emotional_reactions == ["arms raised"]
    assert an.payload.expression_visibility == vis


@pytest.mark.parametrize("vis", ["unknown", "no_faces"])
def test_to_analysis_no_flag_when_nothing_to_drop(vis):
    s, p = _shot_payload()
    run = ModelRun(provider="x", model="y", created_at=datetime.now(timezone.utc))
    an = to_analysis(s, p, Result("ok", resp(expression_visibility=vis).model_dump(mode="json"), run))
    assert an.payload.flags == []


def test_default_max_output_tokens_has_headroom():
    assert InferenceConfig().max_output_tokens == 1600


# ---------- provenance + cache keys ----------

def _reply(obj):
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}
    return HttpResponse(200, json.dumps(body).encode())


class _T:
    def __init__(self):
        self.requests = []

    def send(self, request, timeout):
        self.requests.append(request)
        return _reply(BASE)


def vprov(**kw):
    base = dict(model="gemini-3.8-flash", project="p", location="global", price_in=0.75, price_out=3.75,
                token_fn=lambda: "TOKEN")
    return VertexAIProvider(**{**base, **kw})


def _gw(tmp_path, provider, transport):
    return Gateway(db.connect(tmp_path / "c.db"), provider, Privacy(cloud_vision=True), 5.0,
                   InferenceCache(tmp_path / "cache"), transport, InferenceConfig(min_interval_s=0),
                   sleep=lambda s: None)


def test_vertex_provenance_params():
    assert vprov(location="us-central1", media_resolution="LOW", thinking_level="MEDIUM").provenance_params() == \
        {"location": "us-central1", "media_resolution": "LOW", "thinking_level": "MEDIUM"}


def test_gateway_records_provenance_cache_key_and_prompt_ref(tmp_path):
    g = _gw(tmp_path, vprov(location="us-central1"), _T())
    r = g.infer(SEMANTIC_TASK, pl("none"))
    assert r.status == "ok"
    p = r.run.params
    assert p["location"] == "us-central1" and p["media_resolution"] == "MEDIUM" and p["thinking_level"] == "LOW"
    assert p["prompt_ref"] == "semantic@2" and r.run.prompt_version == "2"
    want = cache_key(AID, pl("none").payload_hash, "semantic@2", "vertex_ai", vprov().cache_identity, {})
    assert p["cache_key"] == want
    assert r.run.input_hashes == [pl("none").payload_hash] and r.run.tokens_in == 10 and r.run.cost_usd > 0
    hit = g.infer(SEMANTIC_TASK, pl("none"))
    assert hit.run.cache_hit and hit.run.params["cache_key"] == want      # provenance params never enter the key


def test_gemini_api_provider_without_provenance_params(tmp_path):
    from travelstudio.inference.providers.gemini import GeminiProvider
    g = _gw(tmp_path, GeminiProvider(model="g", price_in=1, price_out=1, key_fn=lambda: "K"), _T())
    p = g.infer(SEMANTIC_TASK, pl("none")).run.params
    assert "location" not in p and p["prompt_ref"] == "semantic@2" and len(p["cache_key"]) == 64


def test_prompt_revision_invalidates_only_semantic(tmp_path):
    t = _T()
    g = _gw(tmp_path, vprov(), t)
    v1 = Task(id="semantic", version="1", prompt=PROMPT_V1, response_model=SemanticResponse)
    a, b = g.infer(v1, pl("none")), g.infer(SEMANTIC_TASK, pl("none"))
    assert a.run.params["cache_key"] != b.run.params["cache_key"] and not b.run.cache_hit and len(t.requests) == 2
    assert g.infer(v1, pl("none")).run.cache_hit and g.infer(SEMANTIC_TASK, pl("none")).run.cache_hit and len(t.requests) == 2


def test_non_semantic_stages_do_not_use_the_gateway():
    import pathlib

    import travelstudio.analysis as pkg
    users = sorted(f.name for f in pathlib.Path(pkg.__file__).parent.glob("*.py")
                   if "inference.gateway" in f.read_text() or "Gateway(" in f.read_text())
    assert users == ["semantic.py"]
