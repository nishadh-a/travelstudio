import base64
import json
import subprocess

import numpy as np
import pytest

from travelstudio.inference.payload import encode_jpeg
from travelstudio.inference.providers import gemini
from travelstudio.inference.providers.gemini import GeminiProvider, inline_schema
from travelstudio.inference.tasks import SEMANTIC_TASK, SemanticResponse
from travelstudio.inference.types import HttpResponse, Payload, Usage


def prov(**kw):
    return GeminiProvider(model="gemini-test", price_in=0.3, price_out=2.5, extra={"seed": 7},
                          key_fn=lambda: "SECRET-KEY", **kw)


def pl():
    img = encode_jpeg(np.zeros((32, 32, 3), np.uint8))
    return Payload(asset_id="sha256:" + "dd" * 32, shot_id="s", kind="frames", mime="image/jpeg", parts=(img, img),
                   frame_refs=(10, 40), face_status="none")


def test_build_request_shape_and_key_handling():
    req = prov().build_request(SEMANTIC_TASK, pl())
    assert "models/gemini-test:generateContent" in req.url and req.headers["x-goog-api-key"] == "SECRET-KEY"
    assert "SECRET-KEY" not in repr(req) and b"SECRET-KEY" not in req.body
    body = json.loads(req.body)
    parts = body["contents"][0]["parts"]
    assert parts[0]["text"] == SEMANTIC_TASK.prompt and parts[1] == {"text": "Frame 10:"}
    assert base64.b64decode(parts[2]["inline_data"]["data"]) == pl().parts[0]
    gc = body["generationConfig"]
    assert gc["responseMimeType"] == "application/json" and gc["seed"] == 7
    assert "$defs" not in json.dumps(gc["responseJsonSchema"]) and "title" not in gc["responseJsonSchema"]


def test_parse_text_and_usage_excluding_thought_parts():
    reply = {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True},
                                                   {"text": json.dumps({"description": "x", "narrative_relevance": 0.5,
                                                                        "confidence": 0.7, "evidence_frames": [10],
                                                                        "expression_visibility": "no_faces"})}]}}],
             "usageMetadata": {"promptTokenCount": 1290, "candidatesTokenCount": 210, "thoughtsTokenCount": 40}}
    data, usage = prov().parse(HttpResponse(200, json.dumps(reply).encode()))
    assert SemanticResponse.model_validate(data).evidence_frames == [10]
    assert usage == Usage(1290, 250)


def test_parse_refuses_empty_candidates():
    with pytest.raises(ValueError, match="no candidates"):
        prov().parse(HttpResponse(200, json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode()))


def test_cost_and_estimate():
    p = prov()
    assert abs(p.cost(Usage(1_000_000, 1_000_000)) - 2.8) < 1e-9
    text = len(SEMANTIC_TASK.prompt.encode()) + len(json.dumps(inline_schema(SemanticResponse)).encode())
    assert p.estimate(SEMANTIC_TASK, pl()) == Usage(text + len(b"Frame 10:Frame 40:") + 64 + 2 * 258, 700)


def test_keychain_key(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="k123\n", stderr=""))
    assert gemini.keychain_key() == "k123"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 44, stdout="", stderr="nope"))
    with pytest.raises(RuntimeError, match="Keychain"):
        gemini.keychain_key()


def test_inline_schema_resolves_refs():
    s = inline_schema(SemanticResponse)
    assert s["type"] == "object" and "emotional_beat" in s["properties"]


def test_provider_is_remote_and_has_no_transport():
    p = prov()
    assert p.kind == "remote"
    assert not any(hasattr(p, n) for n in ("send", "transport", "post", "request"))


def test_max_output_tokens_in_body_and_estimate_upper_bound():
    p = prov(max_output_tokens=500)
    gc = json.loads(p.build_request(SEMANTIC_TASK, pl()).body)["generationConfig"]
    assert gc["maxOutputTokens"] == 500
    assert p.estimate(SEMANTIC_TASK, pl()).tokens_out == 500
    assert prov().estimate(SEMANTIC_TASK, pl()).tokens_out == 2 * 350


@pytest.mark.parametrize("key", ["responseMimeType", "responseJsonSchema", "maxOutputTokens", "candidateCount",
                                 "thinkingConfig", "safetySettings"])
def test_extra_outside_allowlist_is_config_error(key):
    from travelstudio.inference.registry import ConfigError
    with pytest.raises(ConfigError, match=key):
        GeminiProvider(model="m", price_in=1, price_out=1, key_fn=lambda: "K", extra={key: 1})


def test_extra_allowlist_passes_and_candidate_count_forced():
    p = GeminiProvider(model="m", price_in=1, price_out=1, key_fn=lambda: "K",
                       extra={"temperature": 0.9, "topP": 0.5, "topK": 4, "seed": 1})
    gc = json.loads(p.build_request(SEMANTIC_TASK, pl()).body)["generationConfig"]
    assert (gc["temperature"], gc["topP"], gc["topK"], gc["seed"]) == (0.9, 0.5, 4, 1)
    assert gc["candidateCount"] == 1 and gc["maxOutputTokens"] == 700 and gc["responseMimeType"] == "application/json"


def test_parse_missing_candidates_token_count_raises():
    with pytest.raises(ValueError, match="usage metadata missing"):
        prov().parse(_reply(usage={"promptTokenCount": 10}))


def test_cache_identity_includes_output_cap():
    assert prov(max_output_tokens=500).cache_identity == "gemini-test|500"


def _reply(text='{"a": 1}', usage=None, finish=None):
    cand = {"content": {"parts": [{"text": text}]}}
    if finish:
        cand["finishReason"] = finish
    r = {"candidates": [cand]}
    if usage is not None:
        r["usageMetadata"] = usage
    return HttpResponse(200, json.dumps(r).encode())


def test_parse_missing_usage_raises():
    with pytest.raises(ValueError, match="usage metadata missing"):
        prov().parse(_reply())
    with pytest.raises(ValueError, match="usage metadata missing"):
        prov().parse(_reply(usage={}))
    with pytest.raises(ValueError, match="usage metadata missing"):
        prov().parse(_reply(usage={"candidatesTokenCount": 5}))


def test_parse_bad_finish_reason_and_empty_text():
    u = {"promptTokenCount": 1, "candidatesTokenCount": 1}
    with pytest.raises(ValueError, match="finish reason SAFETY"):
        prov().parse(_reply(usage=u, finish="SAFETY"))
    with pytest.raises(ValueError):
        prov().parse(_reply(text="", usage=u))
    data, usage = prov().parse(_reply(usage=u, finish="STOP"))
    assert data == {"a": 1} and usage == Usage(1, 1)


def test_keychain_missing_binary_and_timeout(monkeypatch):
    def boom(exc):
        def f(*a, **k):
            raise exc
        return f
    for exc in (FileNotFoundError("security"), subprocess.TimeoutExpired("security", 10)):
        monkeypatch.setattr(subprocess, "run", boom(exc))
        with pytest.raises(RuntimeError, match="Keychain"):
            gemini.keychain_key()


def test_inline_schema_keeps_field_named_title():
    from pydantic import BaseModel

    class M(BaseModel):
        title: str
        note: str = "x"

    s = inline_schema(M)
    assert "title" in s["properties"] and "title" not in s and s["required"] == ["title"]
    assert "default" not in s["properties"]["note"]


def test_key_fn_resolved_at_call_time(monkeypatch):
    monkeypatch.setattr(gemini, "keychain_key", lambda: "FAKE-LATE")
    p = GeminiProvider(model="m", price_in=1, price_out=1)
    assert p.build_request(SEMANTIC_TASK, pl()).headers["x-goog-api-key"] == "FAKE-LATE"
