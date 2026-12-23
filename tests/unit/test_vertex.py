import base64
import json
import subprocess

import numpy as np
import pytest

from travelstudio.catalog import db
from travelstudio.core.config import InferenceConfig, Privacy, Tools
from travelstudio.inference.cache import InferenceCache
from travelstudio.inference.gateway import Gateway
from travelstudio.inference.payload import encode_jpeg
from travelstudio.inference.providers import vertex
from travelstudio.inference.providers.vertex import VertexAIProvider
from travelstudio.inference.registry import ConfigError, build_provider
from travelstudio.inference.tasks import SEMANTIC_TASK
from travelstudio.inference.types import HttpResponse, Payload, Usage

TOKEN = "ya29.SECRET-TOKEN"


def prov(**kw):
    base = dict(model="gemini-3.8-flash", project="demo-project-01", location="global", price_in=0.75,
                price_out=3.75, token_fn=lambda: TOKEN)
    return VertexAIProvider(**{**base, **kw})


def pl(n=2):
    img = encode_jpeg(np.zeros((32, 32, 3), np.uint8))
    return Payload(asset_id="sha256:" + "ee" * 32, shot_id="s", kind="frames", mime="image/jpeg",
                   parts=(img,) * n, frame_refs=tuple(range(10, 10 + 30 * n, 30)), face_status="none")


def test_identity():
    p = prov()
    assert (p.kind, p.id, p.model) == ("remote", "vertex_ai", "gemini-3.8-flash")
    assert not any(hasattr(p, n) for n in ("send", "transport", "post", "request"))


def test_global_url_and_headers():
    req = prov().build_request(SEMANTIC_TASK, pl())
    assert req.url == ("https://aiplatform.googleapis.com/v1/projects/demo-project-01/locations/global/"
                       "publishers/google/models/gemini-3.8-flash:generateContent")
    assert req.headers == {"Authorization": f"Bearer {TOKEN}", "x-goog-user-project": "demo-project-01",
                           "content-type": "application/json"}


def test_regional_url():
    req = prov(location="us-central1").build_request(SEMANTIC_TASK, pl())
    assert req.url == ("https://us-central1-aiplatform.googleapis.com/v1/projects/demo-project-01/locations/"
                       "us-central1/publishers/google/models/gemini-3.8-flash:generateContent")


def test_body_matches_gemini_shape_with_vertex_keys():
    req = prov(media_resolution="HIGH", thinking_level="MEDIUM", max_output_tokens=900,
               extra={"seed": 3}).build_request(SEMANTIC_TASK, pl())
    body = json.loads(req.body)
    parts = body["contents"][0]["parts"]
    assert parts[0]["text"] == SEMANTIC_TASK.prompt and parts[1] == {"text": "Frame 10:"} and parts[3] == {"text": "Frame 40:"}
    assert base64.b64decode(parts[2]["inline_data"]["data"]) == pl().parts[0]
    gc = body["generationConfig"]
    assert gc["temperature"] == 0.2 and gc["seed"] == 3 and gc["responseMimeType"] == "application/json"
    assert gc["maxOutputTokens"] == 900 and gc["responseJsonSchema"]["type"] == "object"
    assert gc["mediaResolution"] == "MEDIA_RESOLUTION_HIGH" and gc["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}


@pytest.mark.parametrize("key", ["responseMimeType", "responseJsonSchema", "maxOutputTokens", "mediaResolution",
                                 "thinkingConfig", "candidateCount", "responseModalities"])
def test_extra_outside_allowlist_is_config_error(key):
    with pytest.raises(ConfigError, match=key):
        prov(extra={key: 1})


def test_allowed_extra_and_protected_keys():
    gc = json.loads(prov(extra={"temperature": 0.9, "seed": 2}).build_request(SEMANTIC_TASK, pl()).body)["generationConfig"]
    assert gc["temperature"] == 0.9 and gc["seed"] == 2 and gc["candidateCount"] == 1
    assert gc["maxOutputTokens"] == 1200 and gc["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"
    assert gc["thinkingConfig"] == {"thinkingLevel": "LOW"}


def test_registry_rejects_disallowed_extra():
    with pytest.raises(ConfigError, match="safetySettings"):
        build_provider(_icfg(generation_extra={"safetySettings": []}))


def test_token_never_in_body_or_repr():
    p = prov()
    req = p.build_request(SEMANTIC_TASK, pl())
    assert TOKEN.encode() not in req.body and TOKEN not in repr(req)
    assert TOKEN not in repr(p) and TOKEN not in str(p)


def test_token_cached_5_minutes_with_fake_clock():
    now, calls = [1000.0], []

    def fn():
        calls.append(1)
        return f"tok{len(calls)}"

    p = prov(token_fn=fn, clock=lambda: now[0])
    auth = lambda: p.build_request(SEMANTIC_TASK, pl()).headers["Authorization"]
    assert auth() == "Bearer tok1"
    now[0] += 5 * 60 - 1
    assert auth() == "Bearer tok1" and len(calls) == 1
    now[0] += 2
    assert auth() == "Bearer tok2" and len(calls) == 2
    p.invalidate_token()
    assert auth() == "Bearer tok3"
    p.on_auth_error(HttpResponse(401, b"expired"))
    assert auth() == "Bearer tok4" and len(calls) == 4


def test_token_fn_resolved_at_call_time(monkeypatch):
    p = VertexAIProvider(model="m", project="proj-123", location="global", price_in=1, price_out=1)
    monkeypatch.setattr(vertex, "adc_token", lambda *a, **k: "LATE-TOKEN")
    assert p.build_request(SEMANTIC_TASK, pl()).headers["Authorization"] == "Bearer LATE-TOKEN"


def test_adc_token_runs_gcloud(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return subprocess.CompletedProcess(cmd, 0, stdout=TOKEN + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert vertex.adc_token("/opt/gcloud") == TOKEN
    assert seen["cmd"] == ["/opt/gcloud", "auth", "application-default", "print-access-token"]
    assert seen["kw"]["timeout"] == 20 and seen["kw"]["capture_output"] is True


@pytest.mark.parametrize("outcome", ["rc", "empty", "missing", "timeout", "other_exc", "bad_chars", "multi_line"])
def test_adc_token_failure_is_fixed_message_without_stderr(monkeypatch, outcome):
    def run(cmd, **kw):
        if outcome == "missing":
            raise FileNotFoundError("gcloud")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(cmd, 20)
        if outcome == "other_exc":
            raise UnicodeDecodeError("utf-8", b"secret-ish", 0, 1, "secret-ish")
        out = {"bad_chars": "tok en\x00", "multi_line": "WARNING: secret-ish\nya29.tok"}.get(outcome, "")
        return subprocess.CompletedProcess(cmd, 1 if outcome == "rc" else 0, stdout=out,
                                           stderr="ERROR: secret-ish detail")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError) as ei:
        vertex.adc_token("/opt/gcloud")
    assert str(ei.value) == "Vertex ADC token unavailable" and ei.value.__cause__ is None
    assert "secret-ish" not in str(ei.value)


def test_resolve_gcloud_order(monkeypatch, tmp_path):
    assert vertex.resolve_gcloud("/custom/gcloud") == "/custom/gcloud"
    monkeypatch.setattr(vertex.shutil, "which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)
    assert vertex.resolve_gcloud("") == "/usr/bin/gcloud"
    monkeypatch.setattr(vertex.shutil, "which", lambda name: None)
    monkeypatch.setattr(vertex.Path, "home", classmethod(lambda cls: tmp_path))
    assert vertex.resolve_gcloud("") == str(tmp_path / "Downloads/google-cloud-sdk/bin/gcloud")


def _reply(text, usage, finish="STOP"):
    cand = {"content": {"parts": [{"text": "plan", "thought": True}, {"text": text}]}}
    if finish:
        cand["finishReason"] = finish
    r = {"candidates": [cand]}
    if usage is not None:
        r["usageMetadata"] = usage
    return HttpResponse(200, json.dumps(r).encode())


def test_parse_counts_thoughts_as_output():
    data, usage = prov().parse(_reply('{"a": 1}', {"promptTokenCount": 1300, "candidatesTokenCount": 200,
                                                     "thoughtsTokenCount": 90}))
    assert data == {"a": 1} and usage == Usage(1300, 290)


def test_parse_strictness():
    u = {"promptTokenCount": 1, "candidatesTokenCount": 1}
    with pytest.raises(ValueError, match="usage metadata missing"):
        prov().parse(_reply('{"a": 1}', {"promptTokenCount": 1, "thoughtsTokenCount": 3}))
    with pytest.raises(ValueError, match="usage metadata missing"):
        prov().parse(_reply('{"a": 1}', None))
    with pytest.raises(ValueError, match="finish reason MAX_TOKENS"):
        prov().parse(_reply('{"a": 1}', u, finish="MAX_TOKENS"))
    with pytest.raises(ValueError, match="empty"):
        prov().parse(_reply("  ", u))
    with pytest.raises(ValueError, match="no candidates"):
        prov().parse(HttpResponse(200, b"{}"))


def _text_bytes(payload):
    from travelstudio.inference.providers.gemini import inline_schema
    labels = sum(len(f"Frame {n}:".encode()) for n in payload.frame_refs)
    return len(SEMANTIC_TASK.prompt.encode()) + len(json.dumps(inline_schema(SEMANTIC_TASK.response_model)).encode()) + labels


def test_estimate_is_upper_bound_and_cost():
    p = prov()
    for n in (1, 3, 8):
        assert p.estimate(SEMANTIC_TASK, pl(n)) == Usage(_text_bytes(pl(n)) + 64 + n * 560, 1200)
    assert prov(media_resolution="LOW").estimate(SEMANTIC_TASK, pl(1)).tokens_in == _text_bytes(pl(1)) + 64 + 280
    assert prov(media_resolution="HIGH").estimate(SEMANTIC_TASK, pl(1)).tokens_in == _text_bytes(pl(1)) + 64 + 1120
    assert abs(p.cost(Usage(1_000_000, 1_000_000)) - 4.5) < 1e-9


@pytest.mark.parametrize("factory", ["vertex", "gemini"])
def test_estimate_beats_generous_mock_token_count(factory):
    import re

    from travelstudio.inference.providers.gemini import GeminiProvider, inline_schema
    p = prov() if factory == "vertex" else GeminiProvider(model="g", price_in=1, price_out=1, key_fn=lambda: "K")
    payload = pl(8)
    body = json.loads(p.build_request(SEMANTIC_TASK, payload).body)
    text = "".join(x.get("text", "") for x in body["contents"][0]["parts"])
    text += json.dumps(body["generationConfig"]["responseJsonSchema"])
    # Generous mock tokeniser: every word piece and punctuation mark is 2 tokens, every char at least 1 overall.
    mock = max(2 * len(re.findall(r"\w+|[^\w\s]", text)), len(text)) + 8 * p.tokens_per_image
    assert p.estimate(SEMANTIC_TASK, payload).tokens_in >= mock
    assert json.dumps(inline_schema(SEMANTIC_TASK.response_model)) == json.dumps(body["generationConfig"]["responseJsonSchema"])


def test_cache_identity():
    assert prov(media_resolution="HIGH", thinking_level="MEDIUM", max_output_tokens=900).cache_identity == \
        "gemini-3.8-flash|HIGH|MEDIUM|900"


def _icfg(**kw):
    base = dict(provider="vertex_ai", model="gemini-3.8-flash", gcp_project="demo-project-01",
                price_input_per_mtok=0.75, price_output_per_mtok=3.75)
    return InferenceConfig(**{**base, **kw})


def test_registry_builds_vertex_from_config():
    p = build_provider(_icfg(media_resolution="LOW", thinking_level="HIGH", max_output_tokens=800,
                             generation_extra={"seed": 1}), Tools(gcloud="/opt/g"))
    assert isinstance(p, VertexAIProvider) and p.id == "vertex_ai"
    assert (p.project, p.location, p.tokens_per_image, p.max_output_tokens) == ("demo-project-01", "global", 280, 800)
    assert (p.media_resolution, p.thinking_level, p.extra, p.gcloud) == ("LOW", "HIGH", {"seed": 1}, "/opt/g")
    assert build_provider(_icfg()).gcloud == ""          # tools optional: resolved at call time


@pytest.mark.parametrize("missing", ["model", "gcp_project", "price_input_per_mtok", "price_output_per_mtok"])
def test_registry_vertex_requires_fields(missing):
    with pytest.raises(ConfigError, match=missing.split("_per")[0]):
        build_provider(_icfg(**{missing: None}))


def test_gateway_run_privacy_on_sends_metadata_free_jpegs_and_records_cost(tmp_path):
    reply = {"description": "a street at night", "narrative_relevance": 0.6, "confidence": 0.7, "evidence_frames": [10],
             "expression_visibility": "no_faces"}

    class Recording:
        def __init__(self):
            self.requests = []

        def send(self, request, timeout):
            self.requests.append(request)
            return _reply(json.dumps(reply), {"promptTokenCount": 1500, "candidatesTokenCount": 120,
                                              "thoughtsTokenCount": 30})

    conn, t, p = db.connect(tmp_path / "c.db"), Recording(), prov()
    g = Gateway(conn, p, Privacy(cloud_vision=True), 5.0, InferenceCache(tmp_path / "cache"), t,
                InferenceConfig(min_interval_s=0), sleep=lambda s: None)
    r = g.infer(SEMANTIC_TASK, pl())
    assert r.status == "ok" and r.data["evidence_frames"] == [10] and r.run.provider == "vertex_ai"
    assert len(t.requests) == 1
    sent = [base64.b64decode(x["inline_data"]["data"])
            for x in json.loads(t.requests[0].body)["contents"][0]["parts"] if "inline_data" in x]
    assert sent == list(pl().parts)
    for jpg in sent:
        assert jpg[:2] == b"\xff\xd8" and b"Exif" not in jpg and b"\xff\xe1" not in jpg
    expected = p.cost(Usage(1500, 150))
    assert abs(db.cost_total(conn) - expected) < 1e-12 and r.run.cost_usd == pytest.approx(expected)
    assert r.run.tokens_in == 1500 and r.run.tokens_out == 150


def test_run_l2_passes_tools_to_registry(monkeypatch):
    from types import SimpleNamespace

    from travelstudio.analysis import semantic
    seen = {}

    class Stop(Exception):
        pass

    def fake(icfg, tools=None):
        seen["tools"] = tools
        raise Stop

    monkeypatch.setattr(semantic, "build_provider", fake)
    cfg = SimpleNamespace(inference=_icfg(), tools=Tools(gcloud="/opt/g"))
    with pytest.raises(Stop):
        semantic.run_l2(None, cfg, "dry-run")
    assert seen["tools"].gcloud == "/opt/g"


def _gw(tmp_path, provider, transport, retries=3):
    return Gateway(db.connect(tmp_path / "c.db"), provider, Privacy(cloud_vision=True), 5.0,
                   InferenceCache(tmp_path / "cache"), transport, InferenceConfig(min_interval_s=0, max_retries=retries),
                   sleep=lambda s: None)


_OK = {"description": "d", "narrative_relevance": 0.5, "confidence": 0.5, "evidence_frames": [10],
       "expression_visibility": "no_faces"}


class _Seq:
    def __init__(self, statuses):
        self.statuses, self.requests = list(statuses), []

    def send(self, request, timeout):
        self.requests.append(request)
        st = self.statuses.pop(0)
        if st == 200:
            return _reply(json.dumps(_OK), {"promptTokenCount": 10, "candidatesTokenCount": 5})
        return HttpResponse(st, b"auth problem")


@pytest.mark.parametrize("retries", [0, 3])
def test_gateway_401_invalidates_and_retries_once_with_fresh_token(tmp_path, retries):
    toks = iter(["tokA", "tokB", "tokC"])
    t = _Seq([401, 200])
    r = _gw(tmp_path, prov(token_fn=lambda: next(toks)), t, retries).infer(SEMANTIC_TASK, pl())
    assert r.status == "ok"
    assert [q.headers["Authorization"] for q in t.requests] == ["Bearer tokA", "Bearer tokB"]


def test_gateway_second_401_is_not_retried_again(tmp_path):
    toks = iter(["tokA", "tokB", "tokC"])
    t = _Seq([401, 401, 200])
    r = _gw(tmp_path, prov(token_fn=lambda: next(toks)), t).infer(SEMANTIC_TASK, pl())
    assert r.status == "error" and r.reason == "http 401" and len(t.requests) == 2


def test_gateway_403_invalidates_without_retry(tmp_path):
    calls = []
    p = prov(token_fn=lambda: calls.append(1) or f"tok{len(calls)}")
    t = _Seq([403])
    g = _gw(tmp_path, p, t)
    assert g.infer(SEMANTIC_TASK, pl()).reason == "http 403" and len(t.requests) == 1
    p.build_request(SEMANTIC_TASK, pl())
    assert len(calls) == 2      # cached token was dropped


def test_gateway_cache_key_uses_cache_identity(tmp_path):
    t = _Seq([200, 200])
    g = _gw(tmp_path, prov(), t)
    assert g.infer(SEMANTIC_TASK, pl()).status == "ok"
    g.provider = prov(media_resolution="HIGH")
    r = g.infer(SEMANTIC_TASK, pl())
    assert r.status == "ok" and not r.run.cache_hit and len(t.requests) == 2
