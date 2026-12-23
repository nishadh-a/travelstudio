"""T25d pilot tooling: stratified selection, per-call metrics, the cost-variance stop, the pilot page and the
provider-bound dry-run estimate. No network: providers and transports are fakes."""
import base64
import json
import re
from types import SimpleNamespace

import pytest

from travelstudio.analysis.pipeline import analyze
from travelstudio.analysis.semantic import pilot_select
from travelstudio.core.project import ProjectPaths, load_config, save_config
from travelstudio.inference.providers.gemini import GenerateContentBase
from travelstudio.inference.tasks import SEMANTIC_TASK
from travelstudio.inference.types import HttpResponse, Usage
from tests.unit.test_analyze_pipeline import fake_whisper, ingested  # noqa: F401  (fixture re-export)
from tests.unit.test_semantic import Failing, set_inference

pytestmark = pytest.mark.usefixtures("fake_whisper")


# ---------- pilot_select ----------

def _todo():
    items = []
    devices = ["dji", "iphone", "canon"]
    for i in range(30):
        a = SimpleNamespace(asset_id=f"a{i:02d}", device=SimpleNamespace(value=devices[i % 3] if i < 24 else "dji"))
        s = SimpleNamespace(shot_id=f"s{i:02d}", index=0)
        sal = SimpleNamespace(action_reaction=(i == 27), candidate_frames=[1, 2, 3])
        items.append((a, s, sal))
    faces = {f"s{i:02d}": ("present" if i % 5 == 0 else "uncertain" if i % 5 == 1 else "none") for i in range(30)}
    speech = {"s22"}
    return items, faces, speech


def test_pilot_select_deterministic_diverse_and_spread():
    todo, faces, speech = _todo()
    kw = dict(face_of=lambda s: faces[s.shot_id], speech_of=lambda s: s.shot_id in speech)
    a, b = pilot_select(todo, 10, **kw), pilot_select(list(todo), 10, **kw)
    ids = [s.shot_id for _, s, _ in a]
    assert ids == [s.shot_id for _, s, _ in b] and len(ids) == len(set(ids)) == 10
    assert ids == sorted(ids)                                                   # returned in time order
    assert {x.device.value for x, _, _ in a} == {"dji", "iphone", "canon"}
    assert {faces[i] for i in ids} == {"present", "uncertain", "none"}
    assert "s22" in ids and "s27" in ids                                        # speech + action_reaction
    pos = sorted(int(i[1:]) for i in ids)
    assert pos[0] <= 5 and pos[-1] >= 24                                        # spread across the trip


def test_pilot_select_small_todo_and_limit_zero():
    todo, faces, _ = _todo()
    assert pilot_select(todo[:4], 10, face_of=lambda s: faces[s.shot_id]) == todo[:4]
    assert pilot_select(todo, 0) == []


# ---------- fake remote provider ----------

class FakeProvider(GenerateContentBase):
    """Remote-kind fake: estimate = 100 in / 100 out; the 'actual' usage is `factor` x that."""
    id = "fake_remote"

    def __init__(self, model, factor, description="ok"):
        self.model, self.factor, self.description = model, factor, description
        self.price_in = self.price_out = 10.0          # $1e-5 per token
        self.max_output_tokens, self.extra = 100, {}
        self.sent = []

    def build_request(self, task, payload):
        self.sent.append(payload)
        from travelstudio.inference.types import HttpRequest
        return HttpRequest(url="https://fake.invalid/x", body=self._body(task, payload), headers={})

    def estimate(self, task, payload):
        return Usage(100, 100)


class FakeTransport:
    def __init__(self, provider):
        self.provider, self.requests = provider, []

    def send(self, request, timeout):
        self.requests.append(request)
        p = self.provider.sent[-1]
        data = {"description": self.provider.description, "location_candidate": "<b>Paris</b>",
                "location_evidence": None, "subjects": ["an adult & a child"], "actions": [], "expressions": [],
                "emotional_beat": "joyful", "narrative_relevance": 0.7, "composition": "wide",
                "confidence": 0.8, "evidence_frames": [p.frame_refs[0]], "expression_visibility": "unknown"}
        n = round(100 * self.provider.factor)
        body = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(data)}]}}],
                "usageMetadata": {"promptTokenCount": n, "candidatesTokenCount": n}}
        return HttpResponse(200, json.dumps(body).encode())


def _remote_run(tmp_path, media, monkeypatch, factor, description="ok", limit=10):
    root = ingested(tmp_path, media)
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.privacy.cloud_vision = cfg.privacy.cloud_faces = True
    save_config(paths.config, cfg)
    prov = FakeProvider(f"fake-{tmp_path.name}", factor, description)      # unique model: no shared-cache hits
    monkeypatch.setattr("travelstudio.analysis.semantic.build_provider", lambda icfg, tools=None: prov)
    tr = FakeTransport(prov)
    rep = analyze(root, l2="pilot", pilot_limit=limit, transport=tr)
    return root, rep.l2, prov, tr


def test_variance_stop_after_first_call(tmp_path, media, monkeypatch):
    root, l2, prov, tr = _remote_run(tmp_path, media, monkeypatch, factor=2.0)
    assert l2["shots"] >= 2                                                     # there was more to do
    assert l2["stopped"] == "cost_variance" and len(tr.requests) == 1 and len(l2["call_metrics"]) == 1
    m = l2["call_metrics"][0]
    assert m["status"] == "ok" and not m["cache_hit"] and m["cost"] > 1.5 * m["estimate_cost"]


def test_pilot_metrics_totals_add_up(tmp_path, media, monkeypatch):
    root, l2, prov, tr = _remote_run(tmp_path, media, monkeypatch, factor=1.0)
    cm, tot = l2["call_metrics"], l2["totals"]
    assert l2["stopped"] is None and len(cm) == l2["shots"] == len(tr.requests) >= 2
    keys = {"shot_id", "status", "cache_hit", "tokens_in", "tokens_out", "cost", "estimate_cost", "latency_s",
            "reason"}
    assert all(set(m) == keys for m in cm)
    assert tot["calls"] == len(cm) and tot["tokens_in"] == sum(m["tokens_in"] for m in cm)
    assert tot["tokens_out"] == sum(m["tokens_out"] for m in cm)
    assert tot["cost_usd"] == pytest.approx(sum(m["cost"] for m in cm))
    assert tot["estimate_cost_usd"] == pytest.approx(sum(m["estimate_cost"] for m in cm))
    assert tot["cache_hits"] == sum(m["cache_hit"] for m in cm) == 0
    saved = json.loads((ProjectPaths(root).manifests / "l2_pilot.json").read_text())
    assert saved["totals"] == tot and saved["call_metrics"] == cm


def test_pilot_page_escaped_and_jpegs_are_the_sent_bytes(tmp_path, media, monkeypatch):
    evil = "<script>alert(1)</script>"
    root, l2, prov, tr = _remote_run(tmp_path, media, monkeypatch, factor=1.0, description=evil)
    reviews = ProjectPaths(root).reviews
    page = (reviews / "l2_pilot.html").read_text(encoding="utf-8")
    assert evil not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<b>Paris</b>" not in page and "&lt;b&gt;Paris&lt;/b&gt;" in page
    assert "an adult &amp; a child" in page
    for field in ("description", "location_candidate", "location_evidence", "subjects", "actions", "expressions",
                  "gestures", "interactions", "emotional_reactions", "expression_visibility",
                  "emotional_beat", "narrative_relevance", "composition", "evidence_frames", "flags"):
        assert f">{field}<" in page
    assert "confidence" in page and "status" in page
    srcs = re.findall(r'<img src="(l2_pilot/[^"]+)"', page)
    sent = []
    for req in tr.requests:
        parts = json.loads(req.body)["contents"][0]["parts"]
        sent += [base64.b64decode(p["inline_data"]["data"]) for p in parts if "inline_data" in p]
    assert srcs and sorted((reviews / s).read_bytes() for s in srcs) == sorted(sent)
    for p in prov.sent:                                   # labelled with frame numbers; cited frame outlined
        assert f"frame {p.frame_refs[0]}" in page
    assert page.count('class="ev"') == len(prov.sent)


# ---------- dry-run estimate uses the provider's bound ----------

def test_dry_run_uses_vertex_bound_without_fetching_a_token(tmp_path, media, monkeypatch):
    def no_token(*a, **k):
        raise AssertionError("token must not be fetched in a dry run")
    monkeypatch.setattr("travelstudio.inference.providers.vertex.adc_token", no_token)
    monkeypatch.setattr("travelstudio.inference.providers.vertex.VertexAIProvider._token", no_token)
    root = ingested(tmp_path, media)
    set_inference(root, provider="vertex_ai", model="gemini-test", gcp_project="demo-project-01",
                  media_resolution="MEDIUM", max_output_tokens=1200, price_input_per_mtok=0.75,
                  price_output_per_mtok=3.75)
    est = analyze(root, l2="dry-run", transport=Failing()).l2
    assert est["estimator"] == "provider:vertex_ai" and est["tokens_per_image"] == 560
    per = est["per_shot"]
    assert len(per) == est["shots"] > 0 and sum(p["images"] for p in per) == est["images"]
    from travelstudio.inference.providers.vertex import VertexAIProvider
    from travelstudio.inference.types import Payload
    ref = VertexAIProvider(model="gemini-test", project="demo-project-01", location="global", price_in=0.75,
                           price_out=3.75, media_resolution="MEDIUM", max_output_tokens=1200, token_fn=no_token)
    for p in per:                      # exactly the provider's own bound for that many images
        n = p["images"]
        stub = Payload(asset_id="a", shot_id=p["shot_id"], kind="frames", mime="image/jpeg", parts=(b"",) * n,
                       frame_refs=tuple(p["frames"]), face_status="none")
        assert (p["tokens_in"], p["tokens_out"]) == tuple(vars(ref.estimate(SEMANTIC_TASK, stub)).values())
        assert p["tokens_in"] >= len(SEMANTIC_TASK.prompt.encode()) // 2 + n * 560 and p["tokens_out"] == 1200
        assert p["cost_usd"] == pytest.approx(p["tokens_in"] * 0.75e-6 + 1200 * 3.75e-6, abs=1e-6)
    assert est["tokens_in"] == sum(p["tokens_in"] for p in per) and est["tokens_out"] == 1200 * len(per)
    assert est["cost_usd"] == pytest.approx(sum(p["cost_usd"] for p in per), abs=1e-4)
    saved = json.loads((ProjectPaths(root).manifests / "l2_estimate.json").read_text())
    assert saved["per_shot"] == per and saved["estimator"] == "provider:vertex_ai"


def test_dry_run_null_falls_back_to_formula_with_per_shot_bounds(tmp_path, media):
    root = ingested(tmp_path, media)
    est = analyze(root, l2="dry-run").l2
    cfg = load_config(ProjectPaths(root).config).inference
    assert est["estimator"] == "formula" and est["cost_usd"] is None
    for p in est["per_shot"]:
        assert p["tokens_in"] == cfg.prompt_overhead_tokens + p["images"] * cfg.tokens_per_image
        assert p["tokens_out"] == 2 * cfg.expected_output_tokens and p["cost_usd"] is None
    assert est["tokens_in"] == sum(p["tokens_in"] for p in est["per_shot"])
