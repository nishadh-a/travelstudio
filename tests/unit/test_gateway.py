import json
import math
import threading

import numpy as np
import pytest
from pydantic import BaseModel

from travelstudio.catalog import db
from travelstudio.core.config import InferenceConfig, Privacy
from travelstudio.inference.cache import InferenceCache
from travelstudio.inference.gateway import Gateway
from travelstudio.inference.payload import encode_jpeg
from travelstudio.inference.types import HttpRequest, HttpResponse, Payload, Task, Usage


class Echo(BaseModel):
    description: str


TASK = Task(id="echo", version="1", prompt="describe", response_model=Echo)


def pl(face="none", tag=0):
    return Payload(asset_id="sha256:" + "bb" * 32, shot_id=f"s{tag}", kind="frames", mime="image/jpeg",
                   parts=(encode_jpeg(np.full((64, 64, 3), tag, np.uint8)),), frame_refs=(tag,), face_status=face)


class FakeRemote:
    kind, id, model = "remote", "fake", "fake-1"

    def __init__(self, reply=None):
        self.reply = reply if reply is not None else {"description": "a street"}

    def build_request(self, task, payload):
        return HttpRequest(url="https://example.invalid", body=b"".join(payload.parts), headers={"k": "SECRET"})

    def parse(self, resp):
        return json.loads(resp.body), Usage(1000, 100)

    def estimate(self, task, payload):
        return Usage(1000, 100)

    def cost(self, usage):
        return 0.001


class Recording:
    def __init__(self, responses=None):
        self.requests, self.responses = [], list(responses or [])

    def send(self, request, timeout):
        self.requests.append(request)
        return self.responses.pop(0) if self.responses else HttpResponse(200, json.dumps({"description": "a street"}).encode())


class Failing:
    def send(self, request, timeout):
        raise AssertionError("network must not be called")


def gw(tmp_path, privacy, transport, provider=None, budget=5.0, sleeps=None):
    conn = db.connect(tmp_path / "c.db")
    return Gateway(conn, provider or FakeRemote(), privacy, budget, InferenceCache(tmp_path / "cache"), transport,
                   InferenceConfig(min_interval_s=0), sleep=(sleeps.append if sleeps is not None else lambda s: None))


def test_a15a_no_switches_no_network_audited(tmp_path):
    g = gw(tmp_path, Privacy(), Failing())
    r = g.infer(TASK, pl())
    assert r.status == "blocked_privacy"
    a = db.audits(g.conn)
    assert len(a) == 1 and a[0]["decision"] == "deny" and "cloud_vision" in a[0]["reason"]


@pytest.mark.parametrize("face", ["present", "uncertain"])
def test_a15bc_faces_blocked_no_network(tmp_path, face):
    g = gw(tmp_path, Privacy(cloud_vision=True), Failing())
    assert g.infer(TASK, pl(face)).status == "blocked_privacy"
    assert db.audits(g.conn)[0]["face_status"] == face


def test_a15d_face_free_allowed_then_cached(tmp_path):
    t = Recording()
    g = gw(tmp_path, Privacy(cloud_vision=True), t)
    r1, r2 = g.infer(TASK, pl()), g.infer(TASK, pl())
    assert r1.status == r2.status == "ok" and r1.data == {"description": "a street"}
    assert len(t.requests) == 1 and r2.run.cache_hit and g.cache_hits == 1
    assert abs(db.cost_total(g.conn) - 0.001) < 1e-12
    assert [a["decision"] for a in db.audits(g.conn)] == ["allow", "allow"]
    assert {(a["provider"], a["purpose"]) for a in db.audits(g.conn)} == {("fake", "echo@1")}


def test_budget_hard_stop(tmp_path):
    t = Recording()
    g = gw(tmp_path, Privacy(cloud_vision=True), t, budget=0.0015)
    assert g.infer(TASK, pl(tag=1)).status == "ok"
    r = g.infer(TASK, pl(tag=2))
    assert r.status == "blocked_budget" and len(t.requests) == 1


def test_retry_on_429_then_ok(tmp_path):
    sleeps = []
    t = Recording([HttpResponse(429, b"slow down")])
    g = gw(tmp_path, Privacy(cloud_vision=True), t, sleeps=sleeps)
    assert g.infer(TASK, pl()).status == "ok" and len(t.requests) == 2 and 1.0 in sleeps


def test_400_not_retried(tmp_path):
    t = Recording([HttpResponse(400, b"bad")])
    g = gw(tmp_path, Privacy(cloud_vision=True), t)
    r = g.infer(TASK, pl())
    assert r.status == "error" and "400" in r.reason and len(t.requests) == 1


def test_schema_violation_is_error_cost_kept_not_cached(tmp_path):
    t = Recording([HttpResponse(200, json.dumps({"wrong": 1}).encode())] * 2)
    g = gw(tmp_path, Privacy(cloud_vision=True), t)
    assert g.infer(TASK, pl()).status == "error"
    assert g.infer(TASK, pl()).status == "error" and len(t.requests) == 2
    assert abs(db.cost_total(g.conn) - 0.002) < 1e-12


def test_null_and_local_providers_never_touch_network_or_audit(tmp_path):
    class Null:
        kind, id, model = "null", "null", "none"

    class Local:
        kind, id, model = "local", "local", "heuristic@1"

        def run(self, task, payload, context):
            return {"description": "local"}

    g = gw(tmp_path, Privacy(), Failing(), provider=Null())
    assert g.infer(TASK, pl()).status == "unavailable"
    g2 = gw(tmp_path / "b", Privacy(), None, provider=Local())
    assert g2.infer(TASK, pl()).status == "ok" and g2.infer(TASK, pl()).run.cache_hit
    assert db.audits(g.conn) == [] and db.audits(g2.conn) == []


# ---- red-team hardening (fail-closed on kind, budget, cache integrity) ----

class Remote2(FakeRemote):
    def __init__(self, kind="remote", est=0.001, cost=0.001, parse_raises=False):
        super().__init__()
        self.kind, self._est, self._cost, self._pr = kind, est, cost, parse_raises

    def cost(self, usage):
        if usage.tokens_in == 1000 and self._est is not None and getattr(self, "_phase", "est") == "est":
            return self._est
        return self._cost

    def parse(self, resp):
        if self._pr:
            raise ValueError("boom")
        self._phase = "act"
        return json.loads(resp.body), Usage(1001, 100)


@pytest.mark.parametrize("kind", ["Remote", "REMOTE", "cloud", "", None])
def test_unknown_kind_fails_closed_no_network(tmp_path, kind):
    g = gw(tmp_path, Privacy(cloud_vision=True), Failing(), provider=Remote2(kind=kind))
    r = g.infer(TASK, pl())
    assert r.status == "error" and "unknown provider kind" in r.reason


@pytest.mark.parametrize("est", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_estimate_blocks_send(tmp_path, est):
    g = gw(tmp_path, Privacy(cloud_vision=True), Failing(), provider=Remote2(est=est))
    r = g.infer(TASK, pl())
    assert r.status == "error" and "invalid cost estimate" in r.reason


@pytest.mark.parametrize("bad", [float("nan"), -5.0, float("inf")])
def test_invalid_actual_cost_uses_estimate(tmp_path, bad):
    g = gw(tmp_path, Privacy(cloud_vision=True), Recording(), provider=Remote2(est=0.002, cost=bad))
    assert g.infer(TASK, pl()).status == "ok"
    total = db.cost_total(g.conn)
    assert math.isfinite(total) and abs(total - 0.002) < 1e-12


def test_parse_raises_after_200_records_estimate(tmp_path):
    g = gw(tmp_path, Privacy(cloud_vision=True), Recording(), provider=Remote2(est=0.003, parse_raises=True))
    assert g.infer(TASK, pl()).status == "error"
    assert abs(db.cost_total(g.conn) - 0.003) < 1e-12


def test_concurrent_calls_cannot_overspend(tmp_path):
    t = Recording()
    g = gw(tmp_path, Privacy(cloud_vision=True), t, budget=0.0015)
    out = []
    ths = [threading.Thread(target=lambda i=i: out.append(g.infer(TASK, pl(tag=i + 1)).status)) for i in range(5)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    assert len(t.requests) == 1 and out.count("ok") == 1 and out.count("blocked_budget") == 4


def _put(g, p, value):
    from travelstudio.inference.cache import cache_key
    k = cache_key(p.asset_id, p.payload_hash, TASK.ref, g.provider.id, g.provider.model, {})
    g.cache.put(k, value)


@pytest.mark.parametrize("poison", [{"data": {"wrong": 1}}, ["data"], {"nodata": 1}, {"data": "x"}])
def test_poisoned_cache_entry_is_a_miss(tmp_path, poison):
    t = Recording()
    g = gw(tmp_path, Privacy(cloud_vision=True), t)
    p = pl()
    _put(g, p, poison)
    r = g.infer(TASK, p)
    assert r.status == "ok" and r.data == {"description": "a street"} and len(t.requests) == 1
    assert not r.run.cache_hit and g.cache_hits == 0


def test_check_exception_is_audited_deny(tmp_path, monkeypatch):
    from travelstudio.inference import gateway as gmod

    def boom(privacy, payload):
        raise RuntimeError("x")

    monkeypatch.setattr(gmod, "check", boom)
    g = gw(tmp_path, Privacy(cloud_vision=True), Failing())
    r = g.infer(TASK, pl())
    a = db.audits(g.conn)
    assert r.status == "blocked_privacy" and len(a) == 1 and a[0]["decision"] == "deny" and a[0]["reason"] == "policy error"


def test_transport_value_error_is_error(tmp_path):
    class Refusing:
        def send(self, request, timeout):
            raise ValueError("non-https")

    g = gw(tmp_path, Privacy(cloud_vision=True), Refusing())
    r = g.infer(TASK, pl())
    assert r.status == "error" and "transport refused" in r.reason


def test_local_invalid_result_is_error(tmp_path):
    class Local:
        kind, id, model = "local", "local", "h@1"

        def run(self, task, payload, context):
            return {"wrong": 1}

    g = gw(tmp_path, Privacy(), None, provider=Local())
    r = g.infer(TASK, pl())
    assert r.status == "error" and "local provider returned invalid data" in r.reason


def test_reentrant_infer_refused_no_deadlock(tmp_path):
    inner = []

    class Local:
        kind, id, model = "local", "local", "h@1"

        def run(self, task, payload, context):
            inner.append(g.infer(TASK, payload))
            return {"description": "outer"}

    g = gw(tmp_path, Privacy(), None, provider=Local())
    out = []
    th = threading.Thread(target=lambda: out.append(g.infer(TASK, pl())), daemon=True)
    th.start()
    th.join(timeout=2)
    assert not th.is_alive() and out and out[0].status == "ok"
    assert inner[0].status == "error" and "re-entrant infer refused" in inner[0].reason


class Timeouts:
    """Raises TimeoutError for the first `n` sends, then answers 200."""

    def __init__(self, n, exc=TimeoutError):
        self.n, self.exc, self.sends = n, exc, 0

    def send(self, request, timeout):
        self.sends += 1
        if self.sends <= self.n:
            raise self.exc("timed out")
        return HttpResponse(200, json.dumps({"description": "a street"}).encode())


def _unconfirmed(conn):
    return conn.execute("SELECT COUNT(*), COALESCE(SUM(cost_usd),0) FROM cost_ledger "
                        "WHERE task LIKE '%:unconfirmed'").fetchone()


class Est2(FakeRemote):
    """Estimate costs 0.002, actual 0.001: distinguishes reserve rows from real usage."""

    def cost(self, usage):
        return 0.002 if usage.tokens_in == 2000 else 0.001

    def estimate(self, task, payload):
        return Usage(2000, 100)


@pytest.mark.parametrize("exc", [TimeoutError, OSError])
def test_ambiguous_send_failure_reserves_estimate_per_attempt(tmp_path, exc):
    # a timed-out request may still be processed and billed by the provider: each one is charged at the estimate
    g = gw(tmp_path, Privacy(cloud_vision=True), Timeouts(99, exc), provider=Est2())
    r = g.infer(TASK, pl())
    assert r.status == "error" and "transport" in r.reason
    n, total = _unconfirmed(g.conn)
    attempts = g.icfg.max_retries + 1
    assert n == attempts and total == pytest.approx(0.002 * attempts)
    assert db.cost_total(g.conn) == pytest.approx(0.002 * attempts)


def test_timeout_then_success_keeps_reserve_and_actual(tmp_path):
    g = gw(tmp_path, Privacy(cloud_vision=True), Timeouts(2), provider=Est2())
    r = g.infer(TASK, pl())
    assert r.status == "ok"
    n, total = _unconfirmed(g.conn)
    assert n == 2 and total == pytest.approx(0.004)
    assert db.cost_total(g.conn) == pytest.approx(0.004 + 0.001)


def test_retry_after_timeout_refused_when_reserve_would_breach_cap(tmp_path):
    # cap allows exactly two estimates: attempt 1 reserves 0.002, attempt 2 reserves 0.002, attempt 3 must not send
    t = Timeouts(99)
    g = gw(tmp_path, Privacy(cloud_vision=True), t, provider=Est2(), budget=0.0045)
    r = g.infer(TASK, pl())
    assert r.status == "blocked_budget" and t.sends == 2
    assert db.cost_total(g.conn) <= 0.0045


def test_http_5xx_and_429_not_reserved(tmp_path):
    t = Recording([HttpResponse(503, b""), HttpResponse(429, b"")])
    g = gw(tmp_path, Privacy(cloud_vision=True), t, provider=Est2())
    assert g.infer(TASK, pl()).status == "ok"
    assert _unconfirmed(g.conn)[0] == 0
