"""The single choke point for inference (spec §6). Order of operations for a remote provider:
UploadPolicy.check -> audit row -> cache -> budget (estimate + ledger <= cap) -> rate limit -> send with bounded retries
-> parse -> ledger -> schema validation -> cache.

Fail-closed rules:
- Provider kind is checked against the allowlist {"null", "local", "remote"} first; anything else returns an
  `error` ("unknown provider kind") with no send. Only "local" skips policy/audit (nothing leaves the machine);
  "null" returns `unavailable`. Every other path runs check() and writes an audit row.
- If check() raises, the decision is a deny with reason "policy error", and it is audited.
- The estimate must be finite and > 0 or the call is refused ("invalid cost estimate"). If parse()/cost() fails
  after a 200 (the call was billed), the ESTIMATE is written to the ledger; an invalid actual cost (NaN, inf,
  negative) is likewise replaced by the estimate.
- Cache entries are re-validated against the task's response model on every read; a malformed, poisoned or
  wrong-shaped entry is a miss.
- One non-reentrant lock serialises ALL infer calls (audit, cache, budget check, network, ledger), so concurrent
  callers cannot overspend. Network retries happen inside the lock, so a call can block others for up to about
  timeout_s * (max_retries + 1) + the backoff sleeps (min(30, 2**attempt) each). Acceptable for a single-user tool.
- On 401/403 the provider's optional `on_auth_error(resp)` hook runs before the retry decision (it drops a cached
  credential). A first 401 is retried once, immediately, with a rebuilt request; 403 and a second 401 are not.
- Re-entrant infer (a provider calling back into the same gateway on the same thread) is refused with an `error`
  ("re-entrant infer refused") instead of deadlocking.
- A send that ends in a transport timeout / OSError is AMBIGUOUS: the provider may have processed (and billed) it
  without the client seeing the reply. Each such attempt writes the ESTIMATE to the ledger under task
  "<task.ref>:unconfirmed", and a retry only goes out if ledger + estimate still fits the cap (else
  `blocked_budget`). HTTP 429/5xx replies are not reserved (no billable generation). Added 2025-03-20 after the
  full batch saw 7 shots x 4 timed-out attempts recorded at $0.
"""
from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone

from pydantic import ValidationError

from travelstudio.catalog import db
from travelstudio.core.models import ModelRun
from travelstudio.inference.cache import InferenceCache, cache_key
from travelstudio.inference.policy import POLICY_VERSION, Decision, check
from travelstudio.inference.types import Payload, Result, Task


_KINDS = frozenset({"null", "local", "remote"})


def _valid_cost(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


class _BudgetStop(Exception):
    pass


class Gateway:
    def __init__(self, conn, provider, privacy, budget_usd: float, cache: InferenceCache, transport, icfg,
                 sleep=time.sleep, clock=time.monotonic):
        self.conn, self.provider, self.privacy, self.budget = conn, provider, privacy, float(budget_usd)
        self.cache, self.transport, self.icfg, self.sleep, self.clock = cache, transport, icfg, sleep, clock
        self._last_send = None
        self.calls = self.cache_hits = 0
        self._owner = None
        self._lock = threading.Lock()   # serialises budget check -> send -> ledger -> cache (single-user tool)

    def _run(self, task: Task, payload: Payload, params: dict, **kw) -> ModelRun:
        return ModelRun(provider=self.provider.id, model=self.provider.model, prompt_id=task.id,
                        prompt_version=task.version, params=params, input_hashes=[payload.payload_hash],
                        created_at=datetime.now(timezone.utc), **kw)

    def infer(self, task: Task, payload: Payload, context: dict | None = None, params: dict | None = None) -> Result:
        me = threading.get_ident()
        if self._owner == me:           # same thread already inside infer: refuse rather than deadlock
            return Result("error", None, self._run(task, payload, dict(params or {})), "re-entrant infer refused")
        with self._lock:
            self._owner = me
            try:
                return self._infer(task, payload, context, params)
            finally:
                self._owner = None

    def _infer(self, task: Task, payload: Payload, context: dict | None, params: dict | None) -> Result:
        params, p = dict(params or {}), self.provider
        if p.kind not in _KINDS:        # fail closed: an unrecognised kind must never skip policy/audit
            return Result("error", None, self._run(task, payload, params), "unknown provider kind")
        if p.kind == "null":
            return Result("unavailable", None, self._run(task, payload, params), "provider null (offline)")
        rp = dict(params)               # ModelRun.params: the call params plus provenance; never the cache-key input
        if p.kind == "remote":
            pp = getattr(p, "provenance_params", None)
            rp.update({**(pp() if callable(pp) else {}), "prompt_ref": task.ref})
        if p.kind != "local":           # everything that is not provably local goes through policy + audit
            try:
                d = check(self.privacy, payload)
            except Exception:
                d = Decision(False, "policy error")
            db.add_audit(self.conn, payload.shot_id, payload.payload_hash, POLICY_VERSION,
                         "allow" if d.allowed else "deny", d.reason, payload.face_status, p.id, task.ref,
                         len(payload.parts), sum(len(x) for x in payload.parts))
            if not d.allowed:
                return Result("blocked_privacy", None, self._run(task, payload, rp), d.reason)
        key = cache_key(payload.asset_id, payload.payload_hash, task.ref, p.id, getattr(p, "cache_identity", p.model),
                        params)
        if p.kind == "remote":
            rp["cache_key"] = key
        hit = self.cache.get(key)
        if hit is not None and not self._valid_hit(task, hit):
            hit = None                  # poisoned / malformed entry is a miss
        if hit is not None:
            self.cache_hits += 1
            return Result("ok", hit["data"], self._run(task, payload, rp, cache_hit=True))
        if p.kind == "local":
            try:
                data = task.response_model.model_validate(p.run(task, payload, context or {})).model_dump(mode="json")
            except ValidationError:
                return Result("error", None, self._run(task, payload, rp), "local provider returned invalid data")
            self.cache.put(key, {"data": data, "usage": [0, 0]})
            return Result("ok", data, self._run(task, payload, rp))
        if self.transport is None:
            raise RuntimeError("remote provider configured without a transport")
        try:
            est_cost = p.cost(p.estimate(task, payload))
        except Exception:
            est_cost = None
        if not _valid_cost(est_cost) or est_cost <= 0:
            return Result("error", None, self._run(task, payload, rp), "invalid cost estimate")
        est_cost = float(est_cost)
        spent = db.cost_total(self.conn)
        if spent + est_cost > self.budget:
            return Result("blocked_budget", None, self._run(task, payload, rp),
                          f"budget cap: spent ${spent:.4f} + estimate ${est_cost:.4f} > ${self.budget:.2f}")
        t0 = self.clock()
        def reserve() -> bool:          # ambiguous attempt: charge the estimate, then say whether a retry fits the cap
            db.add_cost(self.conn, p.id, p.model, f"{task.ref}:unconfirmed", payload.shot_id, 0, 0, est_cost)
            return db.cost_total(self.conn) + est_cost <= self.budget
        try:
            resp, err = self._send(p.build_request(task, payload), lambda: p.build_request(task, payload), reserve)
        except _BudgetStop:
            return Result("blocked_budget", None, self._run(task, payload, rp, latency_s=self.clock() - t0),
                          f"budget cap: retry after unconfirmed attempt would exceed ${self.budget:.2f}")
        latency = self.clock() - t0
        if resp is None or resp.status != 200:
            return Result("error", None, self._run(task, payload, rp, latency_s=latency), err)
        try:
            raw, usage = p.parse(resp)
            cost = p.cost(usage)
            tin, tout = usage.tokens_in, usage.tokens_out
        except Exception as exc:  # malformed provider response: it was still billed, so charge the estimate
            db.add_cost(self.conn, p.id, p.model, task.ref, payload.shot_id, 0, 0, est_cost)
            return Result("error", None, self._run(task, payload, rp, latency_s=latency, cost_usd=est_cost),
                          f"unparseable response: {type(exc).__name__}")
        if not _valid_cost(cost):
            cost = est_cost
        db.add_cost(self.conn, p.id, p.model, task.ref, payload.shot_id, tin, tout, cost)
        self.calls += 1
        run = self._run(task, payload, rp, tokens_in=usage.tokens_in, tokens_out=usage.tokens_out, cost_usd=cost,
                        latency_s=latency)
        try:
            data = task.response_model.model_validate(raw).model_dump(mode="json")
        except ValidationError as exc:
            return Result("error", None, run, f"schema validation failed ({exc.error_count()} errors)")
        self.cache.put(key, {"data": data, "usage": [usage.tokens_in, usage.tokens_out]})
        return Result("ok", data, run)

    @staticmethod
    def _valid_hit(task: Task, hit) -> bool:
        if not isinstance(hit, dict) or "data" not in hit:
            return False
        try:
            task.response_model.model_validate(hit["data"])
        except ValidationError:
            return False
        return True

    def _send(self, request, rebuild=None, on_ambiguous=None):
        last, auth_retry_left = None, rebuild is not None
        attempt = 0
        while True:
            if self._last_send is not None:
                wait = self.icfg.min_interval_s - (self.clock() - self._last_send)
                if wait > 0:
                    self.sleep(wait)
            self._last_send = self.clock()
            try:
                resp = self.transport.send(request, self.icfg.timeout_s)
            except ValueError:                       # e.g. non-https URL refused by the transport: never retried
                return None, "transport refused"
            except (OSError, TimeoutError) as exc:   # URLError is an OSError
                last = f"transport {type(exc).__name__}"
                if on_ambiguous is not None:
                    fits = on_ambiguous()            # may have been billed: reserve the estimate
                    if not fits and attempt < self.icfg.max_retries:
                        raise _BudgetStop()
            else:
                if resp.status == 200:
                    return resp, None
                last = f"http {resp.status}"
                if resp.status in (401, 403):
                    hook = getattr(self.provider, "on_auth_error", None)
                    if hook is not None:
                        try:
                            hook(resp)              # e.g. drop a cached credential
                        except Exception:
                            pass
                        if resp.status == 401 and auth_retry_left:
                            auth_retry_left = False   # exactly one immediate retry with a rebuilt (fresh) request
                            try:
                                request = rebuild()
                            except Exception:
                                return resp, last
                            continue
                if resp.status != 429 and resp.status < 500:
                    return resp, last
            if attempt >= self.icfg.max_retries:
                return None, last
            self.sleep(min(30.0, 2.0 ** attempt))
            attempt += 1
