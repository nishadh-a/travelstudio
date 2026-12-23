"""Gemini over REST (stdlib only). Builds and parses requests; never sends (the gateway owns the Transport).
Model id and prices are pinned in project.yaml; nothing here assumes current pricing."""
from __future__ import annotations

import base64
import json
import subprocess

from travelstudio.inference.types import HttpRequest, Usage

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def keychain_key(service: str = "gemini") -> str:
    msg = f"no '{service}' API key found in the macOS Keychain"   # fixed text: never include stderr
    try:
        r = subprocess.run(["security", "find-generic-password", "-s", service, "-w"], capture_output=True,
                           text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        raise RuntimeError(msg) from None
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(msg)
    return r.stdout.strip()


def inline_schema(model_cls) -> dict:
    schema = model_cls.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            out = {}
            for k, v in node.items():
                if k in ("title", "default"):
                    continue                      # schema keywords only
                if k == "properties" and isinstance(v, dict):
                    out[k] = {name: walk(sub) for name, sub in v.items()}   # keys are field names: keep all
                else:
                    out[k] = walk(v)
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


ALLOWED_EXTRA = frozenset({"temperature", "topP", "topK", "seed"})   # sampling knobs only: nothing cost- or shape-bearing
PROMPT_OVERHEAD = 64           # request framing beyond the text parts


def checked_extra(extra: dict | None) -> dict:
    from travelstudio.inference.registry import ConfigError   # lazy: the registry imports providers lazily too
    extra = dict(extra or {})
    bad = sorted(set(extra) - ALLOWED_EXTRA)
    if bad:
        raise ConfigError(f"inference.generation_extra keys not allowed: {bad} (allowed: {sorted(ALLOWED_EXTRA)})")
    return extra


class GenerateContentBase:
    """The generateContent wire format shared by the Gemini API and Vertex AI: request body, strict parse, a
    guaranteed input bound and cost. Subclasses supply the URL, the auth headers and extra protected keys."""
    kind = "remote"

    def _protected(self, task) -> dict:
        # Set after `extra` so they always win (extra is also allowlisted). maxOutputTokens bounds output cost.
        return {"responseMimeType": "application/json", "responseJsonSchema": inline_schema(task.response_model),
                "maxOutputTokens": self.max_output_tokens, "candidateCount": 1}

    def _input_bound(self, task, payload) -> int:
        # Guaranteed upper bound: 1 token per UTF-8 byte of every text part (no tokeniser exceeds that), plus a fixed
        # per-image cost and framing.
        text = len(task.prompt.encode()) + len(json.dumps(inline_schema(task.response_model)).encode())
        text += sum(len(f"Frame {n}:".encode()) for n in payload.frame_refs)
        if payload.kind == "text":            # text parts: 1 token per byte bound, no image cost
            return text + PROMPT_OVERHEAD + sum(len(p) for p in payload.parts)
        return text + PROMPT_OVERHEAD + len(payload.parts) * self.tokens_per_image

    def _body(self, task, payload) -> bytes:
        parts = [{"text": task.prompt}]
        if payload.kind == "text":
            parts.extend({"text": bytes(p).decode("utf-8")} for p in payload.parts)
        for n, img in zip(payload.frame_refs, payload.parts):
            parts.append({"text": f"Frame {n}:"})
            parts.append({"inline_data": {"mime_type": payload.mime, "data": base64.b64encode(img).decode()}})
        gen = {"temperature": 0.2, **self.extra}
        gen.update(self._protected(task))
        return json.dumps({"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}).encode()

    def parse(self, resp):
        j = json.loads(resp.body)
        cands = j.get("candidates") or []
        if not cands:
            raise ValueError(f"no candidates (promptFeedback={j.get('promptFeedback')})")
        reason = cands[0].get("finishReason")
        if reason not in (None, "STOP"):
            raise ValueError(f"finish reason {reason}")
        text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []) if not p.get("thought"))
        um = j.get("usageMetadata") or {}
        if um.get("promptTokenCount") is None:
            raise ValueError("usage metadata missing")
        if not text.strip():
            raise ValueError("empty response text")
        if um.get("candidatesTokenCount") is None:
            raise ValueError("usage metadata missing")
        out = int(um.get("candidatesTokenCount", 0)) + int(um.get("thoughtsTokenCount", 0))   # thinking bills as output
        return json.loads(text), Usage(int(um.get("promptTokenCount", 0)), out)

    def cost(self, usage: Usage) -> float:
        return usage.tokens_in / 1e6 * self.price_in + usage.tokens_out / 1e6 * self.price_out


class GeminiProvider(GenerateContentBase):
    id = "gemini"     # ledger/cache identity kept from M2 (config value is now `gemini_api`)

    def __init__(self, model: str, price_in: float, price_out: float, tokens_per_image: int = 258,
                 overhead: int = 600, expected_out: int = 350, extra: dict | None = None, key_fn=None,
                 max_output_tokens: int | None = None):
        self.model, self.price_in, self.price_out = model, float(price_in), float(price_out)
        self.tokens_per_image, self.overhead, self.expected_out = tokens_per_image, overhead, expected_out
        self.extra, self.key_fn = checked_extra(extra), key_fn
        self.max_output_tokens = int(max_output_tokens) if max_output_tokens is not None else 2 * expected_out

    @property
    def cache_identity(self) -> str:
        return f"{self.model}|{self.max_output_tokens}"

    def build_request(self, task, payload) -> HttpRequest:
        return HttpRequest(url=API.format(model=self.model), body=self._body(task, payload),
                           headers={"x-goog-api-key": (self.key_fn or keychain_key)(), "content-type": "application/json"})

    def estimate(self, task, payload) -> Usage:
        return Usage(self._input_bound(task, payload), self.max_output_tokens)
