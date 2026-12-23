"""Gemini on Vertex AI over REST (stdlib only), authenticated with Application Default Credentials via gcloud.
Builds and parses requests; never sends (the gateway owns the Transport). Wire format shared with GeminiProvider.
The access token lives only in memory and in the outgoing header: never logged, never in a repr or the body."""
from __future__ import annotations

import re
import shutil
import subprocess
import time
from functools import partial
from pathlib import Path

from travelstudio.core.config import VERTEX_IMAGE_TOKENS as IMAGE_TOKENS
from travelstudio.inference.providers.gemini import GenerateContentBase, checked_extra
from travelstudio.inference.types import HttpRequest, Usage

PATH = "v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent"
TOKEN_TTL_S = 5 * 60           # short in-memory cache; a 401/403 drops it immediately (on_auth_error)
_TOKEN_RE = re.compile(r"^[A-Za-z0-9._\-~+/=]+$")


def resolve_gcloud(configured: str = "") -> str:
    if configured:
        return configured
    return shutil.which("gcloud") or str(Path.home() / "Downloads/google-cloud-sdk/bin/gcloud")


def adc_token(gcloud: str = "") -> str:
    msg = "Vertex ADC token unavailable"          # fixed text: never include stdout/stderr
    try:
        r = subprocess.run([resolve_gcloud(gcloud), "auth", "application-default", "print-access-token"],
                           capture_output=True, text=True, timeout=20)
        tok = (r.stdout or "").strip()
        ok = r.returncode == 0 and bool(_TOKEN_RE.fullmatch(tok))
    except Exception:
        raise RuntimeError(msg) from None
    if not ok:
        raise RuntimeError(msg)
    return tok


def endpoint(project: str, location: str, model: str) -> str:
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/" + PATH.format(project=project, location=location, model=model)


class VertexAIProvider(GenerateContentBase):
    id = "vertex_ai"

    def __init__(self, model: str, project: str, location: str, price_in: float, price_out: float,
                 media_resolution: str = "MEDIUM", thinking_level: str = "LOW", max_output_tokens: int = 1200,
                 extra: dict | None = None, token_fn=None, gcloud: str = "", clock=time.monotonic):
        self.model, self.project, self.location = model, project, location
        self.price_in, self.price_out = float(price_in), float(price_out)
        self.media_resolution, self.thinking_level = media_resolution, thinking_level
        self.tokens_per_image = IMAGE_TOKENS[media_resolution]
        self.max_output_tokens = int(max_output_tokens)
        self.extra, self.token_fn, self.gcloud, self._clock = checked_extra(extra), token_fn, gcloud, clock
        self._tok = self._tok_at = None

    def __repr__(self) -> str:      # explicit: the cached token must never appear
        return f"VertexAIProvider(model={self.model!r}, project={self.project!r}, location={self.location!r})"

    __str__ = __repr__

    @property
    def cache_identity(self) -> str:      # everything that changes the answer for the same model + payload
        return f"{self.model}|{self.media_resolution}|{self.thinking_level}|{self.max_output_tokens}"

    def provenance_params(self) -> dict:   # recorded in ModelRun.params; never part of the cache key
        return {"location": self.location, "media_resolution": self.media_resolution,
                "thinking_level": self.thinking_level}

    def invalidate_token(self) -> None:
        self._tok = self._tok_at = None

    def on_auth_error(self, resp) -> None:    # called by the gateway on 401/403; resp is not inspected
        self.invalidate_token()

    def _token(self) -> str:
        now = self._clock()
        if self._tok is None or now - self._tok_at >= TOKEN_TTL_S:
            self._tok = (self.token_fn or partial(adc_token, self.gcloud))()   # resolved at call time
            self._tok_at = now
        return self._tok

    def _protected(self, task) -> dict:
        return {**super()._protected(task), "mediaResolution": f"MEDIA_RESOLUTION_{self.media_resolution}",
                "thinkingConfig": {"thinkingLevel": self.thinking_level}}

    def build_request(self, task, payload) -> HttpRequest:
        return HttpRequest(url=endpoint(self.project, self.location, self.model), body=self._body(task, payload),
                           headers={"Authorization": f"Bearer {self._token()}", "x-goog-user-project": self.project,
                                    "content-type": "application/json"})

    def estimate(self, task, payload) -> Usage:
        # Guaranteed upper bound: 1 token per text byte, fixed image cost at this resolution, hard output cap.
        return Usage(self._input_bound(task, payload), self.max_output_tokens)
