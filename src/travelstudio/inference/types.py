"""Inference gateway types. Only the gateway owns a Transport; providers build and parse requests but cannot send."""
from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol

from travelstudio.core.models import ModelRun


@dataclass(frozen=True)
class Task:
    id: str
    version: str
    prompt: str
    response_model: type

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"


@dataclass(frozen=True)
class Payload:
    asset_id: str
    shot_id: Optional[str]
    kind: Literal["frames", "segment", "text"]     # text: derived catalog text only (P1 feasibility)
    mime: str
    parts: tuple
    frame_refs: tuple
    face_status: Literal["none", "present", "uncertain"]

    @property
    def payload_hash(self) -> str:
        h = hashlib.sha256(f"{self.kind}|{self.mime}|{list(self.frame_refs)}".encode())
        for part in self.parts:
            h.update(hashlib.sha256(part).digest())
        return h.hexdigest()


@dataclass
class HttpRequest:
    url: str
    body: bytes
    headers: dict = field(default_factory=dict, repr=False)    # holds the API key: never printed


@dataclass
class HttpResponse:
    status: int
    body: bytes


class Transport(Protocol):
    def send(self, request: HttpRequest, timeout: float) -> HttpResponse: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: the API key header must not travel to another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UrllibTransport:
    """The only object in the codebase that opens a network connection. https only, no redirects."""

    def send(self, request: HttpRequest, timeout: float) -> HttpResponse:
        if not request.url.lower().startswith("https://"):
            raise ValueError("refusing non-https URL")
        req = urllib.request.Request(request.url, data=request.body, headers=request.headers, method="POST")
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            with opener.open(req, timeout=timeout) as r:
                return HttpResponse(r.status, r.read())
        except urllib.error.HTTPError as e:
            return HttpResponse(e.code, e.read())


@dataclass(frozen=True)
class Usage:
    tokens_in: int
    tokens_out: int


@dataclass
class Result:
    status: Literal["ok", "blocked_privacy", "blocked_budget", "unavailable", "error"]
    data: Optional[dict]
    run: ModelRun
    reason: Optional[str] = None
