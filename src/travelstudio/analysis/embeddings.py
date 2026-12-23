"""EmbeddingProvider interface (spec §8, R3). Vectors live in `embeddings` keyed (shot, provider, version), and graph
edges name their provider. A future CLIP/SigLIP provider adds rows and edges without schema or caller changes."""
from __future__ import annotations

import logging
from typing import Literal, Protocol

import numpy as np

from travelstudio.analysis.frames import read_frames
from travelstudio.catalog import db
from travelstudio.core.models import AssetStatus
from travelstudio.ingest.pipeline import resolve_proxy_path

log = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    id: str
    version: str
    dim: int
    modality: Literal["image", "video", "text"]

    def embed(self, images: list) -> np.ndarray: ...

    def distance(self, a: np.ndarray, b: np.ndarray) -> float: ...


def _dct_matrix(n: int = 32) -> np.ndarray:
    k, i = np.arange(n)[:, None], np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] /= np.sqrt(2)
    return m * np.sqrt(2 / n)


_DCT = _dct_matrix()


class HistPhash:
    """128-bin HSV histogram (L1-normalised) + 64-bit DCT perceptual hash, as one 192-d vector."""
    id, version, dim, modality = "hist_phash", "1", 192, "image"

    def embed(self, images) -> np.ndarray:
        import cv2
        out = []
        for rgb in images:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
            h = h / (h.sum() or 1.0)
            g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
            d = _DCT @ g.astype(np.float64) @ _DCT.T
            block = d[:8, :8].flatten()
            bits = (block > np.median(block[1:])).astype(np.float32)
            out.append(np.concatenate([h.astype(np.float32), bits]))
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)

    def distance(self, a, b) -> float:
        ha, hb = a[:128].astype(np.float64), b[:128].astype(np.float64)
        denom = float(np.linalg.norm(ha) * np.linalg.norm(hb)) or 1.0
        cos = max(0.0, min(1.0, float(ha @ hb) / denom))
        return round(0.5 * (1.0 - cos) + 0.5 * float(np.mean(a[128:] != b[128:])), 9)


_REGISTRY: dict = {}


def register(p) -> None:
    _REGISTRY[(p.id, p.version)] = p


def unregister(p) -> None:
    _REGISTRY.pop((p.id, p.version), None)


def providers() -> list:
    return list(_REGISTRY.values())


register(HistPhash())


def keyframe_index(conn, shot) -> int:
    sal = db.get_analysis(conn, shot.shot_id, "salience")
    if sal and sal.payload and sal.payload.candidate_frames:
        c = sal.payload.candidate_frames
        return c[len(c) // 2]
    return (shot.src_in + shot.src_out - 1) // 2


def embed_missing(conn, ffmpeg: str = "ffmpeg", long_edge: int = 256) -> dict:
    provs = providers()
    counts = {f"{p.id}@{p.version}": 0 for p in provs}
    have = {(p.id, p.version): set(db.embeddings(conn, p.id, p.version)) for p in provs}
    for a in db.all_assets(conn):
        if a.status is not AssetStatus.OK:
            continue
        shots = db.shots_for(conn, a.asset_id)
        missing = [s for s in shots if any(s.shot_id not in have[(p.id, p.version)] for p in provs)]
        if not missing:
            continue
        proxy = resolve_proxy_path(conn, db.get_proxy(conn, a.asset_id))
        if proxy is None or not proxy.exists():
            continue
        try:
            idx = {s.shot_id: keyframe_index(conn, s) for s in missing}
            frames = read_frames(proxy, set(idx.values()), long_edge, ffmpeg)
            staged = []
            for p in provs:
                todo = [s for s in missing if s.shot_id not in have[(p.id, p.version)]]
                if todo:
                    staged.append((p, todo, p.embed([frames[idx[s.shot_id]] for s in todo])))
        except (RuntimeError, KeyError, ValueError) as e:
            log.warning("embed_missing: skipping asset %s: %s", a.asset_id, e)
            continue
        for p, todo, vecs in staged:
            for s, v in zip(todo, vecs):
                db.put_embedding(conn, s.shot_id, p.id, p.version, v)
            counts[f"{p.id}@{p.version}"] += len(todo)
    return counts
