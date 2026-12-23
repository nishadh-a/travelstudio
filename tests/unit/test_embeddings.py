import numpy as np
import pytest

from travelstudio.analysis import embeddings as emb
from travelstudio.analysis.embeddings import HistPhash, embed_missing, providers, register, unregister
from travelstudio.catalog import db
from travelstudio.core.project import ProjectPaths
from tests.unit.test_analyze_pipeline import fake_whisper, ingested  # noqa: F401


def img(color, noise=0, seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((120, 160, 3), np.uint8) + np.array(color, np.uint8)
    return np.clip(base + rng.integers(-noise, noise + 1, base.shape), 0, 255).astype(np.uint8) if noise else base


def test_hist_phash_properties():
    p = HistPhash()
    a, b = p.embed([img((200, 30, 30), 20, 1), img((30, 30, 200), 20, 2)])
    assert a.shape == (192,) and p.distance(a, a) == 0.0 and p.distance(a, b) > 0.3
    c = p.embed([np.clip(img((200, 30, 30), 20, 1).astype(int) + 8, 0, 255).astype(np.uint8)])[0]
    assert p.distance(a, c) < 0.25


def test_registry_has_hist_phash():
    assert ("hist_phash", "1") in {(p.id, p.version) for p in providers()}


class Dummy:
    id, version, dim, modality = "dummy", "1", 3, "image"

    def embed(self, images):
        return np.stack([im.reshape(-1, 3).mean(axis=0) / 255 for im in images]).astype(np.float32)

    def distance(self, a, b):
        return float(np.linalg.norm(a - b) / np.sqrt(3))


@pytest.mark.usefixtures("fake_whisper")
def test_embed_missing_writes_rows_per_provider(tmp_path, media):
    from travelstudio.analysis.pipeline import analyze
    root = ingested(tmp_path, media)
    analyze(root)
    conn = db.connect(ProjectPaths(root).db)
    register(Dummy())
    try:
        counts = embed_missing(conn, "ffmpeg")
        n = len(db.all_shots(conn))
        assert counts == {"hist_phash@1": n, "dummy@1": n}
        assert len(db.embeddings(conn, "dummy", "1")) == n
        assert embed_missing(conn, "ffmpeg") == {"hist_phash@1": 0, "dummy@1": 0}
    finally:
        unregister(Dummy())


def test_keyframe_index_fallbacks(monkeypatch):
    from types import SimpleNamespace as NS
    shot = NS(shot_id="s", src_in=10, src_out=21)
    cases = [(None, 15), (NS(payload=None), 15), (NS(payload=NS(candidate_frames=[])), 15),
             (NS(payload=NS(candidate_frames=[3, 7, 9])), 7)]
    for ret, want in cases:
        monkeypatch.setattr(db, "get_analysis", lambda *a, _r=ret: _r)
        assert emb.keyframe_index(None, shot) == want
