import shutil
import subprocess
from types import SimpleNamespace

import pytest

from travelstudio.analysis import pipeline as pipeline_mod
from travelstudio.analysis.pipeline import analyze
from travelstudio.catalog import db
from travelstudio.core.models import AssetKind, AssetStatus
from travelstudio.core.project import YUNET_MODEL, ProjectPaths, load_config, save_config
from travelstudio.core.project import create_project
from travelstudio.ingest.pipeline import ingest, short_id
from tests.conftest import FF
from tests.unit.test_pipeline import _project

pytestmark = pytest.mark.skipif(not YUNET_MODEL.exists(), reason="YuNet model not downloaded")


class _Silent:
    def transcribe(self, audio, **kw):
        return iter([]), SimpleNamespace(language=None, language_probability=0.0)


@pytest.fixture
def fake_whisper(monkeypatch):
    monkeypatch.setattr("travelstudio.analysis.speech.load_whisper", lambda name, compute: _Silent())


def ingested(tmp_path, media):
    root, _ = _project(tmp_path, media)
    ingest(root)
    return root


def test_l0_l1_for_every_shot_and_idempotent(tmp_path, media, fake_whisper, monkeypatch):
    root = ingested(tmp_path, media)
    rep = analyze(root)
    conn = db.connect(ProjectPaths(root).db)
    videos = [a for a in db.all_assets(conn) if a.kind is AssetKind.VIDEO and a.status is AssetStatus.OK]
    assert rep.videos == len(videos) > 0 and rep.jobs_failed == 0
    for a in videos:
        shots = db.shots_for(conn, a.asset_id)
        assert shots and shots[0].src_in == 0 and shots[-1].src_out == a.frame_count
        for s in shots:
            assert {x.kind for x in db.analyses_for(conn, s.shot_id)} == {"technical", "faces", "speech", "salience"}
    writes = []
    real_put = db.put_analysis
    monkeypatch.setattr(db, "put_analysis", lambda c, an: (writes.append(an.analysis_id), real_put(c, an)))
    rep2 = analyze(root)
    assert rep2.jobs_executed == 0 and rep2.artifact_failures == 0 and rep2.missing_proxies == 0
    assert writes == []                                   # identical rows are not rewritten


def test_a21_excluded_and_error_assets_never_analysed(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    analyze(root)
    conn = db.connect(ProjectPaths(root).db)
    for a in db.all_assets(conn):
        if a.status is not AssetStatus.OK:
            assert db.shots_for(conn, a.asset_id) == []


def test_broken_detector_fails_visual_but_other_stages_run(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    bogus = tmp_path / "bogus.onnx"
    bogus.write_bytes(b"x")
    cfg.tools.yunet = str(bogus)
    save_config(paths.config, cfg)
    rep = analyze(root)
    conn = db.connect(paths.db)
    assert rep.jobs_failed > 0 and any("visual" in e for e in rep.errors)
    some = db.all_shots(conn)[0]
    assert db.get_analysis(conn, some.shot_id, "speech") is not None
    assert db.get_analysis(conn, some.shot_id, "technical") is None


def test_l2_modes_validated(tmp_path, media):
    with pytest.raises(ValueError):
        analyze(tmp_path, l2="everything")


def test_corrupt_artifact_isolated_to_its_asset(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    analyze(root)
    paths = ProjectPaths(root)
    conn = db.connect(paths.db)
    vids = [a for a in db.all_assets(conn) if a.kind is AssetKind.VIDEO and a.status is AssetStatus.OK]
    assert len(vids) >= 2
    bad, others = vids[0], vids[1:]
    (root / "analysis" / "visual" / f"{short_id(bad.asset_id)}.json").write_text("{not json")
    bad_shots = [s.shot_id for s in db.shots_for(conn, bad.asset_id)]
    with db.tx(conn):
        for sid in bad_shots:
            conn.execute("DELETE FROM analyses WHERE shot_id=? AND kind IN ('technical','faces')", (sid,))
    rep = analyze(root)
    assert rep.artifact_failures == 1 and rep.jobs_failed == 0
    assert any(e.startswith(f"visual: {bad.asset_id}:") and "JSONDecodeError" in e for e in rep.errors)
    conn = db.connect(paths.db)
    assert all(db.get_analysis(conn, sid, "technical") is None for sid in bad_shots)
    for a in others:
        for s in db.shots_for(conn, a.asset_id):
            assert {x.kind for x in db.analyses_for(conn, s.shot_id)} == {"technical", "faces", "speech", "salience"}


def test_yunet_file_change_reruns_visual(tmp_path, media, fake_whisper):
    root = ingested(tmp_path, media)
    analyze(root)
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    bogus = tmp_path / "bogus.onnx"
    bogus.write_bytes(b"x")
    cfg.tools.yunet = str(bogus)
    save_config(paths.config, cfg)
    rep = analyze(root)
    assert rep.jobs_failed > 0 and any(e.startswith("visual:") for e in rep.errors)


def _cut_project(tmp_path, min_shot_seconds):
    inp = tmp_path / "in_cut"
    inp.mkdir()
    clip = inp / "081A0009.MP4"
    subprocess.run([FF, "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=1.2",
                    "-f", "lavfi", "-i", "smptebars=s=640x360:r=25:d=1.8",
                    "-f", "lavfi", "-i", "sine=f=440:d=3",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
                   check=True, capture_output=True, timeout=120)
    root = create_project(name="cut", slug="cut", inputs=[inp], projects_root=tmp_path / "projects")
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.scan_settle_seconds = 0
    cfg.analysis.min_shot_seconds = min_shot_seconds
    save_config(paths.config, cfg)
    ingest(root)
    return root


def test_min_shot_seconds_change_reruns_speech(tmp_path, fake_whisper, monkeypatch):
    root = _cut_project(tmp_path, 0.5)
    calls = []
    real = pipeline_mod.analyze_speech
    monkeypatch.setattr(pipeline_mod, "analyze_speech", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    analyze(root)
    conn = db.connect(ProjectPaths(root).db)
    assert len(db.all_shots(conn)) == 2 and len(calls) == 1
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.analysis.min_shot_seconds = 2.0
    save_config(paths.config, cfg)
    rep = analyze(root)
    assert len(db.all_shots(db.connect(paths.db))) == 1
    assert rep.jobs_executed > 0 and len(calls) == 2           # speech re-ran on the new shot spans


def test_hash_helpers_location_independent_and_span_sensitive():
    from fractions import Fraction
    from travelstudio.core.models import ProxyRecord, Shot, make_shot_id
    aid = "sha256:" + "a" * 64
    p1 = ProxyRecord(asset_id=aid, method="generated", path="/x/p.mp4", frame_count=90, recipe_version="r@1")
    p2 = p1.model_copy(update={"path": "/moved/p.mp4"})
    p3 = p1.model_copy(update={"frame_count": 91})
    from travelstudio.core.config import AnalysisConfig
    acfg = AnalysisConfig()
    assert pipeline_mod._shots_hash(p1, acfg) == pipeline_mod._shots_hash(p2, acfg)
    assert pipeline_mod._shots_hash(p1, acfg) != pipeline_mod._shots_hash(p3, acfg)
    sid = make_shot_id(aid, 0)
    s90 = [Shot(shot_id=sid, asset_id=aid, index=0, src_in=0, src_out=90, rate=Fraction(30), boundary_method="whole_clip",
                recipe_version="shots@1")]
    s60 = [s90[0].model_copy(update={"src_out": 60})]
    assert pipeline_mod._speech_hash(s90, p1, acfg) == pipeline_mod._speech_hash(s90, p2, acfg)
    assert pipeline_mod._speech_hash(s90, p1, acfg) != pipeline_mod._speech_hash(s60, p1, acfg)
    assert pipeline_mod._speech_hash(s90, p1, acfg) != pipeline_mod._speech_hash(s90, p3, acfg)
