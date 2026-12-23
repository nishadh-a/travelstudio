"""E2-B contract + cache: hits, invalidation on every meaningful input, stale sources, corruption, interruption,
tampering, unsafe roots."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from travelstudio.vfx.scene import artifacts as A
from travelstudio.vfx.scene import source as S

from .conftest import make_video


def _an(**kw):
    base = dict(name="dummy", version="1", params={"a": 1}, preprocessing={"scale": 1})
    base.update(kw)
    return A.AnalyzerRef(**base)


def _producer(calls, n=10, extra=None, outputs=None):
    """a mask-kind producer: `masks/` sequence of n files + run.json (the required roles)."""
    def produce(tmp):
        calls.append(1)
        (tmp / "run.json").write_text("{}")
        (tmp / "masks").mkdir()
        for i in range(n):
            (tmp / "masks" / f"f_{i}.png").write_text(str(i))
        if extra:
            extra(tmp)
        return {"outputs": outputs or [("masks", "masks", "png"), ("run.json", "runner_log", "json")], "confidence": 0.9,
                "uncertainty": {"x": 1}, "limitations": ["synthetic"], "performance": {"runtime_s": 0.01}}
    return produce


@pytest.fixture
def ctx(tmp_path, video):
    cache = A.SceneCache(tmp_path / "cache")
    src = S.probe(video, catalog=None)
    rng = S.validate_range(src, 0, 10)
    return cache, src, rng


def test_miss_then_hit_and_manifest(ctx):
    cache, src, rng = ctx; calls = []
    art, hit = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    assert not hit and calls == [1]
    art2, hit2 = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    assert hit2 and calls == [1] and art2.key == art.key
    d = cache.entry_dir("mask", art.key)
    m = json.loads((d / "artifact.json").read_text())
    assert m["schema"] == A.SCHEMA and m["source"]["sha256"] == src.sha256 and m["range"]["first"] == 0
    assert {o["role"] for o in m["outputs"]} == {"masks", "runner_log"} and m["outputs"][0]["files"] == 10
    assert m["source"]["inode"] and m["source"]["ctime_ns"] and m["camera"]["meta_fingerprint"]
    assert m["confidence"] == 0.9 and m["limitations"] == ["synthetic"] and m["performance"]["runtime_s"] == 0.01


@pytest.mark.parametrize("change", [
    dict(params={"a": 2}), dict(version="2"), dict(preprocessing={"scale": 2}), dict(name="other"),
    dict(checkpoint=A.CheckpointRef(repo="r", revision="x", sha256="y")),
])
def test_key_changes_with_analyzer_inputs(ctx, change):
    _, src, rng = ctx
    assert A.cache_key("mask", src.sha256, rng, _an()) != A.cache_key("mask", src.sha256, rng, _an(**change))


def test_key_changes_with_range_timebase_kind_source(ctx):
    _, src, rng = ctx; k = A.cache_key("mask", src.sha256, rng, _an())
    assert k != A.cache_key("mask", src.sha256, rng.model_copy(update={"first": 1}), _an())
    assert k != A.cache_key("mask", src.sha256, rng.model_copy(update={"count": 9}), _an())
    assert k != A.cache_key("mask", src.sha256, rng.model_copy(update={"timebase": "30/1"}), _an())
    assert k != A.cache_key("depth", src.sha256, rng, _an())
    assert k != A.cache_key("mask", "0" * 64, rng, _an())
    # anchors are results, not inputs: they must NOT change the key
    assert k == A.cache_key("mask", src.sha256, rng.model_copy(update={"anchor_sha256": {"first": "z"}}), _an())


def test_stale_source_is_quarantined_and_recomputed(tmp_path):
    v = make_video(tmp_path / "s.mp4", seed=1)
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None); rng = S.validate_range(src, 0, 10); calls = []
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    make_video(tmp_path / "s.mp4", seed=2)                  # same path, different content
    assert cache.load("mask", art.key) is None
    q = list((tmp_path / "cache" / "quarantine").iterdir())
    assert len(q) == 1 and "STALE" in (q[0] / "QUARANTINE_REASON.txt").read_text()
    src2 = S.probe(v, catalog=None)
    art2, hit = cache.get_or_create("mask", src2, S.validate_range(src2, 0, 10), _an(), _producer(calls))
    assert not hit and art2.key != art.key and calls == [1, 1]


def test_corrupted_output_is_detected(ctx):
    cache, src, rng = ctx; calls = []
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    d = cache.entry_dir("mask", art.key)
    os.chmod(d / "masks" / "f_1.png", 0o644); (d / "masks" / "f_1.png").write_text("tampered")
    assert cache.load("mask", art.key) is None
    reason = next((cache.root / "quarantine").iterdir()) / "QUARANTINE_REASON.txt"
    assert "corrupted" in reason.read_text()
    _, hit = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    assert not hit and calls == [1, 1]


def test_missing_output_and_missing_manifest(ctx):
    cache, src, rng = ctx; calls = []
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    d = cache.entry_dir("mask", art.key); (d / "run.json").unlink()
    with pytest.raises(A.CacheError, match="missing"):
        cache.validate(d)
    (d / "artifact.json").unlink()
    with pytest.raises(A.CacheError, match="incomplete"):
        cache.validate(d)


def test_tampered_manifest_key_mismatch(ctx):
    cache, src, rng = ctx; calls = []
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer(calls))
    d = cache.entry_dir("mask", art.key); m = json.loads((d / "artifact.json").read_text())
    m["analyzer"]["params"] = {"a": 999}; (d / "artifact.json").write_text(json.dumps(m))
    with pytest.raises(A.CacheError, match="key mismatch"):
        cache.validate(d)


def test_interrupted_job_leaves_no_valid_entry(ctx):
    cache, src, rng = ctx

    def boom(tmp):
        (tmp / "run.json").write_text("{}")
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        cache.get_or_create("mask", src, rng, _an(), boom)
    key = A.cache_key("mask", src.sha256, rng, _an())
    assert not cache.entry_dir("mask", key).exists() and cache.stale_tmp_dirs() == []
    # a crash that killed the process (no cleanup) leaves only a .tmp dir: never read as an entry
    (cache.root / f".tmp-{key}-dead").mkdir(parents=True); (cache.root / f".tmp-{key}-dead" / "out.npy").write_text("x")
    assert cache.load("mask", key) is None and len(cache.stale_tmp_dirs()) == 1


def test_refuses_protected_cache_root(ctx, monkeypatch):
    cache, src, rng = ctx
    from travelstudio.vfx import protect
    monkeypatch.setattr(protect, "is_protected", lambda p: True)
    with pytest.raises(A.CacheError, match="protected"):
        cache.get_or_create("mask", src, rng, _an(), _producer([]))


# ---------------------------------------------------------------------------------------------------------------
# E2-B corrections
# A. source integrity --------------------------------------------------------------------------------------------
def _flip_byte_same_size(p, keep_mtime=True):
    st = os.stat(p); b = bytearray(p.read_bytes()); b[len(b) // 2] ^= 0xFF
    with open(p, "r+b") as fh:                      # in place: same size, same inode
        fh.write(bytes(b))
    if keep_mtime:
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(p).st_size == st.st_size


def _catalog(tmp_path, video, sha):
    import sqlite3
    db = tmp_path / "catalog.db"; con = sqlite3.connect(db)
    con.execute("create table asset_paths (asset_id text, path text, size int)")
    con.execute("insert into asset_paths values (?,?,?)", (f"sha256:{sha}", str(video.resolve()), video.stat().st_size))
    con.commit(); con.close()
    return db


def test_same_size_replacement_cannot_be_stored_under_the_old_identity(tmp_path):
    v = make_video(tmp_path / "s.mp4")
    true_sha = A.sha256_file(v)
    db = _catalog(tmp_path, v, true_sha)
    _flip_byte_same_size(v)                                         # catalog still claims the OLD digest
    src = S.probe(v, catalog=db)
    assert src.sha256 == true_sha and src.sha256_origin == "catalog"
    cache = A.SceneCache(tmp_path / "cache"); calls = []
    with pytest.raises(A.SourceIntegrityError, match="refusing to (store|analyse)"):
        cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), _producer(calls))
    assert calls == [] and not cache.entries() and cache.stale_tmp_dirs() == []


def test_same_size_replacement_after_publish_is_stale_even_with_mtime_restored(tmp_path):
    v = make_video(tmp_path / "s.mp4")
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None)
    art, _ = cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), _producer([]))
    _flip_byte_same_size(v, keep_mtime=True)                        # size + mtime identical; ctime moved
    assert cache.load("mask", art.key) is None
    q = next((cache.root / "quarantine").iterdir())
    assert "STALE" in (q / "QUARANTINE_REASON.txt").read_text()


def test_full_verify_rehashes_even_when_fingerprint_matches(ctx, monkeypatch):
    cache, src, rng = ctx
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer([]))
    d = cache.entry_dir("mask", art.key)
    m = json.loads((d / "artifact.json").read_text())               # simulate a recorded identity that is wrong
    monkeypatch.setattr(A, "sha256_file", lambda p, chunk=0: "0" * 64 if str(p) == src.path else A.hashlib.sha256(open(p, "rb").read()).hexdigest())
    assert cache.verify(d, full=False)["ok"] is True                # fast path: fingerprint unchanged
    r = cache.verify(d, full=True)
    assert r["ok"] is False and "STALE" in r["error"] and d.exists()  # read-only: never quarantines


def test_source_mutated_during_processing_is_not_committed(tmp_path):
    v = make_video(tmp_path / "s.mp4")
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None)

    def mutate(tmp):
        _flip_byte_same_size(v)
    with pytest.raises(A.SourceIntegrityError, match="changed during processing"):
        cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), _producer([], extra=mutate))
    assert not cache.entries() and cache.stale_tmp_dirs() == []


def test_source_touched_during_processing_is_not_committed(tmp_path):
    """content restored but the file was rewritten mid-run: the decoded frames cannot be trusted -> fail safe."""
    v = make_video(tmp_path / "s.mp4")
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None)
    orig = v.read_bytes()

    def rewrite(tmp):
        v.write_bytes(orig)
    with pytest.raises(A.SourceIntegrityError):
        cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), _producer([], extra=rewrite))
    assert not cache.entries()


# B. key completeness ---------------------------------------------------------------------------------------------
def test_dependencies_are_key_inputs(ctx):
    _, src, rng = ctx
    k = A.cache_key("mask", src.sha256, rng, _an())
    assert k != A.cache_key("mask", src.sha256, rng, _an(dependencies={"runner_sha256": {"r.py": "x"}}))
    assert k != A.cache_key("mask", src.sha256, rng, _an(checkpoint=A.CheckpointRef(repo="r", revision="x", sha256="y")))
    c1 = A.CheckpointRef(repo="r", revision="x", sha256="y", config_sha256="a")
    c2 = A.CheckpointRef(repo="r", revision="x", sha256="y", config_sha256="b")
    assert A.cache_key("mask", src.sha256, rng, _an(checkpoint=c1)) != A.cache_key("mask", src.sha256, rng, _an(checkpoint=c2))


def test_camera_snapshot_is_not_a_key_input_but_is_fingerprinted(ctx):
    cache, src, rng = ctx
    a1, _ = cache.get_or_create("mask", src, rng, _an(), _producer([]), camera=A.CameraMeta(device="x", calibration={"status": "unknown"}))
    a2, hit = cache.get_or_create("mask", src, rng, _an(), _producer([]), camera=A.CameraMeta(device="x", calibration={"status": "inconclusive"}))
    assert hit and a2.key == a1.key                                 # unrelated metadata: no invalidation
    fp_now = A.camera_fingerprint(A.CameraMeta(device="x", calibration={"status": "inconclusive"}))
    assert a1.camera.meta_fingerprint != fp_now                     # ... but drift is detectable by consumers


# C. protected paths + output verification ---------------------------------------------------------------------
def test_undeclared_output_is_refused_at_publish(ctx):
    cache, src, rng = ctx
    with pytest.raises(A.CacheError, match="undeclared"):
        cache.get_or_create("mask", src, rng, _an(), _producer([], extra=lambda t: (t / "stray.bin").write_text("x")))
    assert not cache.entries() and cache.stale_tmp_dirs() == []


def test_undeclared_file_added_later_is_quarantined(ctx):
    cache, src, rng = ctx
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer([]))
    d = cache.entry_dir("mask", art.key); os.chmod(d, 0o755); (d / "stray.npy").write_text("x")
    r = cache.verify(d)
    assert not r["ok"] and "undeclared file in entry: stray.npy" in r["error"]
    assert cache.load("mask", art.key) is None


@pytest.mark.parametrize("outputs,match", [
    ([("masks", "masks", "png")], "required output role"),
    ([("masks", "masks", "png"), ("run.json", "runner_log", "json"), ("run.json", "extra", "json")], "duplicate|unexpected"),
    ([("masks", "masks", "png"), ("run.json", "runner_log", "json"), ("run.json", "bogus_role", "json")], "unexpected"),
])
def test_role_declarations_are_enforced(ctx, outputs, match):
    cache, src, rng = ctx
    with pytest.raises(A.CacheError, match=match):
        cache.get_or_create("mask", src, rng, _an(), _producer([], outputs=outputs))
    assert not cache.entries()


def test_sequence_must_match_range_count(ctx):
    cache, src, rng = ctx
    with pytest.raises(A.CacheError, match="holds 9 files"):
        cache.get_or_create("mask", src, rng, _an(), _producer([], n=9))


def test_path_escape_and_symlinks_rejected(ctx, tmp_path):
    cache, src, rng = ctx
    outside = tmp_path / "outside.json"; outside.write_text("{}")
    with pytest.raises(A.CacheError, match="not confined"):
        cache.get_or_create("mask", src, rng, _an(), _producer([], outputs=[("masks", "masks", "png"), ("../outside.json", "runner_log", "json")]))
    assert not cache.entries()

    def link(tmp):
        (tmp / "masks" / "f_0.png").unlink(); os.symlink(outside, tmp / "masks" / "f_0.png")
    with pytest.raises(A.CacheError, match="symlink"):
        cache.get_or_create("mask", src, rng, _an(), _producer([], extra=link))
    assert not cache.entries() and outside.read_text() == "{}"


def test_manifest_filed_under_wrong_kind_is_rejected(ctx):
    cache, src, rng = ctx
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer([]))
    d = cache.entry_dir("mask", art.key); wrong = cache.entry_dir("depth", art.key)
    wrong.parent.mkdir(parents=True); os.rename(d, wrong)
    assert "not filed under its own kind" in cache.verify(wrong)["error"] or "key mismatch" in cache.verify(wrong)["error"]


def test_protected_guard_runs_before_any_quarantine(ctx, monkeypatch):
    cache, src, rng = ctx
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer([]))
    d = cache.entry_dir("mask", art.key); os.chmod(d / "run.json", 0o644); (d / "run.json").write_text("corrupt")
    from travelstudio.vfx import protect
    monkeypatch.setattr(protect, "is_protected", lambda p: True)
    for call in (lambda: cache.get_or_create("mask", src, rng, _an(), _producer([])), lambda: cache.load("mask", art.key),
                 lambda: cache.quarantine(d, "x")):
        with pytest.raises(A.CacheError, match="protected"):
            call()
    assert d.exists() and (d / "run.json").read_text() == "corrupt"    # nothing moved or repaired


def test_quarantine_refuses_paths_outside_the_cache(ctx, tmp_path):
    cache, *_ = ctx
    victim = tmp_path / "FINAL"; victim.mkdir(); (victim / "x.mov").write_text("keep")
    with pytest.raises(A.CacheError, match="not an entry of this cache"):
        cache.quarantine(victim, "test")
    assert (victim / "x.mov").read_text() == "keep"


def test_concurrent_producers_publish_once(ctx):
    import threading
    cache, src, rng = ctx; calls = []; res = []
    def run():
        res.append(cache.get_or_create("mask", src, rng, _an(), _producer(calls)))
    ts = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(calls) == 1 and sum(1 for _, hit in res if not hit) == 1 and len({a.key for a, _ in res}) == 1


def test_size_report_and_entries_are_read_only(ctx):
    cache, src, rng = ctx
    cache.get_or_create("mask", src, rng, _an(), _producer([]))
    rep = cache.size_report()
    assert rep["kinds"]["mask"]["entries"] == 1 and rep["total_bytes"] > 0


def test_hit_verifies_the_callers_file_when_paths_differ(tmp_path):
    """an entry made from file X must not be served to a caller whose file Y merely CLAIMS X's digest"""
    import shutil
    v = make_video(tmp_path / "x.mp4", seed=1)
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None); rng = S.validate_range(src, 0, 10)
    cache.get_or_create("mask", src, rng, _an(), _producer([]))
    y = tmp_path / "y.mp4"; shutil.copy(v, y); _flip_byte_same_size(y)
    claim = S.probe(y, catalog=None).model_copy(update={"sha256": src.sha256, "sha256_origin": "catalog"})
    with pytest.raises(A.SourceIntegrityError):
        cache.get_or_create("mask", claim, rng, _an(), _producer([]))
    assert cache.load("mask", A.cache_key("mask", src.sha256, rng, _an())) is not None   # the good entry is kept
    ok = S.probe(tmp_path / "x.mp4", catalog=None)
    z = tmp_path / "z.mp4"; shutil.copy(v, z)                                            # identical copy: a hit is fine
    _, hit = cache.get_or_create("mask", S.probe(z, catalog=None), rng, _an(), _producer([]))
    assert hit and ok.sha256 == src.sha256


# ---------------------------------------------------------------------------------------------------------------
# E2-C: immutable content-verified source snapshot
def test_producer_reads_an_immutable_verified_clone(tmp_path):
    v = make_video(tmp_path / "s.mp4")
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None); seen = {}

    def produce(tmp, snap):
        p = Path(snap.path)
        seen["path"] = p; seen["sha"] = A.sha256_file(p)
        with pytest.raises(PermissionError):
            open(p, "r+b")                                          # read-only + uchg: cannot be modified
        return _producer([])(tmp)
    art, _ = cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), produce)
    assert seen["path"] != v.resolve() and seen["sha"] == src.sha256
    assert art.source.path == str(v.resolve())                      # provenance stays the original
    assert art.source_consistency.mode == "apfs_clone" and art.source_consistency.snapshot_sha256 == src.sha256
    assert cache.stale_snapshots() == [] and not seen["path"].exists()


def test_analysed_bytes_stay_stable_when_the_original_is_rewritten(tmp_path):
    """the original changes mid-job: the producer still reads the verified bytes, and the job is not published"""
    v = make_video(tmp_path / "s.mp4")
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None); shas = []

    def produce(tmp, snap):
        shas.append(A.sha256_file(Path(snap.path)))
        _flip_byte_same_size(v)
        shas.append(A.sha256_file(Path(snap.path)))
        return _producer([])(tmp)
    with pytest.raises(A.SourceIntegrityError, match="changed during processing"):
        cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), produce)
    assert shas == [src.sha256, src.sha256] and A.sha256_file(v) != src.sha256
    assert not cache.entries() and cache.stale_snapshots() == [] and cache.stale_tmp_dirs() == []


def test_fallback_mode_is_recorded_when_cloning_is_impossible(tmp_path, monkeypatch):
    v = make_video(tmp_path / "s.mp4")
    monkeypatch.setattr(A, "_clonefile", lambda a, b: False)
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None); seen = {}

    def produce(tmp, snap):
        seen["path"] = snap.path
        return _producer([])(tmp)
    art, _ = cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), produce)
    assert seen["path"] == src.path and art.source_consistency.mode == "verified_original"
    assert "not excluded" in art.source_consistency.note


def test_snapshot_removed_after_producer_failure(tmp_path):
    v = make_video(tmp_path / "s.mp4")
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None)

    def boom(tmp, snap):
        raise RuntimeError("model crashed")
    with pytest.raises(RuntimeError):
        cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), boom)
    assert cache.stale_snapshots() == [] and cache.stale_tmp_dirs() == [] and v.exists()


def test_protection_level_is_recorded_honestly(tmp_path, monkeypatch):
    v = make_video(tmp_path / "s.mp4")
    def no_uchg(path, flags):
        raise OSError("not permitted")
    monkeypatch.setattr(A.os, "chflags", no_uchg)
    cache = A.SceneCache(tmp_path / "cache"); src = S.probe(v, catalog=None)
    art, _ = cache.get_or_create("mask", src, S.validate_range(src, 0, 10), _an(), lambda tmp, snap: _producer([])(tmp))
    assert art.source_consistency.mode == "apfs_clone" and art.source_consistency.protection == "read_only"
    assert "uchg flag could not be set" in art.source_consistency.note


def test_one_argument_producer_is_recorded_as_weaker_mode(ctx):
    cache, src, rng = ctx
    art, _ = cache.get_or_create("mask", src, rng, _an(), _producer([]))          # one-argument callback
    assert art.source_consistency.mode == "verified_original" and "one-argument" in art.source_consistency.note
