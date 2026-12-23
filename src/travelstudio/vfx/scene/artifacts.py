"""E2-B scene-artifact contract and content-addressed cache.

An artifact is the result of ONE analysis (camera / mask / depth / calibration) of ONE source range. Its directory holds
the output files (PNG/NPY/NPZ/JSON/CSV - never large arrays in SQLite) and `artifact.json`, the manifest.

Cache key = sha256 of the canonical JSON of every input that can change the OUTPUT BYTES:
  source sha256 + frame range (first, count, timebase) + analyser name/version + checkpoint (repo, revision, weights
  sha256, config sha256) + parameters + preprocessing + `dependencies` (runner code hash, library versions, and any
  catalog- or calibration-derived value the analysis consumes, e.g. the metadata focal length used by calibration).
Descriptive metadata that does NOT change the outputs (device/lens/recording mode/calibration status in `camera`) is a
snapshot, fingerprinted, and must be re-resolved by consumers (producers.current_camera_meta) - it never silently
invalidates unrelated artifacts and is never trusted as current.
Any change in a key input gives a new key (a new directory); nothing is overwritten in place.

Source integrity (E2-B correction A, E2-C snapshot): every job analyses an IMMUTABLE CONTENT-VERIFIED SNAPSHOT of the
source - an APFS clone (copy-on-write: no data copied, no extra space while the original is unchanged) made read-only
and user-immutable (chflags uchg), hashed once, and required to equal the claimed sha256. Producers read ONLY the
snapshot, so the analysed bytes ARE the recorded identity from the first decoded frame to the publish, whatever
happens to the original meanwhile. In addition the original's stat fingerprint (size, mtime, inode, ctime) must be
unchanged at publish (fail closed: a source edited during the job is not published under its path).
Residual threat model: (1) a process running as the SAME user can clear the uchg flag and rewrite the snapshot - this
is detectable only by re-hashing the snapshot, which is not repeated at publish; protection against a hostile same-user
process is out of scope; root likewise. (2) When the cache is on a volume that cannot clone the source (different
volume / non-APFS), mode falls back to "verified_original" (hash before, fingerprint + hash after; a rewrite between the
last hash and the rename is NOT excluded) and the artifact records that weaker mode. (3) The clone shares blocks with
the original only until either changes; a later edit of the original makes the (short-lived) clone hold the old blocks.

Atomicity: a producer writes into `<cache>/.tmp-<key>-<nonce>/`. The manifest is written LAST, then the directory is
renamed to `<cache>/<kind>/<key[:2]>/<key>/` in one `os.rename`. An interrupted job leaves only a `.tmp-*` directory,
which is never read as a valid entry.

Validation on every load (correction C): manifest schema; key recomputed from the manifest equals the directory name
and the entry sits under its own kind; every REQUIRED output role for the kind is declared, no unknown role; output
paths are relative and confined to the entry (no `..`, no absolute paths, no symlinks anywhere in the entry); every
file in the entry belongs to exactly one declared output (undeclared files are rejected); each output matches its
sha256, size and file count, and frame sequences hold exactly range.count files; the source fingerprint still matches
(stale), with a content re-hash when the fast fingerprint differs (`full=True` always re-hashes).
An invalid entry is moved to `<cache>/quarantine/` (kept for inspection) - only after the protected-path guard has
passed and only if the entry resolves inside this cache; never silently reused or deleted. All mutations of one key
(load-with-quarantine, produce, publish) hold an exclusive per-key lock.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from travelstudio.vfx.paths import vfx_root

SCHEMA = "scene_artifact@2"
# required / optional output roles per kind; sequence roles must hold exactly range.count files
REQUIRED_ROLES = {"camera": {"report", "trajectory", "homographies", "tracks", "anchored_homographies", "complementary_homographies"}, "mask": {"masks", "runner_log"},
                  "depth": {"depth_png16", "depth_raw", "runner_log"}, "calibration": {"calibration"},
                  "matte_refined": {"mattes", "refine_log"}}
OPTIONAL_ROLES = {"camera": {"independent_motion_map", "independent_motion_map_preview", "anchored_fit_log"}, "mask": set(), "depth": set(),
                  "calibration": set(), "matte_refined": set()}
SEQUENCE_ROLES = {"masks", "depth_png16", "depth_raw", "mattes"}
MANIFEST = "artifact.json"
RESERVED = {MANIFEST, "QUARANTINE_REASON.txt"}
Kind = Literal["camera", "mask", "depth", "calibration", "matte_refined"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(p: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


class SourceRef(BaseModel):
    file: str                                   # original filename
    path: str                                   # absolute path at analysis time (read-only)
    sha256: str
    size: int
    mtime_ns: int
    frames_total: int                           # counted packets of the video stream
    timebase: str                               # r_frame_rate, e.g. "30000/1001"
    width: int                                  # DISPLAY size (after rotation)
    height: int
    rotation: int = 0
    transfer: Optional[str] = None              # e.g. bt709 / arib-std-b67 (HLG)
    vfr: bool = False
    inode: Optional[int] = None                 # fast fingerprint (with size, mtime_ns, ctime_ns); NOT part of the key
    ctime_ns: Optional[int] = None
    sha256_origin: str = "computed"             # computed | catalog (a catalog digest is re-verified before publishing)


class RangeRef(BaseModel):
    first: int
    count: int
    timebase: str
    anchor_sha256: dict = Field(default_factory=dict)   # {"first": .., "last": ..}: decoded-frame hashes (alignment check)


class CheckpointRef(BaseModel):
    repo: str
    revision: str
    sha256: str                                 # weights (model.safetensors)
    config_sha256: Optional[str] = None         # sha256 over the snapshot's *.json (model + processor configuration)


class AnalyzerRef(BaseModel):
    name: str
    version: str
    checkpoint: Optional[CheckpointRef] = None
    params: dict = Field(default_factory=dict)
    preprocessing: dict = Field(default_factory=dict)   # decode scale, pixel format, colour transform ...
    dependencies: dict = Field(default_factory=dict)    # runner code hash, library versions, catalog/calibration inputs


class CameraMeta(BaseModel):
    device: str = "unknown"
    model: str = ""
    lens: str = ""
    focal_35mm_metadata: Optional[float] = None         # as recorded by the camera (may describe the PHOTO frame)
    recording_mode: str = ""                            # device|lens|WxH|rotation|fps
    calibration: dict = Field(default_factory=lambda: {"status": "unknown"})
    snapshot_note: str = "descriptive snapshot at analysis time; re-resolve with producers.current_camera_meta()"
    meta_fingerprint: str = ""                          # sha256 of the fields above (drift detection)


def camera_fingerprint(c: "CameraMeta") -> str:
    d = c.model_dump(exclude={"meta_fingerprint", "snapshot_note"})
    return hashlib.sha256(canonical(d).encode()).hexdigest()


class OutputRef(BaseModel):
    role: str                                   # e.g. "report", "tracks", "masks", "depth_raw"
    path: str                                   # relative to the artifact directory (file or directory)
    sha256: str                                 # file hash, or for a directory the hash of sorted (name, sha256)
    bytes: int
    files: int = 1
    format: str = ""


class Performance(BaseModel):
    runtime_s: float
    peak_rss_mb: Optional[float] = None
    mps_peak_mb: Optional[float] = None
    swap_mb_before: Optional[float] = None
    swap_mb_after: Optional[float] = None
    device: str = "cpu"


class SourceConsistency(BaseModel):
    mode: str                                   # apfs_clone | verified_original
    protection: str = ""                        # read_only+uchg | read_only (uchg could not be set) | none
    snapshot_sha256: Optional[str] = None       # hash of the bytes actually analysed
    original_fingerprint_unchanged: bool = True
    note: str = ""


class SceneArtifact(BaseModel):
    schema_: str = Field(SCHEMA, alias="schema")
    kind: Kind
    key: str
    created: str = Field(default_factory=_now)
    source: SourceRef
    range: RangeRef
    analyzer: AnalyzerRef
    camera: CameraMeta = Field(default_factory=CameraMeta)
    outputs: list[OutputRef] = Field(default_factory=list)
    confidence: Optional[float] = None          # 0..1, evidence-based (see `uncertainty` for the measured basis)
    uncertainty: dict = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    performance: Optional[Performance] = None
    env: dict = Field(default_factory=dict)
    source_consistency: Optional[SourceConsistency] = None

    model_config = {"populate_by_name": True}


class CacheError(RuntimeError):
    pass


class SourceIntegrityError(CacheError):
    """The source bytes do not match the identity an artifact would be stored under, or changed during processing."""


_LIBC = None


def _clonefile(src: Path, dst: Path) -> bool:
    """APFS clonefile(2): True on success, False if the volume cannot clone (caller falls back)."""
    global _LIBC
    import ctypes
    if _LIBC is None:
        _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    return _LIBC.clonefile(os.fsencode(src), os.fsencode(dst), ctypes.c_int(0)) == 0


class Snapshot:
    """Context manager: an immutable, content-verified snapshot of `source` (see module docstring)."""

    def __init__(self, source: "SourceRef", root: Path, allow_fallback: bool = True, use_clone: bool = True):
        self.source, self.root, self.allow_fallback, self.use_clone = source, root, allow_fallback, use_clone
        self.fallback_note = "no clone possible"
        self.dir = None; self.ref = None; self.mode = None; self.fp0 = None; self.protection = "none"

    def __enter__(self):
        import stat as _st
        p = Path(self.source.path)
        if not p.is_file():
            raise SourceIntegrityError(f"source missing: {p}")
        self.fp0 = stat_fingerprint(p)
        self.dir = self.root / ".snapshots" / uuid.uuid4().hex
        self.dir.mkdir(parents=True)
        self._lockfh = open(self.dir / ".lock", "w")              # held for the job's life (retention probe)
        fcntl.flock(self._lockfh, fcntl.LOCK_EX)
        snap = self.dir / p.name
        if not self.use_clone:
            self.fallback_note = "producer callback does not accept the snapshot (one-argument API)"
        if self.use_clone and _clonefile(p, snap):
            os.chmod(snap, 0o444)
            try:
                os.chflags(snap, _st.UF_IMMUTABLE)
                self.protection = "read_only+uchg"
            except OSError:
                self.protection = "read_only"        # recorded as such: NOT claimed immutable
            got = sha256_file(snap)
            if got != self.source.sha256:
                self._cleanup()
                raise SourceIntegrityError(f"source {p.name} bytes hash to {got[:12]}, not the identity "
                                           f"{self.source.sha256[:12]} ({self.source.sha256_origin}); refusing to analyse")
            self.mode = "apfs_clone"; self.ref = self.source.model_copy(update={"path": str(snap)}); self.sha = got
        else:
            if not self.allow_fallback:
                self._cleanup()
                raise SourceIntegrityError(f"cannot clone {p.name} into {self.root} (different volume?) and fallback is off")
            self.fp0 = verify_source_bytes(self.source)
            self.mode = "verified_original"; self.ref = self.source; self.sha = self.source.sha256
        return self

    def finish(self) -> "SourceConsistency":
        """Fail closed if the ORIGINAL changed during the job; returns the consistency record."""
        if self.mode == "apfs_clone":
            fp = stat_fingerprint(Path(self.source.path))
            if fp != self.fp0:
                raise SourceIntegrityError(f"source {self.source.file} changed during processing (stat {self.fp0} -> {fp}); "
                                           "result discarded")
            return SourceConsistency(mode="apfs_clone", snapshot_sha256=self.sha, protection=self.protection,
                                     note="analysed bytes = clone verified against the identity"
                                          + (" (read-only + user-immutable)" if self.protection == "read_only+uchg"
                                             else " (read-only only: the uchg flag could not be set)"))
        verify_source_bytes(self.source, expect_fp=self.fp0)
        return SourceConsistency(mode="verified_original", snapshot_sha256=self.sha, protection="none",
                                 note=self.fallback_note + ": hash before + fingerprint/hash after; a rewrite between the "
                                      "last check and the publish is not excluded")

    def _cleanup(self):
        import stat as _st
        if getattr(self, "_lockfh", None):
            fcntl.flock(self._lockfh, fcntl.LOCK_UN); self._lockfh.close(); self._lockfh = None
        if self.dir and self.dir.exists():
            for f in self.dir.iterdir():
                try:
                    os.chflags(f, 0)
                except OSError:
                    pass
                os.chmod(f, 0o644); f.unlink()
            self.dir.rmdir()

    def __exit__(self, *exc):
        self._cleanup()
        return False


def stat_fingerprint(p: Path) -> tuple:
    st = os.stat(p)
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns)


def verify_source_bytes(source: "SourceRef", expect_fp: Optional[tuple] = None) -> tuple:
    """Full re-hash of the source; raises SourceIntegrityError unless the bytes ARE source.sha256 (and, when given,
    the stat fingerprint is unchanged). Returns the fingerprint observed."""
    p = Path(source.path)
    if not p.is_file():
        raise SourceIntegrityError(f"source missing: {p}")
    fp = stat_fingerprint(p)
    if expect_fp is not None and fp != expect_fp:
        raise SourceIntegrityError(f"source {p.name} changed during processing (stat {expect_fp} -> {fp}); result discarded")
    got = sha256_file(p)
    if got != source.sha256:
        raise SourceIntegrityError(f"source {p.name} bytes hash to {got[:12]}, not the identity {source.sha256[:12]} "
                                   f"({source.sha256_origin}); refusing to store an artifact under the wrong source")
    if stat_fingerprint(p) != fp:
        raise SourceIntegrityError(f"source {p.name} changed while being hashed")
    return fp


def cache_key(kind: str, source_sha256: str, rng: RangeRef | dict, analyzer: AnalyzerRef | dict) -> str:
    r = rng.model_dump() if isinstance(rng, BaseModel) else dict(rng)
    a = analyzer.model_dump() if isinstance(analyzer, BaseModel) else dict(analyzer)
    payload = {"schema": SCHEMA, "kind": kind, "source": source_sha256,
               "range": {"first": r["first"], "count": r["count"], "timebase": r["timebase"]},
               "analyzer": {"name": a["name"], "version": a["version"], "checkpoint": a.get("checkpoint"),
                            "params": a.get("params", {}), "preprocessing": a.get("preprocessing", {}),
                            "dependencies": a.get("dependencies", {})}}
    return hashlib.sha256(canonical(payload).encode()).hexdigest()


def dir_digest(d: Path) -> tuple[str, int, int]:
    h = hashlib.sha256(); total = 0; n = 0
    for p in sorted(x for x in d.rglob("*") if x.is_file() or x.is_symlink()):
        if p.is_symlink():
            raise CacheError(f"symlink inside output directory: {p}")
        h.update(p.relative_to(d).as_posix().encode()); h.update(sha256_file(p).encode()); total += p.stat().st_size; n += 1
    return h.hexdigest(), total, n


def check_confined(rel: str) -> None:
    r = Path(rel)
    if not rel or r.is_absolute() or ".." in r.parts or rel in RESERVED:
        raise CacheError(f"output path {rel!r} is not confined to the entry")


def output_ref(base: Path, rel: str, role: str, fmt: str = "") -> OutputRef:
    check_confined(rel)
    p = base / rel
    if p.is_symlink():
        raise CacheError(f"output {rel} is a symlink")
    if p.is_dir():
        dg, size, n = dir_digest(p)
        return OutputRef(role=role, path=rel, sha256=dg, bytes=size, files=n, format=fmt)
    return OutputRef(role=role, path=rel, sha256=sha256_file(p), bytes=p.stat().st_size, files=1, format=fmt)


def env_info() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}


class SceneCache:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root is not None else vfx_root() / "e2" / "cache"

    def entry_dir(self, kind: str, key: str) -> Path:
        return self.root / kind / key[:2] / key

    # ---- validation -------------------------------------------------------------------------------------------
    def validate(self, d: Path, *, check_source: bool = True, full: bool = False, staging: bool = False) -> SceneArtifact:
        """Read-only. Raises CacheError (or SourceIntegrityError) describing the first problem found."""
        mf = d / MANIFEST
        if not mf.is_file():
            raise CacheError(f"{d}: no {MANIFEST} (incomplete entry)")
        try:
            art = SceneArtifact.model_validate_json(mf.read_text())
        except Exception as exc:
            raise CacheError(f"{d}: unreadable manifest: {exc}") from exc
        if art.schema_ != SCHEMA:
            raise CacheError(f"{d}: schema {art.schema_} != {SCHEMA}")
        k = cache_key(art.kind, art.source.sha256, art.range, art.analyzer)
        if k != art.key or (not staging and d.name != art.key):
            raise CacheError(f"{d}: key mismatch (manifest {art.key[:12]}, recomputed {k[:12]}, dir {d.name[:12]})")
        if not staging and (d.parent.parent.name != art.kind or d.parent.name != art.key[:2]):
            raise CacheError(f"{d}: entry is not filed under its own kind/key ({art.kind}/{art.key[:2]})")
        roles = [o.role for o in art.outputs]
        if len(set(roles)) != len(roles):
            raise CacheError(f"{d}: duplicate output roles {roles}")
        missing = REQUIRED_ROLES[art.kind] - set(roles)
        unknown = set(roles) - REQUIRED_ROLES[art.kind] - OPTIONAL_ROLES[art.kind]
        if missing:
            raise CacheError(f"{d}: required output role(s) not declared: {sorted(missing)}")
        if unknown:
            raise CacheError(f"{d}: unexpected output role(s): {sorted(unknown)}")
        droot = d.resolve(); declared: list[Path] = []
        for o in art.outputs:
            rel = Path(o.path)
            if rel.is_absolute() or ".." in rel.parts or o.path in RESERVED or not o.path:
                raise CacheError(f"{d}: output path {o.path!r} is not confined to the entry")
            p = d / rel
            if p.is_symlink():
                raise CacheError(f"{d}: output {o.path} is a symlink")
            if not p.exists():
                raise CacheError(f"{d}: output {o.path} missing")
            if droot not in p.resolve().parents:
                raise CacheError(f"{d}: output {o.path} resolves outside the entry")
            ref = output_ref(d, o.path, o.role)
            if ref.sha256 != o.sha256 or ref.bytes != o.bytes or ref.files != o.files:
                raise CacheError(f"{d}: output {o.path} corrupted (sha/size/file count differ from the manifest)")
            if o.role in SEQUENCE_ROLES and o.files != art.range.count:
                raise CacheError(f"{d}: sequence {o.path} holds {o.files} files, range has {art.range.count} frames")
            declared.append(p)
        for f in d.rglob("*"):
            if f.is_symlink():
                raise CacheError(f"{d}: symlink in entry: {f.relative_to(d)}")
            if f.is_dir():
                continue
            rel = f.relative_to(d).as_posix()
            if rel in RESERVED:
                continue
            if not any(f == p or p in f.parents for p in declared):
                raise CacheError(f"{d}: undeclared file in entry: {rel}")
        if check_source:
            sp = Path(art.source.path)
            if not sp.is_file():
                raise CacheError(f"{d}: STALE - source {sp} missing")
            fp = stat_fingerprint(sp)
            same = fp[0] == art.source.size and fp[1] == art.source.mtime_ns and \
                (art.source.inode is None or fp[2] == art.source.inode) and \
                (art.source.ctime_ns is None or fp[3] == art.source.ctime_ns)
            if full or not same:
                if sha256_file(sp) != art.source.sha256:            # verify by content
                    raise CacheError(f"{d}: STALE - source {sp.name} content changed since analysis")
        return art

    def quarantine(self, d: Path, why: str) -> Optional[Path]:
        """Move an invalid entry aside. Guarded: never touches anything outside this cache's kind directories or under
        a protected path. Returns None if the entry already disappeared (another process quarantined it)."""
        self._refuse_unsafe_root()
        root = self.root.resolve()
        try:
            rd = d.resolve(strict=True)
        except FileNotFoundError:
            return None
        if root not in rd.parents or rd.parent.parent.parent != root or rd.parent.parent.name not in REQUIRED_ROLES:
            raise CacheError(f"refusing to quarantine {rd}: not an entry of this cache ({root})")
        from travelstudio.vfx import protect
        if protect.is_protected(rd):
            raise CacheError(f"refusing to quarantine a protected path: {rd}")
        q = root / "quarantine" / f"{rd.name}-{time.time_ns()}"
        q.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(rd, q)
        except FileNotFoundError:
            return None
        (q / "QUARANTINE_REASON.txt").write_text(why + "\n")
        return q

    @contextmanager
    def _lock(self, key: str):
        ld = self.root / ".locks"; ld.mkdir(parents=True, exist_ok=True)
        with open(ld / f"{key}.lock", "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def load(self, kind: str, key: str, *, check_source: bool = True) -> Optional[SceneArtifact]:
        """Validated load; an invalid entry is quarantined (guarded) and None returned."""
        self._refuse_unsafe_root()
        d = self.entry_dir(kind, key)
        if not d.exists():
            return None
        with self._lock(key):
            if not d.exists():
                return None
            try:
                return self.validate(d, check_source=check_source)
            except CacheError as exc:
                self.quarantine(d, str(exc))
                return None

    # ---- production -------------------------------------------------------------------------------------------
    def get_or_create(self, kind: Kind, source: SourceRef, rng: RangeRef, analyzer: AnalyzerRef,
                      produce: Callable[[Path], dict], *, camera: Optional[CameraMeta] = None) -> tuple[SceneArtifact, bool]:
        """Return (artifact, cache_hit). `produce(tmp_dir)` writes the outputs into tmp_dir and returns a dict with
        keys: outputs [(rel, role, fmt)], confidence, uncertainty, limitations, failures, performance, range_anchor.
        The protected-path guard runs FIRST (before any load that could quarantine). `produce(tmp, snap)` receives
        the immutable snapshot SourceRef and must read only `snap.path` (one-argument producers are still accepted)."""
        self._refuse_unsafe_root()
        key = cache_key(kind, source.sha256, rng, analyzer)
        with self._lock(key):
            final = self.entry_dir(kind, key)
            if final.exists():
                try:
                    art = self.validate(final)
                    if Path(art.source.path).resolve() != Path(source.path).resolve():
                        # same claimed digest, different file: the CALLER's bytes must be that digest too
                        verify_source_bytes(source)
                    return art, True
                except SourceIntegrityError:
                    raise                                # the caller's file is wrong, the entry may be fine: keep it
                except CacheError as exc:
                    self.quarantine(final, str(exc))
            import inspect
            two_args = len(inspect.signature(produce).parameters) >= 2
            # a one-argument producer never receives the clone: run it in the (recorded) weaker verified_original mode
            with Snapshot(source, self.root, use_clone=two_args) as snap:
                tmp = self.root / f".tmp-{key}-{uuid.uuid4().hex[:8]}"
                tmp.mkdir(parents=True)
                try:
                    res = produce(tmp, snap.ref) if two_args else produce(tmp)
                    rr = rng.model_copy(update={"anchor_sha256": res.get("range_anchor", rng.anchor_sha256)})
                    cam = (camera or CameraMeta()).model_copy()
                    cam.meta_fingerprint = camera_fingerprint(cam)
                    consistency = snap.finish()              # fail closed if the ORIGINAL changed during the job
                    art = SceneArtifact(kind=kind, key=key, source=source, range=rr, analyzer=analyzer, camera=cam,
                                        outputs=[output_ref(tmp, rel, role, fmt) for rel, role, fmt in res["outputs"]],
                                        confidence=res.get("confidence"), uncertainty=res.get("uncertainty", {}),
                                        limitations=res.get("limitations", []), failures=res.get("failures", []),
                                        performance=Performance(**res["performance"]) if res.get("performance") else None,
                                        env=env_info(), source_consistency=consistency)
                    mf = tmp / MANIFEST
                    mf.write_text(art.model_dump_json(by_alias=True, indent=1))   # manifest LAST
                    with open(mf, "rb") as fh:
                        os.fsync(fh.fileno())
                    checked = self.validate(tmp, check_source=False, staging=True)  # nothing invalid is ever published
                    if snap.mode == "verified_original":
                        verify_source_bytes(source, expect_fp=snap.fp0)          # weaker mode: last check before rename
                    final.parent.mkdir(parents=True, exist_ok=True)
                    self._refuse_unsafe_root()
                    try:
                        os.rename(tmp, final)
                    except OSError:
                        if final.exists():               # someone else published (lock bypassed): keep a valid one
                            shutil.rmtree(tmp, ignore_errors=True)
                            return self.validate(final), True
                        raise
                    return checked, False
                except BaseException:
                    shutil.rmtree(tmp, ignore_errors=True)   # an interrupted job leaves no apparently valid entry
                    raise

    # ---- read-only inspection -----------------------------------------------------------------------------------
    def entries(self, kind: Optional[str] = None) -> list[Path]:
        kinds = [kind] if kind else sorted(REQUIRED_ROLES)
        out = []
        for k in kinds:
            kd = self.root / k
            if kd.is_dir():
                out += sorted(p for p in kd.glob("??/*") if p.is_dir())
        return out

    def find(self, prefix: str) -> list[Path]:
        return [p for p in self.entries() if p.name.startswith(prefix)]

    def verify(self, d: Path, *, full: bool = True) -> dict:
        """Read-only integrity report of one entry (never quarantines or writes)."""
        try:
            art = self.validate(d, check_source=True, full=full)
            return {"entry": str(d), "ok": True, "kind": art.kind, "key": art.key, "source": art.source.file,
                    "range": [art.range.first, art.range.count, art.range.timebase], "outputs": len(art.outputs),
                    "full_source_hash": full}
        except CacheError as exc:
            return {"entry": str(d), "ok": False, "error": str(exc)}

    # ---- retention: PROPOSAL ONLY (dry run; there is deliberately no deletion code path) -------------------------
    RETENTION_PROPOSAL = {"quarantine_days": 30, "tmp_and_snapshot_hours": 24, "reproducible_days_unreferenced": 90,
                          "reproducible_soft_cap_gb": 20, "legacy": "migrate-or-delete only after owner review"}

    def pins(self) -> dict:
        """Production dependencies: PINS.json (key -> reason), written only by a future promotion step."""
        p = self.root / "PINS.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def retention_plan(self, now: Optional[float] = None) -> dict:
        """Read-only classification of every cache item into: protected (pinned production dependency), reproducible
        (valid, regenerable), failed_or_superseded (quarantine, stale tmp/snapshots, invalid, or an older version of a
        newer valid entry for the same kind+source+range+analyzer name), legacy (other schema). Reports what WOULD
        become eligible under RETENTION_PROPOSAL; deletes nothing."""
        now = now or time.time(); pins = self.pins(); P = self.RETENTION_PROPOSAL
        items: list[dict] = []; groups: dict = {}
        for d in self.entries():
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()); age_d = (now - d.stat().st_mtime) / 86400
            rec = {"entry": str(d), "key": d.name, "kind": d.parent.parent.name, "bytes": size, "age_days": round(age_d, 1)}
            if d.name in pins:                             # pins FIRST: a pinned entry is protected whatever its state
                v = self.verify(d, full=False)
                items.append({**rec, "class": "protected", "why": pins[d.name], "valid": v["ok"],
                              **({} if v["ok"] else {"problem": v["error"][:200]})}); continue
            try:
                raw = json.loads((d / MANIFEST).read_text())
            except Exception as exc:
                items.append({**rec, "class": "failed_or_superseded", "why": f"unreadable manifest: {exc}"}); continue
            if raw.get("schema") != SCHEMA:
                items.append({**rec, "class": "legacy", "why": f"schema {raw.get('schema')}", "created": raw.get("created")}); continue
            v = self.verify(d, full=False)
            rec["created"] = raw.get("created")
            if not v["ok"]:
                items.append({**rec, "class": "failed_or_superseded", "why": v["error"][:200]}); continue
            g = (raw["kind"], raw["source"]["sha256"], raw["range"]["first"], raw["range"]["count"], raw["analyzer"]["name"])
            groups.setdefault(g, []).append((raw.get("created") or "", rec))
            items.append({**rec, "class": "reproducible", "why": "valid; regenerable from source + recorded analyzer"})
        for g, lst in groups.items():                      # older valid versions of the same analysis are superseded
            for _, rec in sorted(lst, key=lambda x: x[0])[:-1]:
                rec_i = next(i for i in items if i["entry"] == rec["entry"])
                rec_i.update({"class": "failed_or_superseded", "why": "superseded by a newer valid entry for the same "
                              "kind/source/range/analyzer"})
        for q in sorted((self.root / "quarantine").iterdir()) if (self.root / "quarantine").is_dir() else []:
            items.append({"entry": str(q), "class": "failed_or_superseded", "why": "quarantined",
                          "bytes": sum(f.stat().st_size for f in q.rglob("*") if f.is_file()),
                          "age_days": round((now - q.stat().st_mtime) / 86400, 1)})
        for t in self.stale_tmp_dirs() + self.stale_snapshots():
            items.append({"entry": str(t), "class": "failed_or_superseded", "why": "interrupted job leftover",
                          "bytes": sum(f.stat().st_size for f in t.rglob("*") if f.is_file()),
                          "age_days": round((now - t.stat().st_mtime) / 86400, 2), "locked": self._locked_now(t)})
        def eligible(i):
            if i["class"] == "failed_or_superseded":
                if i["why"] == "interrupted job leftover":
                    return i["age_days"] >= P["tmp_and_snapshot_hours"] / 24 and not i.get("locked")
                return i["age_days"] >= P["quarantine_days"]
            return False                                   # protected never; legacy only after owner review
        for i in items:
            i["would_be_eligible"] = eligible(i)
        # reproducible: only while the cache is above the soft cap, oldest first (depth_raw-heavy first at equal age)
        total = sum(i.get("bytes", 0) for i in items); cap = P["reproducible_soft_cap_gb"] * 1e9
        over = total - sum(i["bytes"] for i in items if i["would_be_eligible"]) - cap
        for i in sorted((x for x in items if x["class"] == "reproducible" and x["age_days"] >= P["reproducible_days_unreferenced"]),
                        key=lambda x: (-x["age_days"], -x["bytes"])):
            if over <= 0:
                break
            i["would_be_eligible"] = True; over -= i["bytes"]
        summ: dict = {}
        for i in items:
            c = summ.setdefault(i["class"], {"items": 0, "bytes": 0, "would_be_eligible": 0, "eligible_bytes": 0})
            c["items"] += 1; c["bytes"] += i.get("bytes", 0)
            if i["would_be_eligible"]:
                c["would_be_eligible"] += 1; c["eligible_bytes"] += i.get("bytes", 0)
        return {"dry_run": True, "deletes": 0, "proposal": P, "summary": summ, "items": items, "total_bytes": total,
                "over_soft_cap": total > cap,
                "note": "PROPOSAL ONLY: nothing is deleted; no deletion command exists until the owner approves a policy"}

    def _locked_now(self, path: Path) -> bool:
        """True if a job currently holds the lock of the key this leftover belongs to (non-blocking probe)."""
        name = path.name
        if path.parent.name == ".snapshots":
            lf = path / ".lock"                            # a running job holds its snapshot's own lock
        else:
            key = name[5:69] if name.startswith(".tmp-") else None
            if not key:
                return False
            lf = self.root / ".locks" / f"{key}.lock"
        if not lf.exists():
            return False
        with open(lf, "r") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh, fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                return True

    def size_report(self) -> dict:
        rep: dict = {"root": str(self.root), "kinds": {}, "quarantine_bytes": 0, "tmp_dirs": len(self.stale_tmp_dirs())}
        for k in sorted(REQUIRED_ROLES):
            es = self.entries(k)
            rep["kinds"][k] = {"entries": len(es), "bytes": sum(f.stat().st_size for e in es for f in e.rglob("*") if f.is_file())}
        q = self.root / "quarantine"
        if q.is_dir():
            rep["quarantine_bytes"] = sum(f.stat().st_size for f in q.rglob("*") if f.is_file())
        rep["total_bytes"] = sum(v["bytes"] for v in rep["kinds"].values()) + rep["quarantine_bytes"]
        return rep

    def _refuse_unsafe_root(self) -> None:
        from travelstudio.vfx import protect
        r = self.root.resolve()
        if protect.is_protected(r):
            raise CacheError(f"refusing to write a scene cache under a protected path: {r}")

    def stale_tmp_dirs(self) -> list[Path]:
        return sorted(self.root.glob(".tmp-*")) if self.root.exists() else []

    def stale_snapshots(self) -> list[Path]:
        d = self.root / ".snapshots"
        return sorted(d.iterdir()) if d.is_dir() else []
