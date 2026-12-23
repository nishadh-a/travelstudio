"""Protected paths. Enforcement layers: chmod a-w + SHA256SUMS (freeze),
the Claude Code PreToolUse hook (reads this registry), and the adapters (refuse protected outputs/projects).
Paths compare on `key()` (NFD + casefold: APFS is case-insensitive); registry writes are serialised by a lock."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import tempfile
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from travelstudio.vfx.paths import vfx_root

DEFAULT_RESOLVE: list[str] = []     # list finished Resolve projects under "resolve_projects" in protected.json
REASONS = {"originals", "frozen_final", "approved_dependency", "approved"}
SUMS = "SHA256SUMS"


def registry_path() -> Path:
    return vfx_root() / "protected.json"


def load() -> dict:
    p = registry_path()
    if not p.exists():
        return {"schema_version": 1, "paths": [], "resolve_projects": list(DEFAULT_RESOLVE)}
    d = json.loads(p.read_text())
    if d.get("schema_version") != 1:
        raise ValueError(f"protected.json schema_version {d.get('schema_version')} unsupported")
    d.setdefault("paths", [])
    d.setdefault("resolve_projects", list(DEFAULT_RESOLVE))
    return d


def _save(d: dict) -> None:
    p = registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".protected.", suffix=".tmp", dir=p.parent)   # unique: no writer clobbers
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(d, indent=1))
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextmanager
def _registry_lock():
    """Blocking exclusive lock around a registry read-modify-write (another writer waits, never loses entries)."""
    lock = registry_path().with_name("protected.json.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _abs(path: Path | str) -> Path:
    # resolve(strict=False) follows symlinks of the existing prefix and normalises '..' for not-yet-existing tails,
    # so /tmp vs /private/tmp and nested new files compare correctly.
    return Path(path).expanduser().resolve()


def key(path: Path | str) -> str:
    """Comparison key of an absolute path: macOS volumes are case-insensitive and may hold either Unicode form, so
    compare NFD + casefold (over-blocking on a case-sensitive volume is acceptable)."""
    return unicodedata.normalize("NFD", str(path)).casefold()


def _under(k: str, base: str) -> bool:
    return k == base or k.startswith(base if base.endswith("/") else base + "/")


def add_path(path: Path, reason: str) -> None:
    if reason not in REASONS:
        raise ValueError(f"unknown reason {reason}")
    ap = str(_abs(path))
    with _registry_lock():
        d = load()
        if not any(key(_abs(e["path"])) == key(ap) for e in d["paths"]):
            d["paths"].append({"path": ap, "reason": reason, "added": datetime.now(timezone.utc).isoformat()})
            _save(d)


def is_protected(path: Path, registry: dict | None = None) -> bool:
    """`path` equals or lies inside a registered path."""
    d = load() if registry is None else registry
    k = key(_abs(path))
    return any(_under(k, key(_abs(e["path"]))) for e in d["paths"])


def contains_protected(path: Path, registry: dict | None = None) -> bool:
    """A registered path equals `path` or lies under it (moving/deleting `path` would move/delete it)."""
    d = load() if registry is None else registry
    k = key(_abs(path))
    return any(_under(key(_abs(e["path"])), k) for e in d["paths"])


def resolve_project_protected(name: str, registry: dict | None = None) -> bool:
    d = load() if registry is None else registry
    return name in d.get("resolve_projects", [])


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _files(d: Path) -> list[Path]:
    return sorted(x for x in d.rglob("*") if x.is_file() and x.relative_to(d).as_posix() != SUMS)


def seal(d: Path) -> dict:
    """Write SHA256SUMS and remove every write bit, WITHOUT registering (used on a staged copy that is registered under
    its final path and only then made visible - E2-D promotion)."""
    d = _abs(d)
    files = _files(d)
    (d / SUMS).write_text("".join(f"{_sha(f)}  {f.relative_to(d).as_posix()}\n" for f in files))
    make_readonly(d)
    return {"dir": str(d), "files": len(files)}


def freeze(d: Path, reason: str) -> dict:
    """Write SHA256SUMS, remove every write bit (files, subdirs, the dir itself), then register the dir."""
    d = _abs(d)
    if reason not in REASONS:
        raise ValueError(f"unknown reason {reason}")
    files = _files(d)
    (d / SUMS).write_text("".join(f"{_sha(f)}  {f.relative_to(d).as_posix()}\n" for f in files))
    make_readonly(d)
    add_path(d, reason)
    return {"dir": str(d), "files": len(files)}


_WBITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def _tree(d: Path) -> list[Path]:
    # deepest first, so a dir loses its write bit only after its children were changed
    return sorted(d.rglob("*"), key=lambda q: len(q.parts), reverse=True) + [d]


def make_readonly(d: Path) -> None:
    """Remove every write bit (files, subdirs, the dir itself) WITHOUT touching an existing SHA256SUMS."""
    for x in _tree(_abs(d)):
        if x.is_symlink():
            continue  # chmod would follow the link and change its target outside the package
        os.chmod(x, x.stat().st_mode & ~_WBITS)


def is_readonly(d: Path) -> bool:
    """True when no entry of the tree (symlinks skipped) carries any write bit."""
    return all(x.is_symlink() or not (x.stat().st_mode & _WBITS) for x in _tree(_abs(d)))


def check_frozen(d: Path) -> dict:
    """Compare a frozen dir against its SHA256SUMS: changed, missing and added files all make it not ok."""
    d = _abs(d)
    mism, missing, listed = [], [], set()
    for line in (d / SUMS).read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        rel = rel[1:] if rel.startswith("*") else rel     # shasum binary-mode marker
        while rel.startswith("./"):                        # `find . | shasum` writes ./path (both FINAL packages do)
            rel = rel[2:]
        listed.add(rel)
        f = d / rel
        if not f.exists():
            missing.append(rel)
        elif _sha(f) != h:
            mism.append(rel)
    extra = [f.relative_to(d).as_posix() for f in _files(d) if f.relative_to(d).as_posix() not in listed]
    return {"ok": not mism and not missing and not extra, "mismatched": mism, "missing": missing, "extra": extra}
