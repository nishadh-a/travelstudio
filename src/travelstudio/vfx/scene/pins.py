"""E2-D: promotion records and protects every scene-cache dependency of approved work.

A version lists its scene-cache dependencies in <version>/manifest/scene_deps.json (prototype_pin.record_scene_deps).
On promotion:
  1. check_scene_deps(): BEFORE anything is copied, every dependency must exist and pass a FULL verify (manifest, key,
     roles, confined declared outputs, output hashes, source content hash); otherwise the promotion is refused.
  2. pin(): after the approved copy exists, each entry is recorded in <cache>/PINS.json (key -> kind, purpose and every
     approved path that depends on it), registered in the protected-path registry as `approved_dependency` and made
     read-only. Retention never offers a pinned entry, quarantine refuses a protected one, and a cache hit still
     validates it (read-only entries are read, never written).
Cleanup stays disabled; this is the precondition the owner set for ever enabling it."""
from __future__ import annotations

import json
import os
import stat
import re
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from travelstudio.vfx import protect
from travelstudio.vfx.scene.artifacts import SceneCache


class SceneDepError(RuntimeError):
    pass


DEPS = Path("manifest") / "scene_deps.json"
_TEXT = {".json", ".py", ".jsx", ".md", ".txt", ".csv", ".yaml", ".yml"}
_KEY = re.compile(rb"[0-9a-f]{64}")


def read_deps(version_dir: Path) -> list:
    p = Path(version_dir) / DEPS
    return json.loads(p.read_text()) if p.is_file() else []


def referenced_cache_keys(version_dir: Path, cache: SceneCache) -> set:
    """64-hex strings in the version's text files that ARE scene-cache entry keys (sha256 strings of ordinary files
    never match an entry), plus keys of any path under the cache root."""
    found = set(); kinds = [d.name for d in cache.root.iterdir() if d.is_dir() and not d.name.startswith(".")] if cache.root.is_dir() else []
    for f in Path(version_dir).rglob("*"):
        if not f.is_file() or f.suffix.lower() not in _TEXT or f.stat().st_size > 20_000_000:
            continue
        for m in set(_KEY.findall(f.read_bytes())):
            k = m.decode()
            if any(cache.entry_dir(kd, k).is_dir() for kd in kinds):
                found.add(k)
    return found


_REF_FIELD = re.compile(r"(^key$|_key$|artifact$|artifact_key$|^coarse_mask$|^mask_artifact$)")


def structured_refs(version_dir: Path) -> set:
    """Scene-cache keys a version REFERENCES in structured form - any JSON field named key / *_key / *artifact (any
    nesting, any size) holding a 64-hex value - recognised from the version alone, whether or not the cache entry
    exists (a reference to a missing or quarantined entry must still be declared and then fails verification)."""
    out = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and _REF_FIELD.search(str(k)) and re.fullmatch(r"[0-9a-f]{64}", v):
                    out.add(v)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for f in Path(version_dir).rglob("*.json"):
        if f.name == "render.json" or f.parent.name == "_blender":
            continue                                   # manifests hold file hashes, not scene references
        try:
            walk(json.loads(f.read_text()))
        except (ValueError, UnicodeDecodeError):
            raise SceneDepError(f"{f} is not readable JSON: cannot prove which scene-cache entries it references")
    return out


def check_scene_deps(version_dir: Path, cache: Optional[SceneCache] = None, manifest=None) -> list:
    """Fail closed: (1) a declared dependency list must be bound into the COMPLETED version's manifest (an input ref
    with the same hash) - a list written or changed after completion is refused; (2) every scene-cache key referenced
    anywhere in the version's text files must be declared (a missing list is not "no dependencies"); (3) every declared
    dependency must exist and pass a FULL verify."""
    cache = cache or SceneCache(); version_dir = Path(version_dir)
    p = version_dir / DEPS
    deps = read_deps(version_dir)
    if p.is_file():
        from travelstudio.vfx.manifest import FileRef
        bound = manifest is not None and any(Path(r.path).resolve() == p.resolve() and r.sha256 == FileRef.of(p).sha256 for r in manifest.inputs)
        if not bound:
            raise SceneDepError(f"{DEPS} is not bound to the completed manifest (written or changed after mark_complete)")
    declared = {d["key"] for d in deps}
    undeclared = (structured_refs(version_dir) | referenced_cache_keys(version_dir, cache)) - declared
    if undeclared:
        raise SceneDepError(f"the version references scene-cache entries it does not declare in {DEPS}: {sorted(k[:12] for k in undeclared)}")
    out = []
    for d in deps:
        e = cache.entry_dir(d["kind"], d["key"])
        if not e.is_dir():
            raise SceneDepError(f"scene dependency {d['kind']}/{d['key'][:12]} is missing from the cache ({e})")
        v = cache.verify(e, full=True)
        if not v["ok"]:
            raise SceneDepError(f"scene dependency {d['kind']}/{d['key'][:12]} failed verification: {v['error']}")
        out.append({**d, "entry": str(e)})
    return out


def _readonly(d: Path) -> None:
    for p in sorted(d.rglob("*"), key=lambda x: -len(x.parts)) + [d]:
        m = p.stat().st_mode
        os.chmod(p, m & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _write_pins(cache: SceneCache, update) -> None:
    pf = cache.root / "PINS.json"
    with cache._lock("PINS"):
        pins = json.loads(pf.read_text()) if pf.is_file() else {}
        update(pins)
        tmp = pf.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(pins, indent=1)); os.replace(tmp, pf)


@contextmanager
def protecting(deps: list, approved_path: Path, cache: Optional[SceneCache] = None):
    """Hold every dependency's cache lock (no concurrent mutation), re-verify, PROTECT (registry + read-only) and record
    a PENDING pin BEFORE the caller makes the approval visible; on success the pin is finalised. On failure the entries
    stay protected (fail-safe over-protection) and the pin is marked aborted - never silently unprotected."""
    cache = cache or SceneCache(); approved_path = str(approved_path)
    with ExitStack() as st:
        for d in sorted(deps, key=lambda x: x["key"]):
            st.enter_context(cache._lock(d["key"]))
        for d in deps:
            v = cache.verify(Path(d["entry"]), full=True)
            if not v["ok"]:
                raise SceneDepError(f"scene dependency {d['key'][:12]} changed before protection: {v['error']}")
        for d in deps:
            protect.add_path(Path(d["entry"]), "approved_dependency"); _readonly(Path(d["entry"]))
        now = datetime.now(timezone.utc).isoformat()

        def mark(status):
            def u(pins):
                for d in deps:
                    rec = pins.get(d["key"]) or {"kind": d["kind"], "purpose": d.get("purpose", ""), "approved": [], "pinned_at": now}
                    rec.setdefault("status", {})[approved_path] = status
                    if status == "approved" and approved_path not in rec["approved"]:
                        rec["approved"].append(approved_path)
                    if status == "aborted" and approved_path in rec["approved"]:
                        rec["approved"].remove(approved_path)         # never claim an approval that is not visible
                    pins[d["key"]] = rec
            return u
        _write_pins(cache, mark("pending"))

        class _Ctx:
            finalized = False

            def finalize(self):
                _write_pins(cache, mark("approved")); self.finalized = True
        ctx = _Ctx()
        try:
            yield ctx
            if not ctx.finalized:
                ctx.finalize()
        except BaseException:
            try:
                _write_pins(cache, mark("aborted"))
            except Exception:                          # the pin store itself may be the failure: the pins stay "pending"
                pass                                   # (conservative: still protected, never treated as approved)
            raise


def pin(deps: list, approved_path: Path, cache: Optional[SceneCache] = None) -> dict:
    """compatibility helper: protect + record in one step (used after the fact)."""
    with protecting(deps, approved_path, cache):
        pass
    return {"pinned": [d["key"] for d in deps]}
