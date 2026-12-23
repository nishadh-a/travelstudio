"""Experiment workspace: versioned dirs, never-overwrite outputs, atomic promotion, rollback.

    vfx_root()/<reel>/experiments/<exp_id>/
        experiment.json                     ExperimentRecord
        v###/  projects/ renders/ review/ manifest/  (+ .partial while incomplete)
        superseded/                         everything `safe_output` moved aside (nothing is ever overwritten)
        approved/<n>/  CURRENT.json  HISTORY.jsonl

Promotion copies a COMPLETE version whose manifest refs (and the approved assets among them) still hash as
recorded, in the source and in the copy, freezes the copy (read-only + SHA256SUMS) and registers it as protected
`approved`. `safe_output` never moves a protected path, an ancestor of one, or experiment bookkeeping. Rollback only repoints CURRENT.json; nothing is deleted.
"""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from travelstudio.core.atomic import atomic_output
from travelstudio.vfx import protect
from travelstudio.vfx.manifest import Approval, DirRef, ExperimentRecord, FileRef, RenderManifest, now, sha256_file
from travelstudio.vfx.paths import vfx_root

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
VERSION = re.compile(r"^v(\d{3,})$")
PARTIAL = ".partial"
RECORD = "experiment.json"
SUBDIRS = ("projects", "renders", "review", "manifest")
CONTROL_DIRS = ("approved", "superseded")                     # never moved, never written by safe_output
CONTROL_NAMES = (RECORD, "CURRENT.json", "HISTORY.jsonl", "approval.json", "manifest")


class PromotionError(RuntimeError):
    pass


def _name(s: str, what: str) -> str:
    if not isinstance(s, str) or not SAFE_NAME.match(s) or ".." in s:
        raise ValueError(f"unsafe {what} name: {s!r}")
    return s


def _write_json(path: Path, text: str) -> None:
    with atomic_output(path) as tmp:
        Path(tmp).write_text(text)


def _record(exp_dir: Path) -> ExperimentRecord:
    return ExperimentRecord.model_validate_json((exp_dir / RECORD).read_text())


def _save_record(exp_dir: Path, rec: ExperimentRecord) -> None:
    _write_json(exp_dir / RECORD, rec.model_dump_json(indent=1))


def _exp_of(path: Path) -> Path:
    for d in [path, *path.parents]:
        if (d / RECORD).is_file():
            return d
    raise ValueError(f"{path} is not inside an experiment (no {RECORD} above it)")


def new_experiment(reel: str, exp_id: str) -> Path:
    exp = vfx_root() / _name(reel, "reel") / "experiments" / _name(exp_id, "experiment")
    for s in ("superseded", "approved"):
        (exp / s).mkdir(parents=True, exist_ok=True)
    if not (exp / RECORD).exists():
        _save_record(exp, ExperimentRecord(reel=reel, experiment_id=exp_id))
    return exp


def new_version(exp_dir: Path) -> Path:
    """The next free v### (one past the max of the dirs AND the record, so a deleted version is never reused)."""
    exp_dir = Path(exp_dir)
    rec = _record(exp_dir)
    nums = [int(m.group(1)) for m in (VERSION.match(p.name) for p in exp_dir.iterdir()) if m]
    nums += [int(m.group(1)) for m in (VERSION.match(v) for v in rec.versions) if m]
    v = exp_dir / f"v{max(nums, default=0) + 1:03d}"
    v.mkdir()                                                 # exist_ok=False: a racing caller fails, never shares
    (v / PARTIAL).write_text(now())
    for s in SUBDIRS:
        (v / s).mkdir()
    rec.versions.append(v.name)
    if rec.status == "draft":
        rec.status = "prototyping"
    _save_record(exp_dir, rec)
    return v


def mark_complete(version_dir: Path, manifest: RenderManifest) -> Path:
    if not manifest.complete:
        raise ValueError("manifest.complete is False: an unverified render never completes a version")
    version_dir = Path(version_dir)
    deps = version_dir / "manifest" / "scene_deps.json"          # E2-D: bind the declared scene deps to the version
    if deps.is_file() and not any(Path(r.path).resolve() == deps.resolve() for r in manifest.inputs):
        manifest = manifest.model_copy(update={"inputs": [*manifest.inputs, FileRef.of(deps, role="scene_deps")]})
    out = version_dir / "manifest" / "render.json"
    _write_json(out, manifest.model_dump_json(indent=1))
    (version_dir / PARTIAL).unlink(missing_ok=True)
    exp = version_dir.parent
    if (exp / RECORD).is_file():
        rec = _record(exp)
        if str(out) not in rec.renders:
            rec.renders.append(str(out))
            _save_record(exp, rec)
    return out


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _exp_above(path: Path) -> Path | None:
    try:
        return _exp_of(path)
    except ValueError:
        return None


def _refuse_control(path: Path) -> None:
    """Experiment bookkeeping is never moved aside or replaced: the experiment dir itself, approved/, superseded/,
    experiment.json / CURRENT.json / HISTORY.jsonl / approval.json, any manifest dir, and any dir holding one."""
    rp = path.resolve()
    exp = _exp_above(rp)
    names = {protect.key(n) for n in CONTROL_NAMES}
    if exp is not None:
        parts = [protect.key(c) for c in rp.parts[len(exp.parts):]]
        if not parts:
            raise PermissionError(f"{path} is an experiment dir; safe_output never moves it")
        if parts[0] in {protect.key(c) for c in CONTROL_DIRS} or any(c in names for c in parts):
            raise PermissionError(f"{path} is (inside) experiment bookkeeping; outputs never go there")
    if rp.is_dir() and not rp.is_symlink():
        for x in rp.rglob("*"):
            if protect.key(x.name) in names:
                raise PermissionError(f"{path} holds experiment bookkeeping ({x}); safe_output never moves it")


def _move_aside(path: Path, sup: Path, stem: str, suffix: str) -> Path:
    """Move `path` to a fresh name in `sup` WITHOUT ever replacing anything there (no check-then-rename race):
    files by link(2) + unlink (link fails if the name exists); dirs by rename onto an empty dir we just mkdir-ed
    (rename fails if anything got into it)."""
    is_dir = path.is_dir() and not path.is_symlink()
    stamp = _stamp()
    for i in range(1000):
        dest = sup / (f"{stem}.{stamp}{suffix}" if i == 0 else f"{stem}.{stamp}_{i}{suffix}")
        if is_dir:
            try:
                os.mkdir(dest)
            except FileExistsError:
                continue
            try:
                os.rename(path, dest)
            except OSError as exc:
                try:
                    os.rmdir(dest)                            # still ours and empty: drop it; else leave it be
                except OSError:
                    pass
                if exc.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR, errno.EISDIR):
                    continue
                raise
            return dest
        try:
            os.link(path, dest, follow_symlinks=False)
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EMLINK):
                raise
            try:                                              # no hard links here: reserve the name exclusively
                os.close(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                continue
            os.rename(path, dest)                             # replaces only our own empty placeholder
            return dest
        os.unlink(path)
        return dest
    raise RuntimeError(f"no free superseded name for {path} in {sup}")


def safe_output(path: Path) -> Path:
    """Free `path` for a new output: refuse protected paths, ancestors of protected paths and experiment bookkeeping;
    move an existing file/dir to <exp>/superseded/ (never replacing anything there)."""
    path = Path(path)
    if protect.is_protected(path):
        raise PermissionError(f"{path} is protected; outputs never go into a protected path")
    if protect.contains_protected(path):
        raise PermissionError(f"{path} contains a protected path; safe_output never moves it")
    _refuse_control(path)
    if not (path.exists() or path.is_symlink()):
        return path
    sup = _exp_of(path.resolve().parent) / "superseded"
    sup.mkdir(exist_ok=True)
    is_dir = path.is_dir() and not path.is_symlink()
    stem, suffix = (path.name, "") if is_dir else (path.stem, path.suffix)
    try:
        _move_aside(path, sup, stem, suffix)                  # same experiment dir: same filesystem
    except FileNotFoundError:
        if path.exists() or path.is_symlink():
            raise                                             # else: it vanished meanwhile, the path is free
    return path


def _approved_dir(exp: Path) -> Path:
    return exp / "approved"


def _numbers(appr: Path) -> list[int]:
    return sorted(int(p.name) for p in appr.iterdir() if p.is_dir() and p.name.isdigit())


def _point_current(exp: Path, n: int, op: str, **extra) -> None:
    appr = _approved_dir(exp)
    entry = {"op": op, "n": n, "path": str(appr / str(n)), "at": now(), **extra}
    _write_json(appr / "CURRENT.json", json.dumps(entry, indent=1))
    with open(appr / "HISTORY.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _inside_rel(p: Path, base: Path) -> Path | None:
    """`p` relative to `base` when it lies inside it (normalised compare: APFS is case-insensitive), else None."""
    kp, kb = protect.key(p), protect.key(base)
    if not kp.startswith(kb.rstrip("/") + "/"):
        return None
    return Path(*p.parts[len(base.parts):])


def _ref_problem(ref, at: Path) -> str | None:
    if isinstance(ref, DirRef):
        if not at.is_dir():
            return f"sequence {ref.path} is missing"
        got = DirRef.of(at, ref.pattern)
        if (got.files, got.digest) != (ref.files, ref.digest):
            return f"sequence {ref.path} hash mismatch ({got.files} files, recorded {ref.files})"
        return None
    if not at.is_file() or sha256_file(at) != ref.sha256:
        return f"{ref.path} hash mismatch (changed after the render manifest was written)"
    return None


def _same_ref(a, b) -> bool:
    if type(a) is not type(b) or protect.key(Path(a.path).resolve()) != protect.key(Path(b.path).resolve()):
        return False
    return (a.files, a.digest) == (b.files, b.digest) if isinstance(a, DirRef) else a.sha256 == b.sha256


def _rm_staged(tmp: Path) -> None:
    """remove a staged (possibly already sealed = read-only) copy that never became visible"""
    if tmp.exists():
        for x in [tmp, *tmp.rglob("*")]:
            if not x.is_symlink():
                os.chmod(x, 0o755 if x.is_dir() else 0o644)
        shutil.rmtree(tmp, ignore_errors=True)


def promote(version_dir: Path, approval: Approval) -> Path:
    """Copy a COMPLETE version to approved/<n>, frozen. Every approved asset must be a ref of the version's render
    manifest, and EVERY manifest ref inside the version (outputs, sequences, project, script, inputs) is re-hashed in
    the source and in the copy: the approval binds the whole version, not only the listed assets."""
    version_dir = Path(version_dir).resolve()
    exp = version_dir.parent
    if (approval.by or "").strip().lower() != "owner":                  # AI review output is advice, never an approval
        raise PromotionError(f"approval by {approval.by!r}: only the owner's approval can promote a version")
    if not (exp / RECORD).is_file():
        raise PromotionError(f"{version_dir} is not a version of an experiment")
    if (version_dir / PARTIAL).exists():
        raise PromotionError(f"{version_dir.name} is partial (render not verified complete)")
    mf = version_dir / "manifest" / "render.json"
    manifest = RenderManifest.model_validate_json(mf.read_text()) if mf.exists() else None
    if manifest is None or not manifest.complete:
        raise PromotionError(f"{version_dir.name}: manifest/render.json missing or not complete")
    all_refs: list[FileRef | DirRef] = [*manifest.outputs, *manifest.sequences, *manifest.inputs,
                                        *(r for r in (manifest.project, manifest.script) if r is not None)]
    inside = [(r, rel) for r in all_refs if (rel := _inside_rel(Path(r.path).resolve(), version_dir)) is not None]
    for a in approval.assets:
        p = Path(a.path).resolve()
        if _inside_rel(p, version_dir) is None:
            raise PromotionError(f"approved asset {p} is outside {version_dir}")
        if not any(_same_ref(a, r) for r, _ in inside):
            raise PromotionError(f"approved asset {p} is not in the manifest (with that hash) of {version_dir.name}")
        why = _ref_problem(a, p)
        if why:
            raise PromotionError(f"approved asset hash mismatch: {why}")
    for r, rel in inside:
        why = _ref_problem(r, version_dir / rel)
        if why:
            raise PromotionError(f"manifest ref of {version_dir.name}: {why}")
    from travelstudio.vfx.scene import pins as _pins      # E2-D: scene-cache dependencies verified BEFORE copying
    try:
        scene_deps = _pins.check_scene_deps(version_dir, manifest=manifest)
    except _pins.SceneDepError as exc:
        raise PromotionError(str(exc)) from exc
    appr = _approved_dir(exp)
    appr.mkdir(exist_ok=True)
    # one promotion at a time per experiment: number allocation, staging, protection, publication and the
    # CURRENT / record updates form one critical section (E2-D: concurrent promotions could pick the same number and the
    # loser could abort the winner's dependency pin)
    import fcntl as _fcntl
    with open(appr / ".promote.lock", "w") as _lk:
        _fcntl.flock(_lk, _fcntl.LOCK_EX)
        n = max(_numbers(appr), default=0) + 1
        tmp = appr / f".incoming_{n}_{_stamp()}"
        shutil.copytree(version_dir, tmp)
        try:
            for r, rel in inside:                                 # the copy, not just the source, must hold the bytes
                why = _ref_problem(r, tmp / rel)
                if why:
                    raise PromotionError(f"copied {rel} does not match (changed during copy): {why}")
            (tmp / "approval.json").write_text(approval.model_dump_json(indent=1))
            final = appr / str(n)
            # the STAGED copy must reference exactly the declared scene deps (structured refs, independent of the cache)
            staged_refs = _pins.structured_refs(tmp) | _pins.referenced_cache_keys(tmp, _pins.SceneCache())
            undeclared = staged_refs - {d["key"] for d in scene_deps}
            if undeclared:
                raise PromotionError(f"staged copy references undeclared scene-cache entries: {sorted(k[:12] for k in undeclared)}")
            # scene-cache dependencies are protected (under their cache locks) and their pins FINALISED before the approval
            # becomes visible; the single atomic rename is the LAST step. If it fails, the pins are marked aborted (the
            # approved path is removed from them). A visible approval therefore always has finalised, protected pins.
            # the approved package is SEALED (SHA256SUMS + read-only) and registered under its final path before it is
            # visible; a freeze failure can no longer leave a visible, unfrozen approval
            protect.seal(tmp)
            protect.add_path(final, "approved")
            with _pins.protecting(scene_deps, final) as pinctx:
                pinctx.finalize()
                os.rename(tmp, final)
        except _pins.SceneDepError as exc:
            _rm_staged(tmp)
            raise PromotionError(str(exc)) from exc
        except BaseException:
            _rm_staged(tmp)
            raise
        _point_current(exp, n, "promote", version=version_dir.name, decision=approval.decision)
        rec = _record(exp)
        rec.human.append(approval)
        rec.status = "final" if approval.decision == "approve_final" else "approved"
        _save_record(exp, rec)
    return final


def rollback(exp_dir: Path, n: int) -> Path:
    exp = Path(exp_dir)
    target = _approved_dir(exp) / str(int(n))
    if not target.is_dir():
        raise PromotionError(f"approved/{n} does not exist")
    chk = protect.check_frozen(target)
    if not chk["ok"]:
        raise PromotionError(f"approved/{n} no longer matches its frozen SHA256SUMS: {chk}")
    _point_current(exp, int(n), "rollback")
    return target
