"""Atomic outputs: write to `<stem>.partial<suffix>`, fsync, rename."""
from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path


def partial_path(final: Path) -> Path:
    return final.with_name(f"{final.stem}.partial{final.suffix}")


@contextmanager
def atomic_output(final: Path):
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_path(final)
    tmp.unlink(missing_ok=True)
    try:
        yield tmp
        if not tmp.exists():
            raise RuntimeError(f"atomic_output: {tmp} was not written")
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, final)
        fd = os.open(final.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def cleanup_partials(root: Path) -> int:
    count = 0
    for p in Path(root).rglob("*"):
        if p.is_file() and (p.name.endswith(".partial") or ".partial." in p.name):
            p.unlink()
            count += 1
    return count


@contextmanager
def exclusive_lock(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another travelstudio process holds {path}; one process per project") from None
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
