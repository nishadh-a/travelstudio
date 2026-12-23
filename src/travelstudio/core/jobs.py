"""Idempotent, resumable jobs keyed by (stage, key, recipe_version) (spec §3.3)."""
from __future__ import annotations

import hashlib
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable

from travelstudio.catalog.db import now_iso


def inputs_hash(*parts) -> str:
    """Stable digest of everything a job's output depends on (besides its recipe version)."""
    blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


@dataclass
class JobOutcome:
    stage: str
    key: str
    status: str            # "done" | "skipped" | "failed"
    outputs: dict | None = None
    error: str | None = None


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class JobRunner:
    """DB writes happen on the calling thread only; workers run the job functions."""

    def __init__(self, conn):
        self.conn = conn
        self.executed = self.skipped = self.failed = 0

    def recover_interrupted(self) -> int:
        rows = self.conn.execute("SELECT stage, job_key, recipe_version, pid FROM jobs WHERE status='running'").fetchall()
        n = 0
        for r in rows:
            if r["pid"] == os.getpid() or not _pid_alive(r["pid"]):
                self.conn.execute("UPDATE jobs SET status='interrupted' WHERE stage=? AND job_key=? AND recipe_version=?",
                                  (r["stage"], r["job_key"], r["recipe_version"]))
                n += 1
        return n

    def done_outputs(self, stage: str, key: str, version: str, inputs_hash: str | None = None) -> dict | None:
        """Prior outputs if done and inputs unchanged. Legacy rows (no stored hash) adopt the caller's hash on the
        assumption that M1 outputs match today's inputs."""
        row = self.conn.execute("SELECT outputs, inputs_hash FROM jobs WHERE stage=? AND job_key=? AND recipe_version=? "
                                "AND status='done'", (stage, key, version)).fetchone()
        if row is None:
            return None
        stored = row["inputs_hash"]
        if inputs_hash is not None and stored != inputs_hash:
            if stored is not None:
                return None                      # inputs changed -> run again
            # legacy row written before inputs_hash existed: adopt the caller's hash once
            self.conn.execute("UPDATE jobs SET inputs_hash=? WHERE stage=? AND job_key=? AND recipe_version=?",
                              (inputs_hash, stage, key, version))
        return json.loads(row["outputs"] or "{}")

    def _start(self, stage, key, version, inputs_hash=None):
        self.conn.execute(
            "INSERT INTO jobs(stage, job_key, recipe_version, status, pid, started_at, inputs_hash) "
            "VALUES (?,?,?,'running',?,?,?) "
            "ON CONFLICT(stage, job_key, recipe_version) DO UPDATE SET status='running', pid=excluded.pid, "
            "started_at=excluded.started_at, error=NULL, finished_at=NULL, inputs_hash=excluded.inputs_hash",
            (stage, key, version, os.getpid(), now_iso(), inputs_hash))

    def _finish(self, stage, key, version, status, outputs=None, error=None):
        self.conn.execute(
            "UPDATE jobs SET status=?, outputs=?, error=?, finished_at=? WHERE stage=? AND job_key=? AND recipe_version=?",
            (status, json.dumps(outputs, default=str) if outputs is not None else None, error, now_iso(),
             stage, key, version))

    def _record(self, stage, key, version, ok, value) -> JobOutcome:
        if ok:
            self._finish(stage, key, version, "done", outputs=value)
            self.executed += 1
            return JobOutcome(stage, key, "done", outputs=value)
        self._finish(stage, key, version, "failed", error=value)
        self.failed += 1
        return JobOutcome(stage, key, "failed", error=value)

    def run(self, stage: str, key: str, version: str, fn: Callable[[], dict],
            inputs_hash: str | None = None) -> JobOutcome:
        prior = self.done_outputs(stage, key, version, inputs_hash)
        if prior is not None:
            self.skipped += 1
            return JobOutcome(stage, key, "skipped", outputs=prior)
        self._start(stage, key, version, inputs_hash)
        try:
            return self._record(stage, key, version, True, fn() or {})
        except Exception as exc:  # recorded, not raised: the pipeline continues (A9/A21)
            return self._record(stage, key, version, False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")

    def run_many(self, stage: str, version: str, items: list[tuple[str, Callable[[], dict]]],
                 workers: int, inputs_hashes: dict[str, str] | None = None) -> list[JobOutcome]:
        keys = [k for k, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError(f"run_many({stage}): duplicate keys in items")
        outcomes, pending = [], []
        for key, fn in items:
            h = (inputs_hashes or {}).get(key)
            prior = self.done_outputs(stage, key, version, h)
            if prior is not None:
                self.skipped += 1
                outcomes.append(JobOutcome(stage, key, "skipped", outputs=prior))
            else:
                pending.append((key, fn))
        if not pending:
            return outcomes
        for key, _ in pending:
            self._start(stage, key, version, (inputs_hashes or {}).get(key))
        first_error: Exception | None = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fn): key for key, fn in pending}
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    exc = fut.exception()
                    if exc is None:
                        outcomes.append(self._record(stage, key, version, True, fut.result() or {}))
                    else:
                        msg = f"{type(exc).__name__}: {exc}\n" + "".join(traceback.format_exception(exc, limit=3))
                        outcomes.append(self._record(stage, key, version, False, msg))
                except Exception as rec_exc:  # keep recording the others, re-raise at the end
                    if first_error is None:
                        first_error = rec_exc
        if first_error is not None:
            raise first_error
        return outcomes
