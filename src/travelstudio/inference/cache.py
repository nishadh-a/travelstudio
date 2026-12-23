"""Content-addressed inference cache (spec §6): key = asset hash + payload hash + task@version + provider + model + params."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from travelstudio.core.atomic import atomic_output


def cache_key(asset_id: str, payload_hash: str, task_ref: str, provider: str, model: str, params: dict) -> str:
    blob = json.dumps([asset_id, payload_hash, task_ref, provider, model, params], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class InferenceCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except (OSError, json.JSONDecodeError):
            return None              # a corrupt entry is a miss, never a crash

    def put(self, key: str, value: dict) -> None:
        with atomic_output(self._path(key)) as tmp:
            tmp.write_text(json.dumps(value, sort_keys=True))
