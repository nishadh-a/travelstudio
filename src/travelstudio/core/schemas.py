"""JSON-schema goldens with a version-bump guard (spec §4)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from travelstudio.core import models

MODELS = {name: getattr(models, name) for name in models.SCHEMA_VERSIONS}
REPO_SCHEMAS = Path(__file__).resolve().parents[3] / "schemas"


def schema_json(name: str) -> str:
    return json.dumps(MODELS[name].model_json_schema(), indent=2, sort_keys=True) + "\n"


def schema_digest(name: str) -> str:
    return hashlib.sha256(schema_json(name).encode()).hexdigest()


def _versions(directory: Path) -> dict:
    path = directory / "_versions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _golden_matches(directory: Path, name: str) -> bool:
    path = directory / f"{name}.json"
    return path.exists() and path.read_text() == schema_json(name)


def check(directory: Path) -> list[str]:
    recorded = _versions(directory)
    problems = []
    # Note: a nested model's schema change alters every parent's digest too, so the parent must be bumped as well.
    for name, version in models.SCHEMA_VERSIONS.items():
        rec = recorded.get(name)
        digest = schema_digest(name)
        if rec is None:
            problems.append(f"{name}: no golden schema; run `python -m travelstudio.core.schemas`")
        elif rec["digest"] != digest and rec["version"] == version:
            problems.append(f"{name}: schema changed without version bump (still {version}); bump SCHEMA_VERSIONS")
        elif rec["digest"] != digest:
            problems.append(f"{name}: version bumped to {version}; regenerate goldens")
        elif not _golden_matches(directory, name):
            problems.append(f"{name}: golden file differs from model; regenerate")
    return problems


def write(directory: Path) -> None:
    blocking = [p for p in check(directory) if "without version bump" in p]
    if blocking:
        raise SystemExit("\n".join(blocking))
    directory.mkdir(parents=True, exist_ok=True)
    versions = {}
    for name, version in models.SCHEMA_VERSIONS.items():
        (directory / f"{name}.json").write_text(schema_json(name))
        versions[name] = {"version": version, "digest": schema_digest(name)}
    (directory / "_versions.json").write_text(json.dumps(versions, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    write(REPO_SCHEMAS)
    print(f"wrote {len(MODELS)} schemas to {REPO_SCHEMAS}")
