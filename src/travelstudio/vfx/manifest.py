"""VFX contracts: render manifests, experiment records and approvals, as versioned pydantic models.

Schemas are exported to `schemas/{RenderManifest,ExperimentRecord,Approval}.json` in the repo's golden style
(indent 2, sorted keys): `python -m travelstudio.vfx.manifest`. A unit test fails when a golden drifts.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1
REPO_SCHEMAS = Path(__file__).resolve().parents[3] / "schemas"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class FileRef(BaseModel):
    path: str
    sha256: str
    bytes: int
    role: str = ""                       # "source" | "project" | "pass" | "render" | "review" ...

    @classmethod
    def of(cls, p: Path, role: str = "") -> "FileRef":
        p = Path(p)
        return cls(path=str(p.resolve()), sha256=sha256_file(p), bytes=p.stat().st_size, role=role)


class DirRef(BaseModel):                 # image sequences: hash of the sorted (name, sha256) list
    path: str
    files: int
    digest: str
    pattern: str = "*.png"               # the glob the digest covers (promotion re-hashes with it)

    @classmethod
    def of(cls, d: Path, pattern: str = "*.png") -> "DirRef":
        fs = sorted(Path(d).glob(pattern))
        h = hashlib.sha256()
        for f in fs:
            h.update(f.name.encode())
            h.update(sha256_file(f).encode())
        return cls(path=str(Path(d).resolve()), files=len(fs), digest=h.hexdigest(), pattern=pattern)


class AppInfo(BaseModel):
    name: Literal["blender", "aftereffects", "resolve", "ffmpeg"]
    version: str
    device: Optional[str] = None          # blender: "METAL:<gpu name>" | "CPU" (CPU is recorded, never silently accepted)
    settings: dict = Field(default_factory=dict)   # engine, samples, seed, view_transform, film_transparent ...


class RenderManifest(BaseModel):
    schema_version: int = SCHEMA_VERSION
    kind: Literal["render_manifest"] = "render_manifest"
    created: str = Field(default_factory=now)
    app: AppInfo
    project: Optional[FileRef] = None
    script: Optional[FileRef] = None
    inputs: list[FileRef] = Field(default_factory=list)
    outputs: list[FileRef] = Field(default_factory=list)
    sequences: list[DirRef] = Field(default_factory=list)
    frames: Optional[list[int]] = None
    complete: bool = False                # False until frame count + timestamps verified (interrupted renders never promote)
    log: Optional[str] = None


class SourceRef(BaseModel):
    file: str                             # original filename (originals are never copied into a manifest path)
    in_frame: int
    out_frame: int
    fps: str = "30000/1001"


class Approval(BaseModel):
    schema_version: int = SCHEMA_VERSION
    kind: Literal["approval"] = "approval"
    decision: Literal["approve_a", "approve_b", "reject_both", "targeted_correction", "approve_full_assembly",
                      "approve_final"]
    by: str = "owner"
    at: str = Field(default_factory=now)
    # the EXACT files (FileRef) or image sequences (DirRef) approved; each must be a ref of the version's render
    # manifest, and promotion re-hashes every manifest ref inside the version (source AND copy), refusing on mismatch
    assets: list[Union[FileRef, DirRef]] = Field(min_length=1)
    note: str = ""


class ExperimentRecord(BaseModel):
    schema_version: int = SCHEMA_VERSION
    kind: Literal["experiment"] = "experiment"
    reel: str
    experiment_id: str
    brief_version: str = ""
    candidate: str = ""                   # transition id
    sources: list[SourceRef] = Field(default_factory=list)
    method: str = ""
    versions: list[str] = Field(default_factory=list)       # "v001", ...
    renders: list[str] = Field(default_factory=list)        # paths of RenderManifest JSONs
    cloud_calls: list[dict] = Field(default_factory=list)   # ledger rows (model, task, cost, ts)
    evaluations: list[str] = Field(default_factory=list)    # paths of review reports
    human: list[Approval] = Field(default_factory=list)
    known_defects: list[dict] = Field(default_factory=list) # {"t": "2.3", "frames": "f74-75", "defect": "...", "status": "open|fixed"}
    status: Literal["draft", "prototyping", "in_review", "approved", "rejected", "final"] = "draft"


EXPORTED = {"RenderManifest": RenderManifest, "ExperimentRecord": ExperimentRecord, "Approval": Approval}


def schema_texts() -> dict[str, str]:
    return {n: json.dumps(m.model_json_schema(), indent=2, sort_keys=True) + "\n" for n, m in EXPORTED.items()}


def export_schemas(directory: Path = REPO_SCHEMAS) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for name, text in schema_texts().items():
        p = directory / f"{name}.json"
        p.write_text(text)
        out.append(p)
    return out


if __name__ == "__main__":
    for p in export_schemas():
        print(p)
