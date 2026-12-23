"""Project directory layout and config persistence."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from travelstudio.core.config import _SLUG, ProjectConfig, Tools

SUBDIRS = ["catalog", "proxies", "analysis", "proofs", "timelines", "vfx", "renders", "exports", "manifests",
           "reviews", "logs", "cache"]
LOCAL_EXIFTOOL = Path.home() / ".local/share/travelstudio-tools/Image-ExifTool-13.64/exiftool"
TOOLS_DIR = Path.home() / ".local/share/travelstudio-tools"
YUNET_MODEL = TOOLS_DIR / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"  # opencv_zoo git-LFS oid, verified 2025-03-20


def inference_cache_root() -> Path:
    """Content-addressed inference cache shared by projects (spec §3.2); keys include the asset hash."""
    env = os.environ.get("TS_CACHE_ROOT")
    return Path(env).expanduser() if env else projects_root().parent / "cache" / "inference"


def projects_root() -> Path:
    return Path(os.environ.get("TS_PROJECTS_ROOT", Path.home() / "TravelStudio" / "projects"))


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def config(self) -> Path: return self.root / "project.yaml"
    @property
    def locations(self) -> Path: return self.root / "locations.yaml"
    @property
    def db(self) -> Path: return self.root / "catalog" / "catalog.db"
    @property
    def proxies(self) -> Path: return self.root / "proxies"
    @property
    def thumbs(self) -> Path: return self.root / "analysis" / "thumbs"
    @property
    def reviews(self) -> Path: return self.root / "reviews"
    @property
    def manifests(self) -> Path: return self.root / "manifests"
    @property
    def cache(self) -> Path: return self.root / "cache"
    @property
    def logs(self) -> Path: return self.root / "logs"


def resolve_project(ref: str) -> Path:
    """An explicit path (contains '/', or starts with '~' or '.') or a slug under projects_root()."""
    if "/" in ref or ref.startswith(("~", ".")):
        path = Path(ref).expanduser()
        if not path.joinpath("project.yaml").exists():
            raise FileNotFoundError(f"no project.yaml at {path}")
        return path
    if not _SLUG.match(ref):
        raise ValueError(f"invalid project slug {ref!r}")
    return projects_root() / ref


def default_tools() -> Tools:
    exiftool = shutil.which("exiftool") or (str(LOCAL_EXIFTOOL) if LOCAL_EXIFTOOL.exists() else "exiftool")
    return Tools(exiftool=exiftool)


def load_config(path: Path) -> ProjectConfig:
    return ProjectConfig.model_validate(yaml.safe_load(path.read_text()) or {})


def save_config(path: Path, cfg: ProjectConfig) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True))
    os.replace(tmp, path)


def check_no_overlap(project_root: Path, inputs) -> None:
    """Inputs are read-only originals: they must never contain, or live inside, the project folder."""
    proj = Path(project_root).expanduser().resolve()
    for inp in inputs:
        p = Path(inp).expanduser().resolve()
        if p == proj or p.is_relative_to(proj) or proj.is_relative_to(p):
            raise ValueError(f"input folder {p} and project folder {proj} overlap; keep originals outside the project")


def create_project(*, name: str, slug: str, inputs: list[Path], projects_root: Path) -> Path:
    if not _SLUG.match(slug):
        raise ValueError(f"invalid slug {slug!r}: use lowercase letters, digits and '-' (2-63 chars)")
    resolved = []
    for inp in inputs:
        p = Path(inp).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"input folder not found: {p}")
        resolved.append(str(p))
    root = Path(projects_root).expanduser() / slug
    if (root / "project.yaml").exists():
        raise FileExistsError(f"project already exists: {root}")
    check_no_overlap(root, resolved)
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig(name=name, slug=slug, inputs=resolved, tools=default_tools())
    save_config(root / "project.yaml", cfg)
    return root
