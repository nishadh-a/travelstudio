"""Enumerate input roots, sniff content type from magic bytes, pair sidecars."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from travelstudio.core.models import AssetKind

SETTLE_SECONDS = 60
_IGNORED = {".DS_Store", "Thumbs.db"}
_HEIF_BRANDS = {"heic", "heix", "mif1", "msf1", "hevc", "heim", "heis", "avif", "avis"}
_QT_ATOMS = {b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}


_SIDECAR_EXTS = {".AAE", ".LRF", ".THM", ".XMP"}
_PHOTO_ORDER = [".HEIC", ".JPG", ".JPEG", ".PNG", ".DNG", ".TIFF"]


def _photo_rank(p: Path) -> int:
    ext = p.suffix.upper()
    return _PHOTO_ORDER.index(ext) if ext in _PHOTO_ORDER else len(_PHOTO_ORDER)


@dataclass(frozen=True)
class FileEntry:
    path: Path
    size: int
    mtime_ns: int


def iter_files(roots: list, settle_seconds: float = SETTLE_SECONDS,
               unsettled: list | None = None) -> list[FileEntry]:
    """Enumerate files under roots. Entries that vanish mid-scan are skipped; files modified within
    `settle_seconds` are skipped (still being copied) and picked up by the next ingest;
    their paths are appended to `unsettled` (if given) so callers can keep them from being marked offline."""
    out: dict[str, FileEntry] = {}
    now = time.time()
    for root in roots:
        for p in Path(root).expanduser().rglob("*"):
            if p.name in _IGNORED or p.name.startswith("._"):
                continue
            try:
                if not p.is_file() or str(p) in out:
                    continue
                st = p.stat()
            except OSError:
                continue
            if settle_seconds > 0 and now - st.st_mtime < settle_seconds:
                if unsettled is not None:
                    unsettled.append(str(p))
                continue
            out[str(p)] = FileEntry(p, st.st_size, st.st_mtime_ns)
    return sorted(out.values(), key=lambda e: str(e.path))


def sniff(path: Path) -> tuple[AssetKind, str]:
    with open(path, "rb") as fh:
        head = fh.read(64)
    if head[4:8] == b"ftyp":
        brand = head[8:12].decode("latin-1").strip()
        if brand == "crx":
            return AssetKind.PHOTO, "cr3"
        if brand in _HEIF_BRANDS:
            return AssetKind.PHOTO, "heif"
        return AssetKind.VIDEO, f"isobmff:{brand}"
    if head[4:8] in _QT_ATOMS:
        return AssetKind.VIDEO, "quicktime"
    if head[:3] == b"\xff\xd8\xff":
        return AssetKind.PHOTO, "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return AssetKind.PHOTO, "png"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return AssetKind.ANIMATION, "gif"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return AssetKind.PHOTO, "tiff"
    if head.lstrip().startswith(b"<?xml") or b"<plist" in head:
        return AssetKind.SIDECAR, "xml"
    return AssetKind.UNKNOWN, "unknown"


def pair_sidecars(paths: list[Path]) -> dict[str, str]:
    """Map sidecar path -> primary path. DJI `X.LRF` -> `X.MP4`; iPhone `IMG_O1234.AAE` -> `IMG_1234.*`.

    An iPhone Live Photo's AAE pairs with the still (HEIC/JPG...), not the companion .MOV:
    sidecar extensions are excluded and photo extensions are preferred in a fixed order.
    """
    index: dict[tuple[Path, str], list[Path]] = {}
    for p in paths:
        index.setdefault((p.parent, p.stem.upper()), []).append(p)
    pairs = {}
    for p in paths:
        ext = p.suffix.upper()
        if ext == ".LRF":
            cands = [q for q in index.get((p.parent, p.stem.upper()), []) if q.suffix.upper() == ".MP4"]
        elif ext == ".AAE":
            stem = re.sub(r"^IMG_O", "IMG_", p.stem.upper())
            cands = [q for q in index.get((p.parent, stem), []) if q.suffix.upper() not in _SIDECAR_EXTS]
            cands.sort(key=lambda q: (_photo_rank(q), str(q)))
        else:
            continue
        if cands:
            pairs[str(p)] = str(cands[0] if ext == ".AAE" else sorted(cands)[0])
    return pairs
