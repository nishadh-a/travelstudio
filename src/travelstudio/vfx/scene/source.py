"""E2-B source probing, range validation and aligned decoding (originals are only read).

- probe(): ffprobe facts (display size after rotation, counted frames, r_frame_rate, transfer, VFR hint) + sha256
  (taken from the project catalog when the file is catalogued - verified by size - otherwise computed);
- validate_range(): refuses missing frames (range past the counted end, negative first, empty) and a timebase that
  differs from the source's (a range is meaningless in the wrong timebase);
- decode(): select-by-index decode (no seek ambiguity), verifies the frame count, and returns sha256 anchors of the
  first and last decoded frames so a later run can prove it reads exactly the same frames.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from travelstudio.vfx.scene.artifacts import RangeRef, SourceRef, sha256_file

FFMPEG = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/usr/local/bin/ffprobe"
CATALOG = Path.home() / "TravelStudio/projects/demo-trip/catalog/catalog.db"


class SourceError(ValueError):
    pass


class MissingFrames(SourceError):
    pass


class TimebaseMismatch(SourceError):
    pass


def _catalog_sha(path: Path, size: int, catalog: Optional[Path]) -> Optional[str]:
    if catalog is None or not Path(catalog).is_file():
        return None
    try:
        con = sqlite3.connect(f"file:{catalog}?mode=ro", uri=True)
        row = con.execute("select asset_id, size from asset_paths where path=?", (str(path),)).fetchone()
        con.close()
    except sqlite3.Error:
        return None
    if row and row[0].startswith("sha256:") and int(row[1]) == size:
        return row[0].split(":", 1)[1]
    return None


def probe(path: Path, *, catalog: Optional[Path] = CATALOG) -> SourceRef:
    path = Path(path).resolve()
    if not path.is_file():
        raise SourceError(f"source not found: {path}")
    pr = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                         "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_packets,color_transfer:stream_side_data=rotation",
                         "-of", "json", str(path)], capture_output=True, text=True)
    if pr.returncode != 0:
        raise SourceError(f"ffprobe failed on {path.name}: {pr.stderr.strip()[-200:]}")
    st = json.loads(pr.stdout)["streams"][0]
    rot = next((int(sd.get("rotation", 0)) for sd in st.get("side_data_list", []) if "rotation" in sd), 0)
    w, h = int(st["width"]), int(st["height"])
    if abs(rot) in (90, 270):
        w, h = h, w
    r, a = st.get("r_frame_rate", "0/1"), st.get("avg_frame_rate", "0/1")
    vfr = False
    try:
        vfr = Fraction(a) != 0 and abs(float(Fraction(r)) - float(Fraction(a))) / float(Fraction(r)) > 0.01
    except (ZeroDivisionError, ValueError):
        vfr = True
    s = path.stat()
    cat = _catalog_sha(path, s.st_size, catalog)
    sha = cat or sha256_file(path)
    # a catalog digest is only a claim (matched by path + size); SceneCache re-hashes the bytes before publishing
    return SourceRef(file=path.name, path=str(path), sha256=sha, size=s.st_size, mtime_ns=s.st_mtime_ns,
                     frames_total=int(st.get("nb_read_packets") or 0), timebase=r, width=w, height=h, rotation=rot,
                     transfer=st.get("color_transfer"), vfr=bool(vfr), inode=s.st_ino, ctime_ns=s.st_ctime_ns,
                     sha256_origin="catalog" if cat else "computed")


def validate_range(src: SourceRef, first: int, count: int, timebase: Optional[str] = None) -> RangeRef:
    if count <= 0 or first < 0:
        raise MissingFrames(f"empty or negative range first={first} count={count}")
    if first + count > src.frames_total:
        raise MissingFrames(f"{src.file}: range {first}..{first + count - 1} exceeds the source ({src.frames_total} frames)")
    tb = timebase or src.timebase
    try:
        if Fraction(tb) != Fraction(src.timebase):
            raise TimebaseMismatch(f"{src.file}: range timebase {tb} != source {src.timebase}")
    except (ValueError, ZeroDivisionError) as exc:
        raise TimebaseMismatch(f"unparseable timebase {tb!r}") from exc
    return RangeRef(first=first, count=count, timebase=src.timebase)


def decode(src: SourceRef, rng: RangeRef, *, width: Optional[int] = None, height: Optional[int] = None,
           pix_fmt: str = "rgb24") -> Iterator[np.ndarray]:
    """Autorotated decode of exactly rng.count frames at (width, height) (default: display size). Raises MissingFrames
    if fewer frames arrive."""
    W, H = width or src.width, height or src.height
    ch = {"rgb24": 3, "bgr24": 3, "gray": 1}[pix_fmt]
    p = subprocess.Popen([FFMPEG, "-v", "error", "-i", src.path, "-vf",
                          f"select='between(n\\,{rng.first}\\,{rng.first + rng.count - 1})',scale={W}:{H}:flags=area",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"], stdout=subprocess.PIPE)
    n = 0
    try:
        for _ in range(rng.count):
            b = p.stdout.read(W * H * ch)
            if len(b) < W * H * ch:
                break
            n += 1
            yield np.frombuffer(b, np.uint8).reshape((H, W) if ch == 1 else (H, W, ch))
    finally:
        p.stdout.close(); p.wait()
    if n != rng.count:
        raise MissingFrames(f"{src.file}: decoded {n} of {rng.count} frames from {rng.first}")


def anchors(src: SourceRef, rng: RangeRef, size: tuple[int, int] = (270, 480)) -> dict:
    """sha256 of the first and last frame of the range (gray, small, deterministic decode)."""
    out = {}
    for name, f in (("first", rng.first), ("last", rng.first + rng.count - 1)):
        one = RangeRef(first=f, count=1, timebase=rng.timebase)
        fr = next(decode(src, one, width=size[0], height=size[1], pix_fmt="gray"))
        out[name] = hashlib.sha256(fr.tobytes()).hexdigest()
    return out


def check_alignment(src: SourceRef, rng: RangeRef) -> bool:
    """True when the frames at the recorded range still decode to the recorded anchors."""
    return bool(rng.anchor_sha256) and anchors(src, rng) == rng.anchor_sha256
