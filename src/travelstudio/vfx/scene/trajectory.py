"""Camera trajectory export with explicit per-frame validity (E2-B correction D).

`trajectory.csv` (format `trajectory_csv@2`) has one row per source frame of the analysed range. Motion is the 2D
camera model measured at the image centre, in FULL-resolution pixels (dx/dy are the content motion from the previous
frame to this one; rot in degrees, scale relative).

status (never inferred from the numbers):
  reference           first frame of the range: the origin, no motion is measured INTO it
  measured            a valid estimate
  measured_near_zero  a valid estimate whose motion is below NEAR_ZERO (a real, measured hold)
  failed              no estimate (too few tracks / homography failed): motion fields are EMPTY, never 0
  interpolated        filled by `interpolate_gaps()` on explicit request only (never written by the producer)

confidence: per-frame 0..1 from the homography inlier ratio and track count (empty when failed).
Since @4 the producer builds rows from ANCHORED fits (scene/anchored.py): cum_* is fitted directly from the segment
reference (via few anchor hops) instead of composing per-frame steps, which drifted ~0.3 px/frame on reel 4; the
per-frame dx..scale are the relative transform between consecutive frames' anchored fits.

segment: increments at every failed frame. cum_* is the EXACT composition of the per-frame similarities since the
start of the row's segment (not a sum of steps): (cum_x_px, cum_y_px) is the displacement of the content that sat at
the image centre at the segment start, cum_rot_deg / cum_scale its accumulated rotation / scale. A point p of the
segment-start frame is at  centre + cum_xy + cum_scale * R(cum_rot) * (p - centre)  in the row's frame.
A cumulative path NEVER bridges a failed frame (the offset across the gap is unknown). Consumers must not key a
continuous curve across segments; `keyframes()` refuses unless every requested frame is valid.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

FORMAT = "trajectory_csv@4"
NEAR_ZERO = {"px": 0.05, "rot_deg": 0.001, "scale": 1e-4}
COLUMNS = ["source_frame", "status", "confidence", "dx_px", "dy_px", "rot_deg", "scale", "segment",
           "cum_x_px", "cum_y_px", "cum_rot_deg", "cum_scale", "h_inlier_ratio", "tracks"]
VALID = {"reference", "measured", "measured_near_zero"}


class TrajectoryError(ValueError):
    pass


@dataclass
class Row:
    source_frame: int
    status: str
    confidence: Optional[float]
    dx_px: Optional[float]
    dy_px: Optional[float]
    rot_deg: Optional[float]
    scale: Optional[float]
    segment: int
    cum_x_px: Optional[float]
    cum_y_px: Optional[float]
    cum_rot_deg: Optional[float]
    cum_scale: Optional[float]
    h_inlier_ratio: Optional[float]
    tracks: Optional[int]


def frame_confidence(h_inlier_ratio, tracks, min_tracks: int) -> Optional[float]:
    if h_inlier_ratio is None:
        return None
    return round(float(max(0.0, min(1.0, h_inlier_ratio)) * min(1.0, (tracks or 0) / max(min_tracks, 1))), 4)


def _step(q, r_deg, s, d, centre):
    """apply one similarity step (about the image centre) to point q"""
    th = math.radians(r_deg); x, y = q[0] - centre[0], q[1] - centre[1]
    return (centre[0] + s * (math.cos(th) * x - math.sin(th) * y) + d[0],
            centre[1] + s * (math.sin(th) * x + math.cos(th) * y) + d[1])


def rows_from_report(frames: list[dict], first: int, count: int, scale_to_full: float, min_tracks: int,
                     centre: tuple = (0.0, 0.0)) -> list[Row]:
    """frames: CameraReport.frames (analysis-scale motion; keys t, dx, dy, rot_deg, scale, h_inlier_ratio, tracks).
    centre: image centre in FULL-resolution pixels (the pivot of every step)."""
    out = [Row(first, "reference", None, None, None, None, None, 0, 0.0, 0.0, 0.0, 1.0, None, None)]
    seg, cr, cs = 0, 0.0, 1.0; q = tuple(centre)
    by_t = {f["t"]: f for f in frames}
    for t in range(1, count):                                           # a frame with no report row is FAILED, not 0
        f = by_t.get(t)
        vals = None if f is None else (f.get("dx"), f.get("dy"), f.get("rot_deg"), f.get("scale"))
        ok = f is not None and f.get("h_inlier_ratio") is not None and all(v is not None and math.isfinite(v) for v in vals)
        if not ok:
            seg += 1; cr = 0.0; cs = 1.0; q = tuple(centre)               # a new segment starts AT the failed frame
            out.append(Row(first + t, "failed", None, None, None, None, None, seg, None, None, None, None,
                           None if f is None else f.get("h_inlier_ratio"), None if f is None else f.get("tracks")))
            continue
        dx, dy, r, sc = vals[0] * scale_to_full, vals[1] * scale_to_full, vals[2], vals[3]
        q = _step(q, r, sc, (dx, dy), centre); cr += r; cs *= sc; cx, cy = q[0] - centre[0], q[1] - centre[1]
        near = abs(dx) < NEAR_ZERO["px"] and abs(dy) < NEAR_ZERO["px"] and abs(r) < NEAR_ZERO["rot_deg"] and abs(sc - 1) < NEAR_ZERO["scale"]
        out.append(Row(first + t, "measured_near_zero" if near else "measured",
                       frame_confidence(f["h_inlier_ratio"], f.get("tracks"), min_tracks), dx, dy, r, sc, seg, cx, cy, cr, cs,
                       f["h_inlier_ratio"], f.get("tracks")))
    return out


def rows_from_anchored(fits: list[dict], first: int, scale_to_full: float, centre: tuple, min_inliers: int = 80) -> list[Row]:
    """rows from anchored SIMILARITY fits (anchored.anchored_fits(model="similarity")), analysis -> full-res."""
    import numpy as np
    from travelstudio.vfx.scene.anchored import similarity_params, to_full
    out = []; prev = np.eye(3)
    for t, f in enumerate(fits):
        if t == 0:
            out.append(Row(first, "reference", None, None, None, None, None, 0, 0.0, 0.0, 0.0, 1.0, None, None)); continue
        if f["T"] is None:
            out.append(Row(first + t, "failed", None, None, None, None, None, f["segment"], None, None, None, None, None, f["common"]))
            prev = np.eye(3); continue                                    # the failed frame is the new segment's reference
        S = to_full(f["T"], scale_to_full)
        dx, dy, r, sc = similarity_params(S @ np.linalg.inv(prev), centre)
        cx, cy, cr, cs = similarity_params(S, centre)
        near = abs(dx) < NEAR_ZERO["px"] and abs(dy) < NEAR_ZERO["px"] and abs(r) < NEAR_ZERO["rot_deg"] and abs(sc - 1) < NEAR_ZERO["scale"]
        conf = round(float(f["inlier_ratio"] * min(1.0, f["inliers"] / min_inliers)), 4)
        out.append(Row(first + t, "measured_near_zero" if near else "measured", conf, dx, dy, r, sc, f["segment"], cx, cy, cr, cs,
                       f["inlier_ratio"], f["common"]))
        prev = S
    return out


def _fmt(v, nd):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write(path: Path, rows: list[Row], centre: tuple) -> None:
    with open(path, "w", newline="") as fh:
        fh.write(f"# {FORMAT}; centre={centre[0]:.1f},{centre[1]:.1f}; status in reference|measured|measured_near_zero|failed|"
                 f"interpolated; empty = unknown, never 0; cum_* = exact similarity composition, restarts at each segment\n")
        w = csv.writer(fh); w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r.source_frame, r.status, _fmt(r.confidence, 4), _fmt(r.dx_px, 4), _fmt(r.dy_px, 4), _fmt(r.rot_deg, 5),
                        _fmt(r.scale, 6), r.segment, _fmt(r.cum_x_px, 3), _fmt(r.cum_y_px, 3), _fmt(r.cum_rot_deg, 4),
                        _fmt(r.cum_scale, 6), _fmt(r.h_inlier_ratio, 3), "" if r.tracks is None else r.tracks])


def read_centre(path: Path) -> tuple:
    head = open(path).readline()
    try:
        a, b = head.split("centre=")[1].split(";")[0].split(",")
        return float(a), float(b)
    except (IndexError, ValueError) as exc:
        raise TrajectoryError(f"{path}: no centre in the header") from exc


def read(path: Path) -> list[Row]:
    with open(path) as fh:
        head = fh.readline()
        if FORMAT not in head or "centre=" not in head:
            raise TrajectoryError(f"{path}: not a {FORMAT} file (refusing to guess the meaning of a legacy trajectory)")
        rd = csv.DictReader(fh)
        if rd.fieldnames != COLUMNS:
            raise TrajectoryError(f"{path}: unexpected columns {rd.fieldnames}")
        f = lambda v: None if v == "" else float(v)
        rows = [Row(int(d["source_frame"]), d["status"], f(d["confidence"]), f(d["dx_px"]), f(d["dy_px"]), f(d["rot_deg"]),
                    f(d["scale"]), int(d["segment"]), f(d["cum_x_px"]), f(d["cum_y_px"]), f(d["cum_rot_deg"]),
                    f(d["cum_scale"]), f(d["h_inlier_ratio"]), None if d["tracks"] == "" else int(d["tracks"])) for d in rd]
    for r in rows:
        if r.status not in VALID | {"failed", "interpolated"}:
            raise TrajectoryError(f"frame {r.source_frame}: unknown status {r.status!r}")
        if r.status == "failed" and any(v is not None for v in (r.dx_px, r.dy_px, r.rot_deg, r.scale)):
            raise TrajectoryError(f"frame {r.source_frame}: failed row carries motion values")
        if r.status in ("measured", "measured_near_zero", "interpolated") and any(v is None for v in (r.dx_px, r.dy_px, r.rot_deg, r.scale)):
            raise TrajectoryError(f"frame {r.source_frame}: {r.status} row without motion values")
    fs = [r.source_frame for r in rows]
    if fs != list(range(fs[0], fs[0] + len(fs))):
        raise TrajectoryError(f"{path}: frames are not contiguous")
    return rows


def interpolate_gaps(rows: list[Row], centre: tuple, max_gap: int = 2) -> list[Row]:
    """EXPLICIT opt-in: fill runs of <= max_gap failed frames between valid neighbours with the mean neighbouring
    motion, status 'interpolated', confidence 0, and re-join the segments. Longer gaps stay failed."""
    out = [Row(**r.__dict__) for r in rows]
    i = 0
    while i < len(out):
        if out[i].status != "failed":
            i += 1; continue
        j = i
        while j < len(out) and out[j].status == "failed":
            j += 1
        if j - i <= max_gap and i > 0 and j < len(out) and out[i - 1].status in VALID and out[j].status in VALID \
                and out[i - 1].dx_px is not None and out[j].dx_px is not None:
            a, b = out[i - 1], out[j]
            for k in range(i, j):
                out[k] = Row(out[k].source_frame, "interpolated", 0.0, (a.dx_px + b.dx_px) / 2, (a.dy_px + b.dy_px) / 2,
                             (a.rot_deg + b.rot_deg) / 2, (a.scale + b.scale) / 2, out[k].segment, None, None, None, None,
                             out[k].h_inlier_ratio, out[k].tracks)
        i = j
    # recompute segments + cumulative values: only failed frames split segments now
    seg = 0; cr = 0.0; cs = 1.0; q = tuple(centre)
    for k, r in enumerate(out):
        if k == 0:
            r.segment, r.cum_x_px, r.cum_y_px, r.cum_rot_deg, r.cum_scale = 0, 0.0, 0.0, 0.0, 1.0; continue
        if r.status == "failed":
            seg += 1; cr = 0.0; cs = 1.0; q = tuple(centre)
            r.segment, r.cum_x_px, r.cum_y_px, r.cum_rot_deg, r.cum_scale = seg, None, None, None, None; continue
        q = _step(q, r.rot_deg, r.scale, (r.dx_px, r.dy_px), centre); cr += r.rot_deg; cs *= r.scale
        r.segment, r.cum_x_px, r.cum_y_px, r.cum_rot_deg, r.cum_scale = seg, q[0] - centre[0], q[1] - centre[1], cr, cs
    return out


def keyframes(rows: list[Row], first: Optional[int] = None, last: Optional[int] = None, *, centre: tuple = (0.0, 0.0),
              min_confidence: float = 0.3, allow_interpolated: bool = False) -> list[dict]:
    """Keyframes for an application import: the content motion RELATIVE TO THE FIRST SELECTED FRAME f, as a pivoted
    similarity: a point p of frame f is at  (pivot_x, pivot_y) + scale * R(rot_deg) * (p - pivot_origin)  in frame t.
    (pivot = where the segment-start centre content is; exact composition.) Refuses - listing the frames - if any
    requested frame is failed, below min_confidence, interpolated without allow_interpolated, or the range crosses a
    segment, so an invalid value can never become a camera key."""
    sel = [r for r in rows if (first is None or r.source_frame >= first) and (last is None or r.source_frame <= last)]
    if not sel:
        raise TrajectoryError("no frames in the requested range")
    bad = []
    for r in sel:
        if r.status == "failed":
            bad.append((r.source_frame, "failed"))
        elif r.status == "interpolated" and not allow_interpolated:
            bad.append((r.source_frame, "interpolated (pass allow_interpolated=True to accept)"))
        elif r.status in ("measured", "measured_near_zero") and (r.confidence is None or r.confidence < min_confidence):
            bad.append((r.source_frame, f"confidence {r.confidence} < {min_confidence}"))
    if len({r.segment for r in sel}) > 1:
        bad.append((sel[0].source_frame, f"range spans {len({r.segment for r in sel})} segments (a failed frame splits it)"))
    if bad:
        raise TrajectoryError(f"{len(bad)} invalid frame(s) in {sel[0].source_frame}..{sel[-1].source_frame}: {bad[:8]}")
    o = sel[0]; ox, oy = centre[0] + o.cum_x_px, centre[1] + o.cum_y_px
    return [{"frame": r.source_frame, "pivot_x": centre[0] + r.cum_x_px, "pivot_y": centre[1] + r.cum_y_px,
             "pivot_origin": [ox, oy], "x": centre[0] + r.cum_x_px - ox, "y": centre[1] + r.cum_y_px - oy,
             "rot_deg": r.cum_rot_deg - o.cum_rot_deg, "scale": r.cum_scale / o.cum_scale, "status": r.status,
             "confidence": r.confidence} for r in sel]


def apply(k: dict, p) -> tuple:
    """position in frame k['frame'] of point p (of the keyframes' first frame)"""
    th = math.radians(k["rot_deg"]); x, y = p[0] - k["pivot_origin"][0], p[1] - k["pivot_origin"][1]
    return (k["pivot_x"] + k["scale"] * (math.cos(th) * x - math.sin(th) * y),
            k["pivot_y"] + k["scale"] * (math.sin(th) * x + math.cos(th) * y))


def summary(rows: Iterable[Row]) -> dict:
    rows = list(rows); st: dict = {}
    for r in rows:
        st[r.status] = st.get(r.status, 0) + 1
    return {"frames": len(rows), "by_status": st, "segments": len({r.segment for r in rows}),
            "failed_frames": [r.source_frame for r in rows if r.status == "failed"][:50]}
