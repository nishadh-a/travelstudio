"""DaVinci Resolve adapter: import the edit into a NEW project and prove it frame-accurately (plan T13, A7).

    python -m travelstudio.interchange.resolve --project P [--dry-run] [--import] [--pilot [SEQS]] [--out DIR]

Safety (owner rules): the adapter only ever CREATES a project, named `<prefix> rc<n>` with the next free n; it never
loads, modifies, deletes, closes or overwrites an existing project, never quits Resolve, and refuses to run while a
render (ffmpeg, or a Resolve render on the open project) is going. The real project directory is read-only: the
catalog is copied (sqlite backup of a `mode=ro` connection) into the work directory and every output lands there.

Import (in this order, inside the new project):
1. project settings first: timeline 1920x1080 at 29.97 NDF (30000/1001), proxy mode "when available"; verified, or
   the run stops before any media is imported;
2. the ORIGINAL media into a media-pool folder by original path, then import -> validate -> retry (bounded) because
   pool items can come back empty right after import;
3. our edit proxies linked as Resolve proxy media (`LinkProxyMedia`) only where a proxy exists;
4. the timeline: OTIO (`ImportTimelineFromFile`, existing pool clips only) -> the same OTIO with every source start
   shifted by the clip's start timecode (only when some media carries one) -> our FCPXML -> `AppendToTimeline` with
   explicit source ranges (end exclusive) at explicit record frames. After each import the API-settable mix is applied
   (clip volume for gain_db, -100 dB for muted clips, V3 track disabled) and the timeline is read back and diffed
   (`interchange.roundtrip`); the first method whose diff is empty is recorded. Failed attempts stay in the project,
   renamed `... FAILED`. `all_paths` (default for the pilot) tries every method for the record.

What the API cannot do is listed as PENDING_MANUAL with exact instructions: speech dips (clip-volume keyframes),
the blurred-fill plate look (blur + cover scale on V1), unrendered photo moves, A2 narration and A3 music cues
(not part of the export yet), and anything the API refused.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import opentimelineio as otio

from travelstudio.catalog import db
from travelstudio.core.atomic import atomic_output
from travelstudio.core.models import EditDecision, EditMarker, Timeline, make_edit_id
from travelstudio.editorial.conform import realtime_tl_out
from travelstudio.interchange import fcpxml as fx
from travelstudio.interchange import otio_export as ox
from travelstudio.interchange import roundtrip as rt

PROJECT_PREFIX = "TravelStudio demo-trip"
PILOT_PREFIX = "TravelStudio pilot"
PILOT_TIMELINE = "timeline:m3_pilot_1"
DEFAULT_PILOT = (1, 10, 68, 69, 70)        # photo (CR3), Meta 30 fps, iPhone VFR, iPhone 29.97 -dissolve- DJI 29.97 (TC)
METHODS = ("otio", "otio_resolve", "fcpxml", "append")
REPORT_SCHEMA = "resolve_import@1"
POOL_FOLDER = "TravelStudio originals"
POOL_ROUNDS = 3
POOL_WAIT_S = 2.0
CREATE_TRIES = 5
MANIFEST = "paper_edit_b.json"
MUSIC_MANIFEST = "music_cues_b.json"
# (key, value, required): set on the NEW project before anything is imported
PROJECT_SETTINGS = (
    ("timelineFrameRate", "29.97", True),
    ("timelineDropFrameTimecode", "0", True),
    ("timelineResolutionWidth", "1920", True),
    ("timelineResolutionHeight", "1080", True),
    ("perfProxyMediaMode", "1", False),        # use proxies when available (keeps the Air responsive)
)


class ResolveError(RuntimeError):
    """The import cannot proceed safely (nothing is claimed as done)."""


class ResolveUnavailable(ResolveError):
    pass


# --- connection ---------------------------------------------------------------------------------------------------
def connect():
    """The live Resolve scripting app, with the environment set the way `travelstudio doctor --resolve-live` does."""
    from travelstudio.doctor import RESOLVE_API, RESOLVE_LIB, resolve_live
    probe = resolve_live()                        # a subprocess with a timeout first: scriptapp can hang
    if probe.detail.startswith(("no connection", "timed out", "probe failed")):
        raise ResolveUnavailable(f"Resolve not reachable: {probe.detail}")
    os.environ["RESOLVE_SCRIPT_API"] = RESOLVE_API
    os.environ["RESOLVE_SCRIPT_LIB"] = RESOLVE_LIB
    mod = str(Path(RESOLVE_API) / "Modules")
    if mod not in sys.path:
        sys.path.append(mod)
    try:
        import DaVinciResolveScript as dvr
    except ImportError as exc:
        raise ResolveUnavailable(f"DaVinciResolveScript not importable: {exc}") from exc
    r = dvr.scriptapp("Resolve")
    if r is None:
        raise ResolveUnavailable("scriptapp('Resolve') returned None: open Resolve, enable external scripting (Local)")
    return r


RENDER_PATTERNS = (["-lx", "ffmpeg"], ["-lf", "travelstudio.render.roughcut"])


def render_busy() -> Optional[str]:
    """A running ffmpeg or the film render (`travelstudio.render.roughcut`): never run Resolve and a render at the
    same time. Fails closed when the check itself fails."""
    for args in RENDER_PATTERNS:
        try:
            p = subprocess.run(["pgrep", *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"cannot check for a running render ({exc}); assuming busy"
        if p.returncode > 1:
            return f"pgrep failed ({p.returncode}: {p.stderr.strip()}); assuming busy"
        lines = [ln for ln in p.stdout.splitlines() if ln.strip() and str(os.getpid()) != ln.split()[0]]
        if lines:
            return "; ".join(lines)[:300]
    return None


# --- naming / the new project ------------------------------------------------------------------------------------
def next_rc_name(existing: Sequence[str], prefix: str) -> str:
    pat = re.compile(rf"^{re.escape(prefix)} rc([1-9][0-9]*)$")
    used = [int(m[1]) for n in existing if (m := pat.match(n))]
    return f"{prefix} rc{max(used, default=0) + 1}"


def create_project(pm, prefix: str):
    """CreateProject only (never Load/Delete/Close). A name Resolve refuses (not unique) moves on to the next n."""
    names = list(pm.GetProjectListInCurrentFolder() or [])
    n = int(next_rc_name(names, prefix).rsplit(" rc", 1)[1])
    tried = []
    for k in range(CREATE_TRIES):
        name = f"{prefix} rc{n + k}"
        if name in names:
            continue
        tried.append(name)
        project = pm.CreateProject(name)
        if project is not None and project.GetName() != name:
            raise ResolveError(f"CreateProject({name!r}) returned a project named {project.GetName()!r}; stopping")
        if project is not None:
            cur = pm.GetCurrentProject()
            if cur is None or cur.GetName() != name:
                raise ResolveError(f"created {name!r} but it is not the open project; stopping")
            return project, name
    raise ResolveError(f"could not create a new project (tried {tried}); no existing project was touched")


_SCRATCH = re.compile(r"^(New Project|Untitled Project)( \d+)?$")


def switch_check(pm, prefixes: Sequence[str]) -> dict:
    """CreateProject closes the project that is open, unsaved changes included (no API reports them). Allowed
    without --switch-ok only when that is nothing, an empty scratch project (`New Project N` / `Untitled Project`
    with no timelines), or an adapter PILOT project whose timelines are all adapter-made (`<name> [method]`,
    `... FAILED`). A full `M3 rc<n>` project is where the owner does the manual work: never closed silently."""
    cur = rt._try(pm, "GetCurrentProject")
    name = rt._try(cur, "GetName") if cur is not None else None
    timelines = rt._try(cur, "GetTimelineCount") if cur is not None else None
    pilot = bool(name) and re.fullmatch(rf"{re.escape(PILOT_PREFIX)} rc[1-9][0-9]*", name) is not None
    names = [rt._try(cur.GetTimelineByIndex(i), "GetName") or "" for i in range(1, (timelines or 0) + 1)] \
        if pilot else []
    untouched = pilot and all(re.search(rf"\[({'|'.join(METHODS)})\]( #\d+)?( FAILED)?$", n) for n in names)
    scratch = bool(name) and bool(_SCRATCH.match(name)) and timelines == 0
    return {"open_project": name, "timelines": timelines, "adapter_pilot": untouched, "empty_scratch": scratch,
            "safe": cur is None or untouched or scratch}


def save_own_project(pm, name: str) -> bool:
    cur = pm.GetCurrentProject()
    if cur is None or cur.GetName() != name:
        return False
    return bool(pm.SaveProject())


# --- settings -----------------------------------------------------------------------------------------------------
def set_setting(obj, key: str, value: str) -> bool:
    fn = getattr(obj, "SetSetting", None)
    ok = False
    if fn is not None:
        try:
            ok = bool(fn(key, value))
        except Exception:
            ok = False
    if not ok and hasattr(obj, "SetSettings"):
        try:
            ok = bool(obj.SetSettings({key: value}))
        except Exception:
            ok = False
    return ok


def _same_setting(key: str, got, want: str) -> bool:
    if key == "timelineFrameRate":
        g = rt._num(got)
        return g is not None and abs(g - float(want)) <= rt.FPS_TOL
    return str(got) == want


def configure_project(project) -> dict:
    applied = {}
    for key, value, required in PROJECT_SETTINGS:
        ok = set_setting(project, key, value)
        got = rt.get_setting(project, key)
        applied[key] = {"set": ok, "value": got, "required": required, "ok": _same_setting(key, got, value)}
        if required and not applied[key]["ok"]:
            raise ResolveError(f"project setting {key}={value!r} did not stick (reads {got!r}); stopping before "
                               f"any import")
    return {"applied": applied, "verified": True,
            "timelinePlaybackFrameRate": rt.get_setting(project, "timelinePlaybackFrameRate")}


# --- media pool ---------------------------------------------------------------------------------------------------
def _props(mpi) -> dict:
    p = rt._try(mpi, "GetClipProperty")
    return p if isinstance(p, dict) else {}


def clip_problem(props: Mapping, path: str, kind: str) -> Optional[str]:
    """None when a pool item is usable for `path`; otherwise why not (empty right after import, wrong file ...)."""
    fp = props.get("File Path")
    if not fp:
        return "no properties yet"
    if rt.nfc(fp) != rt.nfc(path):
        return f"file path {fp!r}"
    if kind == "still":
        return None if props.get("Type") else "no clip type"
    fps = rt._num(props.get("FPS"))
    frames = rt._num(props.get("Frames"))
    if not fps or fps <= 0:
        return "no frame rate"
    if not frames or frames <= 0:
        return "no frame count"
    return None


_SEQUENCE = re.compile(r"\[\d+-\d+\]\.[A-Za-z0-9]+$")


@dataclass
class PoolResult:
    items: dict
    failed: dict
    rounds: int
    log: list


def ensure_media(media_pool, folder, media: Mapping[str, str], *, sleep: Callable[[float], None] = time.sleep,
                 rounds: int = POOL_ROUNDS, wait_s: float = POOL_WAIT_S) -> PoolResult:
    """Import every path once, then validate; items still invalid after a wait are deleted from OUR pool folder and
    re-imported. At most `rounds` import/validate rounds."""
    items: dict[str, object] = {}
    unknown: list = []
    log: list[str] = []
    key = {rt.nfc(p): p for p in media}                     # Resolve may hand back NFD paths
    for c in rt._try(folder, "GetClipList") or []:          # a resumed folder: reuse what is there
        fp = key.get(rt.nfc(_props(c).get("File Path") or ""))
        if fp is not None:
            items.setdefault(fp, c)
    pending = [p for p in media if p not in items]
    n = 0
    for n in range(1, rounds + 1):
        if pending:
            # stills one call each: Resolve groups consecutively numbered stills imported together into ONE image
            # sequence clip ('081A[3122-3123].CR3', M3 rc1); videos go in one batch
            batch = [p for p in pending if media[p] == "video"]
            calls = ([batch] if batch else []) + [[p] for p in pending if media[p] != "video"]
            got = []
            for call in calls:
                got += rt._try(media_pool, "ImportMedia", call) or []
            seq = [c for c in got if _SEQUENCE.search(_props(c).get("File Path") or "")]
            if seq:
                rt._try(media_pool, "DeleteClips", seq)
                log.append(f"round {n}: dropped {len(seq)} image-sequence clip(s) Resolve grouped")
                got = [c for c in got if c not in seq]
            log.append(f"round {n}: imported {len(got)} of {len(pending)}")
            for c in got:
                raw = _props(c).get("File Path")
                fp = key.get(rt.nfc(raw or ""))
                if fp is not None and fp not in items:
                    items[fp] = c
                elif not raw:
                    unknown.append(c)
        bad = _validate(items, unknown, media)
        if not bad:
            break
        sleep(wait_s)
        bad = _validate(items, unknown, media)
        if not bad:
            n += 1
            break
        if n == rounds:
            break                                            # last round: keep what is there, report it
        stale = [items.pop(p) for p in bad if p in items]
        if stale:
            ok = rt._try(media_pool, "DeleteClips", stale)       # only items this run just created
            log.append(f"round {n}: {'dropped' if ok else 'could not drop'} {len(stale)} invalid pool items; "
                       f"re-importing")
        pending = list(bad)
    bad = _validate(items, unknown, media)
    failed = {}
    for p in bad:
        c = items.get(p)
        failed[p] = "not imported" if c is None else clip_problem(_props(c), p, media[p])
    return PoolResult(items={p: c for p, c in items.items() if p not in failed}, failed=failed, rounds=n, log=log)


def _validate(items: dict, unknown: list, media: Mapping[str, str]) -> list[str]:
    key = {rt.nfc(p): p for p in media}
    for c in list(unknown):
        raw = _props(c).get("File Path")
        if raw:
            unknown.remove(c)
            fp = key.get(rt.nfc(raw))
            if fp is not None and fp not in items:
                items[fp] = c
    return [p for p in media if p not in items or clip_problem(_props(items[p]), p, media[p]) is not None]


def link_proxies(items: Mapping[str, object], proxies: Mapping[str, str]) -> dict:
    out = {}
    for path, proxy in sorted(proxies.items()):
        mpi = items.get(path)
        if mpi is None:
            out[path] = {"proxy": proxy, "status": "failed", "reason": "original not in the media pool"}
            continue
        ok = bool(rt._try(mpi, "LinkProxyMedia", proxy))
        got = _props(mpi).get("Proxy Media Path")
        if ok and got and rt.nfc(got) != rt.nfc(proxy):
            ok = False
        status = "failed" if not ok else "linked" if got else "linked_unverified"
        out[path] = {"proxy": proxy, "status": status,
                     **({} if ok else {"reason": "LinkProxyMedia refused (not linked; originals are used)"})}
    return out


# --- Resolve-adapted OTIO ---------------------------------------------------------------------------------------
def resolve_otio(src: Path, dst: Path, offsets: Mapping[str, int], tl_rate: Fraction,
                 vfr: Optional[Mapping[str, tuple]] = None, substitutes: Optional[Mapping[str, str]] = None) -> int:
    """The same OTIO adapted to two quirks measured on Resolve 21.1.1 (T13 pilot), written beside it:
    - media with a start timecode: a plain OTIO source start (from the first frame) is read as absolute timecode and
      the clip is RELINKED TO ANOTHER FILE whose timecode range covers it, so each start (and the media's available
      range) is moved by the media's start timecode;
    - clips at another rate than the timeline: Resolve floors the source start onto the timeline frame grid (a 30 fps
      start at 21.000 s becomes 20.988 s, one frame early), so those starts are written ON the timeline grid, rounded
      up, which lands inside the intended source frame.
    - VFR media (`vfr`: path -> (Resolve's own rate, Resolve's frame count)): Resolve addresses the file in real time
      at its own constant rate, so a realtime event is written from `src_real_in` at that rate, at 100 % (no warp),
      with the media range Resolve sees (a nominal-axis range longer than that makes Resolve relink the clip).
    Returns the number of clips changed (0 = nothing to adapt)."""
    tl = otio.adapters.read_from_file(str(src))
    n = 0
    rate = float(tl_rate)
    vfr = vfr or {}
    substitutes = substitutes or {}
    for clip in tl.find_clips():
        meta = clip.metadata.get(ox.NS) or {}
        orig = ox.url_to_path(clip.media_reference.target_url)
        if orig in substitutes:              # a reported stand-in (media.still_substitute); the original is kept
            clip.media_reference.target_url = Path(substitutes[orig]).as_uri()
            clip.metadata.setdefault(ox.NS, {})["substitute_for"] = orig
            n += 1
            continue
        if meta.get("source_axis") in ("still", "render"):
            continue
        path = ox.url_to_path(clip.media_reference.target_url)
        off = offsets.get(path) or 0
        sr = clip.source_range
        src_rate = Fraction(sr.start_time.rate).limit_denominator(1001)
        if path in vfr and meta.get("timing_mode") == "realtime":
            r_rate, r_frames = vfr[path]
            r_rate = Fraction(r_rate)
            for e in [e for e in clip.effects if isinstance(e, otio.schema.LinearTimeWarp)]:
                clip.effects.remove(e)
            start_s = Fraction(meta["src_real_in"])
            if r_rate != tl_rate and r_rate <= tl_rate * Fraction(101, 100):
                start_s = Fraction(math.ceil(start_s * tl_rate - Fraction(1, 10 ** 6))) / tl_rate
            clip.source_range = otio.opentime.TimeRange(
                otio.opentime.RationalTime(float(start_s * tl_rate), rate),
                otio.opentime.RationalTime(sr.duration.value_rescaled_to(rate), rate))
            clip.media_reference.available_range = otio.opentime.TimeRange(
                otio.opentime.RationalTime(0, float(r_rate)), otio.opentime.RationalTime(r_frames, float(r_rate)))
            clip.metadata.setdefault(ox.NS, {})["resolve_adapt"] = {"vfr_real_time_rate": str(r_rate),
                                                                     "tc_offset_frames": off}
            n += 1
            continue
        # grid-snap only clips at or below the timeline rate (30 / 25 fps): a 29.97 grid step is 4 frames at 120 fps
        mismatch = src_rate != tl_rate and src_rate <= tl_rate * Fraction(101, 100)
        if not off and not mismatch:
            continue
        if not mismatch:          # timecode only: stay exact on the clip's own rate
            clip.source_range = otio.opentime.TimeRange(
                otio.opentime.RationalTime(sr.start_time.value + off, sr.start_time.rate), sr.duration)
        else:
            start_s = Fraction(sr.start_time.value).limit_denominator(10 ** 6) / src_rate
            start_s = Fraction(math.ceil(start_s * tl_rate - Fraction(1, 10 ** 6))) / tl_rate
            start_s += Fraction(off) / src_rate
            clip.source_range = otio.opentime.TimeRange(
                otio.opentime.RationalTime(float(start_s * tl_rate), rate),
                otio.opentime.RationalTime(sr.duration.value_rescaled_to(rate), rate))
        ar = clip.media_reference.available_range
        if ar is not None and off:
            clip.media_reference.available_range = otio.opentime.TimeRange(
                otio.opentime.RationalTime(off, ar.start_time.rate), ar.duration)
        clip.metadata.setdefault(ox.NS, {})["resolve_adapt"] = {"tc_offset_frames": off, "grid_start": mismatch}
        n += 1
    with atomic_output(Path(dst)) as tmp:
        tmp.write_bytes((otio.adapters.write_to_string(tl, "otio_json") + "\n").encode("utf-8"))
    return n


def fps_value(rate: Fraction) -> str:
    """Resolve's clip-attribute frame-rate string for an exact rate."""
    if rate == Fraction(30000, 1001):
        return "29.97"
    if rate == Fraction(24000, 1001):
        return "23.976"
    if rate == Fraction(60000, 1001):
        return "59.94"
    if rate.denominator == 1:
        return str(rate.numerator)
    return f"{float(rate):.3f}"


def vfr_rate(frames: int, real_s: float) -> Fraction:
    """The constant rate that puts a VFR file's frames on its REAL timeline: Resolve's frame count over the real
    duration, rounded to an integer (Resolve itself picked 26 for the 361-frame, 13.87 s iPhone clip; T13 rc1)."""
    return Fraction(max(1, round(frames / real_s)))


def set_clip_rates(items: Mapping[str, object], rates: Mapping[str, Fraction],
                   vfr: Optional[Mapping[str, float]] = None) -> dict:
    """Resolve guesses a clip rate of its own (a 29.97 iPhone file as 30, a VFR file as its average, 26): set each
    video clip to its NOMINAL rate (the EDL's frame axis, T12 contract) before any timeline exists, and verify."""
    out = {}
    for path, rate in sorted(rates.items()):
        mpi = items.get(path)
        if mpi is None:
            continue
        props = _props(mpi)
        before = rt._num(props.get("FPS"))
        if vfr and path in vfr:
            # real-time axis (see roundtrip.expected_events): set deterministically, never inherit a forced value
            frames = rt._num(props.get("Frames"))
            if not frames:
                out[path] = {"from": before, "to": None, "read_back": before, "status": "failed",
                             "reason": "no frame count"}
                continue
            rate = vfr_rate(int(frames), vfr[path])
            if before is not None and abs(before - float(rate)) <= rt.FPS_TOL:
                out[path] = {"from": before, "to": fps_value(rate), "read_back": before,
                             "status": "ok (VFR real-time rate)"}
                continue
        if before is not None and abs(before - float(rate)) <= rt.FPS_TOL:
            continue
        ok = bool(rt._try(mpi, "SetClipProperty", "FPS", fps_value(rate)))
        after = rt._num(_props(mpi).get("FPS"))
        ok = ok and after is not None and abs(after - float(rate)) <= rt.FPS_TOL
        out[path] = {"from": before, "to": fps_value(rate), "read_back": after, "status": "set" if ok else "failed",
                     **({"axis": "VFR real-time"} if vfr and path in vfr else {})}
    return out


# --- plan ---------------------------------------------------------------------------------------------------------
@dataclass
class Plan:
    timeline_name: str
    timeline_id: str
    source: str
    inp: ox.ExportInputs
    layout: ox.Layout
    work_dir: Path
    otio_path: Path
    fcpxml_path: Path
    media: dict                       # original/render path -> "video" | "still" | "render"
    proxies: dict                     # original path -> edit proxy path
    rates: dict                       # video original path -> nominal src rate (set as the Resolve clip FPS)
    volumes: dict                     # (edit_id, track) -> dB applied through the API
    expected: list
    identity: Callable[[str], Optional[str]]
    tc_probe: Optional[Callable[[str], Optional[str]]] = None
    overrides: Optional[Mapping] = None
    intervals: Optional[Sequence[Mapping]] = None
    cues: list = field(default_factory=list)
    conventions: rt.Conventions = rt.RESOLVE_21
    export_report: Optional[dict] = None
    substitutes: dict = field(default_factory=dict)       # set by a run: original -> stand-in actually used
    vfr: tuple = ()                   # VFR video original paths used only in realtime
    vfr_durations: dict = field(default_factory=dict)     # those paths -> real duration (s)
    still_fallbacks: dict = field(default_factory=dict)   # photo original path -> render preview (stand-in)


def _volumes(layout: ox.Layout) -> dict:
    out = {}
    for name, items in layout.tracks.items():
        if not name.startswith("A"):
            continue
        for it in items:
            if it.is_gap:
                continue
            a = it.meta.get("audio") or {}
            if a.get("muted"):
                out[(it.edit_id, name)] = rt.MUTE_DB
            elif a.get("gain_db"):
                out[(it.edit_id, name)] = float(a["gain_db"])
    return out


def make_plan(inp: ox.ExportInputs, work_dir: Path, *, name: str, source: str,
              identity: Callable[[str], Optional[str]], tc_probe=None, overrides=None, intervals=None, cues=(),
              otio_path: Optional[Path] = None, fcpxml_path: Optional[Path] = None, export_report=None,
              conventions: rt.Conventions = rt.RESOLVE_21) -> Plan:
    work_dir = Path(work_dir)
    layout = ox.plan_layout(inp)
    stem = inp.timeline.timeline_id.split(":", 1)[1]
    if otio_path is None:
        otio_path = work_dir / "export" / f"{stem}.otio"
        with atomic_output(otio_path) as tmp:
            tmp.write_bytes(ox.otio_text(inp, layout)[0].encode("utf-8"))
    if fcpxml_path is None:
        fcpxml_path = work_dir / "export" / f"{stem}.fcpxml"
        with atomic_output(fcpxml_path) as tmp:
            tmp.write_bytes(fx.build_fcpxml(inp, layout)[0].encode("utf-8"))
    media = {}
    for items in layout.tracks.values():
        for it in items:
            if not it.is_gap:
                media[it.media.path] = ("render" if it.media.kind == "render" else
                                        "still" if it.media.still else "video")
    proxies = {inp.originals[a]: p for a, p in sorted(inp.proxies.items()) if a in inp.originals}
    volumes = _volumes(layout)
    rates = {inp.originals[a]: x.rate for a, x in sorted(inp.assets.items())
             if x.rate is not None and inp.originals.get(a) in media}
    modes: dict[str, set] = {}
    for d in inp.decisions:
        modes.setdefault(d.asset_id, set()).add(d.timing_mode)
    # VFR files used only in realtime keep Resolve's real-time rate; a slow-motion use needs the nominal frame axis
    vfr = tuple(sorted(inp.originals[a] for a, x in inp.assets.items()
                       if x.vfr and x.rate is not None and inp.originals.get(a) in media
                       and modes.get(a) == {"realtime"}))
    dur = {inp.originals[a]: float(x.duration) for a, x in inp.assets.items()
           if inp.originals.get(a) in vfr and x.duration}
    vfr = tuple(p for p in vfr if p in dur)
    return Plan(rates=rates, vfr=vfr, vfr_durations=dur, timeline_name=inp.timeline.name, timeline_id=inp.timeline.timeline_id, source=source, inp=inp,
                layout=layout, work_dir=work_dir, otio_path=Path(otio_path), fcpxml_path=Path(fcpxml_path),
                media=media, proxies=proxies, volumes=volumes, expected=rt.expected_events(layout, volumes),
                identity=identity, tc_probe=tc_probe, overrides=overrides, intervals=intervals, cues=list(cues),
                conventions=conventions, export_report=export_report)


# --- importers ------------------------------------------------------------------------------------------------------
def _import_file(media_pool, path: Path, name: str, folder):
    opts = {"timelineName": name, "importSourceClips": False, "sourceClipsFolders": [folder]}
    return rt._try(media_pool, "ImportTimelineFromFile", str(path), opts)


def _tag(path: str, edit_id: str) -> str:
    return f"{Path(path).name} [{edit_id}]"


def append_end(s: Fraction, n: int, src_rate: Fraction, tl_rate: Fraction) -> Optional[int]:
    """Resolve floors endFrame and floors the record length (T13 pilot): the smallest integer end E with
    floor((E - s) * tl_rate / src_rate) == n, or None when no integer end gives exactly n frames."""
    e0 = math.floor(Fraction(s) + Fraction(n) * src_rate / tl_rate) - 1
    for E in range(max(e0, math.ceil(s)), e0 + 4):
        if math.floor((E - Fraction(s)) * tl_rate / src_rate) == n:
            return E
    return None


def _append(project, media_pool, plan: Plan, items: Mapping[str, object], name: str):
    """Build the timeline clip by clip: explicit source ranges (endFrame EXCLUSIVE, exact fractional ends kept),
    explicit record frames, then retime / enable / dissolves through the API."""
    tl = rt._try(media_pool, "CreateEmptyTimeline", name)
    if tl is None:
        return None, ["CreateEmptyTimeline failed"]
    rt._try(project, "SetCurrentTimeline", tl)
    errors = []
    start = int(rt._try(tl, "GetStartFrame") or 0)
    need = {"video": 0, "audio": 0}
    for e in plan.expected:
        need[e.kind] = max(need[e.kind], e.index)
    for kind, n in need.items():
        for _ in range(n):                                   # bounded: never loops on a lying API
            if (rt._try(tl, "GetTrackCount", kind) or 0) >= n:
                break
            if not (rt._try(tl, "AddTrack", kind, "stereo") if kind == "audio" else rt._try(tl, "AddTrack", kind)):
                break
        if (rt._try(tl, "GetTrackCount", kind) or 0) < n:
            errors.append(f"could not get {n} {kind} tracks")
    placed = {}
    tl_rate = plan.layout.timeline.rate
    for e in sorted(plan.expected, key=lambda x: (x.kind != "video", x.index, x.tl_in)):
        mpi = items.get(e.path)
        if mpi is None:
            errors.append(f"{e.edit_id} {e.track}: no pool item")
            continue
        n = e.tl_out - e.tl_in
        if e.still:
            s, en = 0, n
        elif e.scalar == 1:
            s = Fraction(math.floor(e.src_in))           # Resolve floors startFrame: place on the frame it shows
            en = append_end(s, n, e.src_rate, tl_rate)
            if en is None:
                errors.append(f"{e.edit_id} {e.track}: no integer endFrame gives {n} record frames")
                continue
        else:
            s, en = e.src_in, math.ceil(e.src_out - Fraction(1, 10 ** 6))      # then retimed to n frames
        s = int(s) if Fraction(s).denominator == 1 else float(s)
        info = {"mediaPoolItem": mpi, "startFrame": s, "endFrame": int(en),
                "mediaType": 1 if e.kind == "video" else 2, "trackIndex": e.index, "recordFrame": start + e.tl_in}
        got = rt._try(media_pool, "AppendToTimeline", [info]) or []
        if not got:
            errors.append(f"{e.edit_id} {e.track}: AppendToTimeline refused")
            continue
        item = got[0]
        rt._try(item, "SetName", _tag(e.path, e.edit_id))
        if not e.still and e.scalar != 1:
            if not rt._try(item, "SetSpeed", {"Percentage": float(e.scalar) * 100.0, "RippleTimeline": False}):
                errors.append(f"{e.edit_id} {e.track}: SetSpeed refused")
        if not e.enabled:
            rt._try(item, "SetClipEnabled", False)
        placed[(e.edit_id, e.track)] = item
    where = lambda: {k: (rt._try(i, "GetStart"), rt._try(i, "GetEnd")) for k, i in placed.items()}   # noqa: E731
    before = where()
    for c in plan.layout.cuts:
        if c.track.startswith("A"):
            continue        # audio crossfades are left to the editor (PENDING_MANUAL transition.verify)
        item, position = placed.get((c.edit_ids[1], c.track)), "start"
        if item is None:    # a dissolve into a gap (e.g. V2 under a fill_frame clip): on the outgoing clip's end
            item, position = placed.get((c.edit_ids[0], c.track)), "end"
        opts = {"type": "Cross Dissolve", "category": "simple", "position": position, "alignment": "center",
                "duration": c.frames}
        if item is None or rt._try(item, "AddTransition", opts) is None:
            errors.append(f"{c.edit_ids[1]} {c.track}: AddTransition dissolve:{c.frames} refused")
    moved = {k: (before[k], v) for k, v in where().items() if v != before[k]}
    if moved:
        errors.append(f"AddTransition moved clips: {moved}")
    return tl, errors


def _items_by_event(timeline, plan: Plan) -> dict:
    """(edit_id, track) -> live TimelineItem, by the `[edit_id]` name tag, else by track + record start."""
    start = int(rt._try(timeline, "GetStartFrame") or 0)
    exp = {(e.track, e.tl_in): e for e in plan.expected}
    out = {}
    for kind, letter in (("video", "V"), ("audio", "A")):
        for idx in range(1, (rt._try(timeline, "GetTrackCount", kind) or 0) + 1):
            for item in rt._try(timeline, "GetItemListInTrack", kind, idx) or []:
                if rt._try(item, "GetType") == "transition":
                    continue
                track = f"{letter}{idx}"
                m = rt._TAG.search(rt._try(item, "GetName") or "")
                if m:
                    out[(m[1], track)] = item
                else:
                    e = exp.get((track, (rt._try(item, "GetStart") or 0) - start))
                    if e is not None:
                        out.setdefault((e.edit_id, track), item)
    return out


def apply_mix(timeline, plan: Plan) -> dict:
    """What the API can set: clip volume (gain_db; -100 dB for muted clips) and the disabled V3 track."""
    applied, failed = [], []
    live = _items_by_event(timeline, plan)
    for (edit_id, track), db_ in sorted(plan.volumes.items()):
        item = live.get((edit_id, track))
        what = "mute" if db_ == rt.MUTE_DB else "gain"
        ok = item is not None and bool(rt._try(item, "SetProperties", {"AudioVolume": db_}) or
                                       rt._try(item, "SetProperty", "AudioVolume", db_))
        (applied if ok else failed).append({"edit_id": edit_id, "track": track, "what": what, "db": db_})
    if "V3" in plan.layout.tracks and (rt._try(timeline, "GetTrackCount", "video") or 0) >= 3:
        if rt._try(timeline, "GetIsTrackEnabled", "video", 3):
            ok = bool(rt._try(timeline, "SetTrackEnable", "video", 3, False))
            (applied if ok else failed).append({"edit_id": None, "track": "V3", "what": "track_disabled"})
    return {"applied": applied, "failed": failed}


# --- PENDING_MANUAL -----------------------------------------------------------------------------------------------
def _fr(x) -> Fraction:
    return Fraction(str(x))


def speech_dips(layout: ox.Layout, overrides: Optional[Mapping] = None,
                intervals: Optional[Sequence[Mapping]] = None) -> list[dict]:
    """The speech_dip@1 decisions as timeline frame ranges. `intervals` (the catalog's speech_dip@1 recipe params)
    win when given; otherwise the speech@2 spans the export carries per A clip (-60 dB), with the manifest's
    ambience-conflict partial dips and owner-added dips matched by asset + real source span."""
    rate = layout.timeline.rate
    aitems = [it for name, items in layout.tracks.items() if name.startswith("A") for it in items if not it.is_gap]
    out = []
    if intervals is not None:
        ids = {it.edit_id: it for it in aitems}
        for iv in intervals:
            it = ids.get(iv.get("edit_id"))
            if it is None:
                continue
            out.append({"edit_id": it.edit_id, "track": it.track, "clip": Path(it.media.path).name,
                        "tl_in": int(iv["tl_in"]), "tl_out": int(iv["tl_out"]), "depth_db": float(iv["gain_db"]),
                        "fade_ms": int(iv.get("fade_ms", 120)),
                        "origin": "owner_added" if iv.get("owner_added") else
                        "ambience_conflict" if iv.get("ambience_conflict") else "speech_dip@1"})
        return sorted(out, key=lambda d: (d["track"], d["tl_in"]))
    overrides = overrides or {}
    conflicts = list(overrides.get("ambience_conflict_list") or [])
    for it in aitems:
        sm = (it.meta.get("audio") or {}).get("speech_mute") or {}
        merged: list[list] = []                      # merged like editorial.edl.speech_intervals
        for (f0, f1), (rs, re_) in sorted(zip(sm.get("spans_tl") or [], sm.get("spans_src_real") or [])):
            rs, re_ = _fr(rs), _fr(re_)
            if merged and f0 <= merged[-1][1]:
                merged[-1] = [merged[-1][0], max(merged[-1][1], f1), merged[-1][2], max(merged[-1][3], re_)]
            else:
                merged.append([f0, f1, rs, re_])
        for f0, f1, rs, re_ in merged:
            depth, origin = -60.0, "speech@2"
            for c in conflicts:
                if c["asset_id"] == it.meta["asset_id"] and _fr(c["src_real_in"]) < re_ and _fr(c["src_real_out"]) > rs:
                    depth, origin = float(c["gain_db"]), "ambience_conflict"
            out.append({"edit_id": it.edit_id, "track": it.track, "clip": Path(it.media.path).name, "tl_in": f0,
                        "tl_out": f1, "depth_db": depth, "fade_ms": 120, "origin": origin})
    for o in overrides.get("owner_added") or []:
        rs, re_ = _fr(o["src_real_in"]), _fr(o["src_real_out"])
        for it in aitems:
            ri, ro = _fr(it.meta["src_real_in"]), _fr(it.meta["src_real_out"])
            if it.meta["asset_id"] != o["asset_id"] or not (rs < ro and re_ > ri):
                continue
            k = Fraction(1) / it.scalar if it.scalar else Fraction(1)
            f0 = it.tl_in + math.floor((max(rs, ri) - ri) * k * rate)
            f1 = it.tl_in + math.ceil((min(re_, ro) - ri) * k * rate)
            out.append({"edit_id": it.edit_id, "track": it.track, "clip": Path(it.media.path).name,
                        "tl_in": max(it.tl_in, f0), "tl_out": min(it.tl_out, f1), "depth_db": float(o["gain_db"]),
                        "fade_ms": int(o.get("fade_ms", 120)), "origin": "owner_added"})
    return sorted(out, key=lambda d: (d["track"], d["tl_in"], d["origin"]))


def pending_manual(plan: Plan, tl_start: int = 108000, mix_failed: Sequence[Mapping] = (),
                   transitions_pending: Optional[Sequence[Mapping]] = None) -> list[dict]:
    """`transitions_pending`: the read-back's unmatched audio crossfades (None = not read back: list every cut)."""
    rate = plan.layout.timeline.rate
    tc = lambda f: rt.frames_to_tc(tl_start + f, rate)         # noqa: E731
    out = []
    for d in speech_dips(plan.layout, plan.overrides, plan.intervals):
        fade = math.ceil(d["fade_ms"] / 1000 * float(rate))
        out.append({**d, "kind": "speech_dip", "status": "PENDING_MANUAL",
                    "record_tc_in": tc(d["tl_in"]), "record_tc_out": tc(d["tl_out"]),
                    "instructions": (f"{d['track']} clip '{d['clip']}' ({d['edit_id']}): clip-volume keyframes "
                                     f"0 dB -> {d['depth_db']:g} dB over {d['fade_ms']} ms (~{fade} frames) ending at "
                                     f"{tc(d['tl_in'])}, hold to {tc(d['tl_out'])}, back to 0 dB over "
                                     f"{d['fade_ms']} ms. Keyframes only: the source audio stays on the timeline "
                                     f"(reversible). The scripting API has no volume keyframes.")})
    log = plan.layout.log
    ids = lambda c: sorted({i for (k, _), v in log.uses.items() if k == c for i in v})   # noqa: E731
    if ids("framing.blurred_fill"):
        out.append({"kind": "framing.blurred_fill", "status": "PENDING_MANUAL", "edit_ids": ids("framing.blurred_fill"),
                    "instructions": "V1 holds each ORIGINAL as the background-plate layer and V2 the same clip fit "
                                    "(timelineInputResMismatchBehavior scaleToFit). The blur look is not settable by "
                                    "the API: per V1 clip apply Zoom to cover 1920x1080 plus a Gaussian blur / "
                                    "darken matching blurred_fill@1, or relink V1 to the pre-rendered plates "
                                    "(render.framing) when T16 writes them."})
    if ids("photo.move_unrendered"):
        out.append({"kind": "photo.move_unrendered", "status": "PENDING_MANUAL",
                    "edit_ids": ids("photo.move_unrendered"),
                    "instructions": "V2 shows the ORIGINAL still with no move (the move clips are not rendered yet); "
                                    "replace with the T14 photo_move render, or animate Zoom/Position on V2."})
    if ids("audio.speech_unanalyzed"):
        out.append({"kind": "audio.speech_unanalyzed", "status": "PENDING_MANUAL",
                    "edit_ids": ids("audio.speech_unanalyzed"),
                    "instructions": "speech never analysed for these clips: listen and dip manually (N8)."})
    todo = (plan.layout.cuts if transitions_pending is None else
            [c for c in plan.layout.cuts if any(p["track"] == c.track and p["cut_frame"] == c.frame
                                                for p in transitions_pending)])
    if todo:
        out.append({"kind": "transition.verify", "status": "PENDING_MANUAL",
                    "cuts": [{"track": c.track, "record_tc": tc(c.frame), "frames": c.frames,
                              "edit_ids": list(c.edit_ids)} for c in todo],
                    "instructions": "add / check a centred crossfade of the listed length at each record timecode "
                                    "(not confirmed in the read-back)."})
    for f in mix_failed:
        out.append({"kind": "audio.volume", "status": "PENDING_MANUAL", **f,
                    "instructions": f"set clip volume {f.get('db')} dB on {f.get('track')} {f.get('edit_id')} "
                                    f"(the API refused; the read-back diff fails until it is set)."})
    for orig, sub in sorted(plan.substitutes.items()):
        out.append({"kind": "media.still_substitute", "status": "PENDING_MANUAL", "original": orig, "substitute": sub,
                    "instructions": f"the photo {Path(orig).name} is a stand-in ({Path(sub).name}, 2048 px render "
                                    f"preview): relink the clip to the original once Resolve imports it"})
    for c in plan.cues:
        out.append({**c, "status": "PENDING_MANUAL", "record_tc_in": tc(c["tl_in"]), "record_tc_out": tc(c["tl_out"])})
    return out


def manifest_cues(root: Path, manifest: Mapping) -> list[dict]:
    """A2 narration / A3 music cue records (not EditDecisions, so not in the export): placement instructions."""
    tracks = (manifest.get("edl") or {}).get("tracks") or {}
    music = {}
    mpath = root / "manifests" / MUSIC_MANIFEST
    if mpath.exists():
        for c in json.loads(mpath.read_text(encoding="utf-8")).get("cues") or []:
            music[c.get("cue")] = c
    out = []
    for rec in tracks.get("A2") or []:
        pid = rec.get("passage_id", "")
        wav = root / "reviews" / "cp4b_samples" / f"sarvam_varun_{pid.lower()}_hi.wav"
        out.append({"kind": "narration_cue", "track": "A2", "passage_id": pid, "segment": rec.get("segment"),
                    "tl_in": rec["tl_in"], "tl_out": rec["tl_out"], "status_in_edl": rec.get("status"),
                    "file": str(wav) if wav.exists() else None,
                    "instructions": f"A2: place narration {pid} segment {rec.get('segment')} at the record in point "
                                    f"(not exported: narration is a cue record)."})
    for rec in tracks.get("A3") or []:
        m = music.get(rec.get("cue")) or {}
        f = (root / m["music"]) if m.get("music") else None
        out.append({"kind": "music_cue", "track": "A3", "cue": rec.get("cue"), "cue_kind": rec.get("kind"),
                    "tl_in": rec["tl_in"], "tl_out": rec["tl_out"],
                    "file": str(f) if f is not None and f.exists() else None, "src_s": m.get("src"),
                    "fade_in_s": m.get("fade_in_s"), "fade_out": m.get("fade_out"), "duck": m.get("duck"),
                    "instructions": ("A3: " + (f"place {m.get('music')} source {m.get('src')} s" if m.get("music")
                                               else "no music (deliberate ambience break)") +
                                     (f", fade in {m.get('fade_in_s')} s" if m.get("fade_in_s") else "") +
                                     (f", fade out {m.get('fade_out')}" if m.get("fade_out") else "") +
                                     (f", duck {m.get('duck')}" if m.get("duck") else ""))})
    return out


# --- run ------------------------------------------------------------------------------------------------------------
def _counts(layout: ox.Layout) -> dict:
    counts = {"transitions": len(layout.cuts), "markers": len(layout.marks)}
    for name, items in layout.tracks.items():
        counts[f"{name}.clips"] = sum(1 for it in items if not it.is_gap)
    return counts


def _media_counts(plan: Plan) -> dict:
    kinds = list(plan.media.values())
    return {"videos": kinds.count("video"), "stills": kinds.count("still"), "renders": kinds.count("render"),
            "proxies": len(plan.proxies)}


def dry_run(resolve, plan: Plan, *, prefix: str) -> dict:
    """Read-only: what an import would do. Lists projects and the API version; creates nothing."""
    info = {"reachable": resolve is not None}
    names = []
    if resolve is not None:
        info.update(product=rt._try(resolve, "GetProductName"), version=rt._try(resolve, "GetVersionString"))
        pm = resolve.GetProjectManager()
        names = list(rt._try(pm, "GetProjectListInCurrentFolder") or [])
        cur = rt._try(pm, "GetCurrentProject")
        info["current_project"] = rt._try(cur, "GetName") if cur is not None else None
        info["rendering"] = rt._try(cur, "IsRenderingInProgress") if cur is not None else None
        info["database"] = rt._try(pm, "GetCurrentDatabase")
    tcs = {}
    if plan.tc_probe is not None:
        for p, k in sorted(plan.media.items()):
            if k == "video":
                t = plan.tc_probe(p)
                if t and not rt._is_zero_tc(t):
                    tcs[p] = t
    pend = pending_manual(plan)
    by_kind = {}
    for p in pend:
        by_kind[p["kind"]] = by_kind.get(p["kind"], 0) + 1
    return {"resolve": info, "existing_projects": len(names), "project_names": names,
            "next_project": next_rc_name(names, prefix) if resolve is not None else None,
            "timeline": {"name": plan.timeline_name, "id": plan.timeline_id, "source": plan.source,
                         "otio": str(plan.otio_path), "fcpxml": str(plan.fcpxml_path)},
            "counts": _counts(plan.layout), "media": _media_counts(plan),
            "settings_to_apply": {k: v for k, v, _ in PROJECT_SETTINGS},
            "import_chain": list(METHODS),
            "timecode": {"media_with_start_tc": len(tcs), "examples": dict(list(tcs.items())[:5])},
            "pending_manual": by_kind,
            "busy": render_busy()}


def run_import(resolve, plan: Plan, *, prefix: str, all_paths: bool = False, allow_switch: bool = False,
               sleep: Callable[[float], None] = time.sleep, busy: Optional[Callable[[], Optional[str]]] = None,
               reuse_pilot: Optional[str] = None, fresh_bin: bool = False) -> dict:
    """`reuse_pilot`: run the attempts inside that ALREADY OPEN adapter pilot project instead of creating one (new
    timelines get a `#k` run tag; nothing else in the project is changed). Never loads a project."""
    busy = busy or render_busy
    b = busy()
    if b:
        raise ResolveError(f"a render is running ({b}); never run Resolve and a render together")
    pm = resolve.GetProjectManager()
    cur = rt._try(pm, "GetCurrentProject")
    if cur is not None and rt._try(cur, "IsRenderingInProgress"):
        raise ResolveError("Resolve is rendering the open project; not starting")
    if reuse_pilot is not None:
        name = rt._try(cur, "GetName") if cur is not None else None
        ours = any(re.fullmatch(rf"{re.escape(p)} rc[1-9][0-9]*", reuse_pilot or "")
                   for p in (PILOT_PREFIX, PROJECT_PREFIX))
        if name != reuse_pilot or not ours:
            raise ResolveError(f"--reuse {reuse_pilot!r}: the open project is {name!r}; only an OPEN project this "
                               f"adapter created is reused (no project is ever loaded)")
        project, switch = cur, {"open_project": name, "reused": True}
    else:
        switch = switch_check(pm, (PROJECT_PREFIX, PILOT_PREFIX))
        if not switch["safe"] and not allow_switch:
            raise ResolveError(f"the open project {switch['open_project']!r} is not empty / not ours; creating a new "
                               f"project would close it. Save and close it in Resolve, or pass --switch-ok")
        project, name = create_project(pm, prefix)
    report = {"schema": REPORT_SCHEMA, "ok": False, "status": "started", "method": None,
              "resolve": {"product": rt._try(resolve, "GetProductName"), "version": rt._try(resolve, "GetVersionString")},
              "project": {"name": name, "created": reuse_pilot is None, "switched_from": switch},
              "timeline": {"name": plan.timeline_name, "id": plan.timeline_id, "source": plan.source},
              "exports": {"otio": str(plan.otio_path), "fcpxml": str(plan.fcpxml_path)},
              "counts": _counts(plan.layout), "media": _media_counts(plan), "attempts": [],
              "pool": {"imported": 0, "failed": {}, "rounds": 0, "log": []}, "proxies": {}, "clip_rates": {},
              "timecode": {"media_with_start_tc": 0, "clips": {}}, "audio": {"applied": [], "failed": []},
              "pending_manual": [], "saved": False}
    try:
        _run(resolve, pm, project, name, plan, report, all_paths=all_paths, sleep=sleep, busy=busy,
             fresh_bin=fresh_bin)
    except Exception as exc:                           # the new project exists: always say what happened to it
        report["ok"] = False
        report["status"] = f"error: {type(exc).__name__}: {exc}"
        try:
            report["saved"] = save_own_project(pm, name)
        except Exception as save_exc:                  # never mask the original error
            report["save_error"] = repr(save_exc)
        write_import_report(report, plan.work_dir)
        raise
    write_import_report(report, plan.work_dir)
    return report


def _run(resolve, pm, project, name: str, plan: Plan, report: dict, *, all_paths: bool, sleep, busy,
         fresh_bin: bool = False) -> None:
    report["settings"] = configure_project(project)
    mp = project.GetMediaPool()
    root = mp.GetRootFolder()
    bins = {rt._try(f, "GetName"): f for f in rt._try(root, "GetSubFolderList") or []}
    bin_name = POOL_FOLDER
    if fresh_bin:         # new pool items (Resolve re-detects each clip's own rate) in a new bin of this project
        k = 2
        while f"{POOL_FOLDER} #{k}" in bins:
            k += 1
        bin_name = f"{POOL_FOLDER} #{k}"
    folder = bins.get(bin_name) or rt._try(mp, "AddSubFolder", root, bin_name) or root
    report["pool_bin"] = bin_name
    rt._try(mp, "SetCurrentFolder", folder)
    existing = {rt._try(project.GetTimelineByIndex(i), "GetName")
                for i in range(1, (rt._try(project, "GetTimelineCount") or 0) + 1)}
    tag = ""
    if any(n and n.startswith(plan.timeline_name) for n in existing):
        k = 2
        while any(n and n.startswith(plan.timeline_name) and f" #{k}" in n for n in existing):
            k += 1
        tag = f" #{k}"
    report["run_tag"] = tag
    pool = ensure_media(mp, folder, plan.media, sleep=sleep)
    report["pool"] = {"imported": len(pool.items), "failed": pool.failed, "rounds": pool.rounds, "log": pool.log}
    substitutes = {}
    report["fallbacks"] = []
    for orig in sorted(dict(pool.failed)):
        sub = plan.still_fallbacks.get(orig)
        if plan.media.get(orig) != "still" or not sub:
            continue
        fb = ensure_media(mp, folder, {sub: "still"}, sleep=sleep)
        if sub in fb.items:
            pool.items[orig] = fb.items[sub]
            substitutes[orig] = sub
            report["fallbacks"].append({
                "construct": "media.still_substitute", "original": orig, "substitute": sub,
                "edit_ids": sorted({e.edit_id for e in plan.expected if e.path == orig}),
                "reason": f"Resolve did not import the original ({pool.failed[orig]})",
                "fallback": "the 2048 px render preview of the same photo stands in; the original path is kept in "
                            "the OTIO clip metadata (travelstudio.substitute_for); relink when Resolve imports it"})
    if substitutes:
        plan.expected = [dataclasses.replace(e, path=substitutes[e.path], media_kind="substitute")
                         if e.path in substitutes else e for e in plan.expected]
    plan.substitutes = substitutes
    report["clip_rates"] = set_clip_rates(pool.items, plan.rates, plan.vfr_durations)
    pool.failed = {p: r for p, r in pool.failed.items() if p not in substitutes}
    report["pool"]["failed"] = pool.failed
    vfr = {}
    for path in plan.vfr:
        pr = _props(pool.items[path]) if path in pool.items else {}
        frames = rt._num(pr.get("Frames"))
        if frames:
            # the INTENDED real-time rate, never the pool's value: a rate Resolve refused or snapped (it reads "26"
            # back as 24, T13 rc2) must fail the clip-fps check, not silently re-define the axis
            vfr[path] = (vfr_rate(int(frames), plan.vfr_durations[path]), int(frames))
    if vfr:
        exp = rt.expected_events(plan.layout, plan.volumes, {p: r for p, (r, _) in vfr.items()})
        plan.expected = [dataclasses.replace(e, path=substitutes[e.path], media_kind="substitute")
                         if e.path in substitutes else e for e in exp]
    report["vfr_axis"] = {p: {"resolve_rate": str(r), "resolve_frames": f, "addressed": "real time at Resolve's rate",
                              "pool_fps": rt._num(_props(pool.items[p]).get("FPS"))}
                          for p, (r, f) in vfr.items()}
    report["proxies"] = link_proxies(pool.items, plan.proxies)
    offsets, tc_detail = {}, {}
    for path, mpi in sorted(pool.items.items()):
        if plan.media.get(path) != "video":
            continue
        row = rt.start_timecode(_props(mpi), plan.tc_probe)
        if row["offset_frames"]:
            offsets[path] = row["offset_frames"]
            tc_detail[path] = row
    report["timecode"] = {"media_with_start_tc": len(offsets), "clips": tc_detail}
    chosen, chosen_tl, chosen_rt, mix = None, None, None, {"applied": [], "failed": []}
    for method in METHODS:
        if chosen is not None and not all_paths:
            break
        b = busy()
        if b:
            report["attempts"].append({"method": method, "skipped": f"a render started ({b}); stopped",
                                       "imported": False, "ok": None})
            break
        att = {"method": method}
        tl_name = f"{plan.timeline_name} [{method}]{tag}"
        errors = []
        if method == "otio_resolve":
            ad_path = plan.otio_path.with_name(plan.otio_path.stem + ".resolve.otio")
            att["adapted_clips"] = resolve_otio(plan.otio_path, ad_path, offsets, plan.layout.timeline.rate, vfr,
                                                plan.substitutes)
            if not att["adapted_clips"]:
                report["attempts"].append({**att, "skipped": "no start timecodes and no rate-mismatched clips: "
                                                             "identical to the plain OTIO", "imported": False,
                                           "ok": None})
                continue
            att["file"] = str(ad_path)
            timeline = _import_file(mp, ad_path, tl_name, folder)
        elif method == "otio":
            timeline = _import_file(mp, plan.otio_path, tl_name, folder)
        elif method == "fcpxml":
            timeline = _import_file(mp, plan.fcpxml_path, tl_name, folder)
        else:
            timeline, errors = _append(project, mp, plan, pool.items, tl_name)
        att["imported"] = timeline is not None
        if errors:
            att["errors"] = errors
        if timeline is None:
            att["ok"] = False
            report["attempts"].append(att)
            continue
        rt._try(project, "SetCurrentTimeline", timeline)
        m = apply_mix(timeline, plan)
        res = rt.verify(timeline, plan.expected, identity=plan.identity, tc_probe=plan.tc_probe,
                        conventions=plan.conventions, tl_rate=plan.layout.timeline.rate,
                        width=plan.layout.timeline.width, height=plan.layout.timeline.height,
                        cuts=plan.layout.cuts)
        j, md = rt.write_report(res, plan.work_dir, f"roundtrip_{method}", title=f"Resolve round trip ({method})")
        att.update(ok=res["ok"], counts=res["counts"], report=str(j), timeline=tl_name,
                   timeline_mismatches=res["timeline_mismatches"],
                   first_mismatches=[x for r in res["events"] for x in r["mismatches"]][:10],
                   transition_mismatches=res["transition_mismatches"][:10],
                   missing=res["missing"][:10], extra=res["extra"][:10], mix=m)
        report["attempts"].append(att)
        if res["ok"] and chosen is None:
            chosen, chosen_tl, chosen_rt, mix = method, timeline, res, m
        elif not res["ok"]:
            rt._try(timeline, "SetName", tl_name + " FAILED")
    if chosen_tl is not None:
        rt._try(project, "SetCurrentTimeline", chosen_tl)
    report["saved"] = save_own_project(pm, name)
    report["method"] = chosen
    report["ok"] = chosen is not None and report["saved"]
    report["status"] = ("pass" if report["ok"] else "validated but NOT saved" if chosen is not None
                        else "no import path passed validation")
    report["audio"] = mix
    tl_start = int((chosen_rt or {}).get("timeline", {}).get("start_frame") or 108000)
    report["pending_manual"] = pending_manual(
        plan, tl_start, mix_failed=mix["failed"],
        transitions_pending=None if chosen_rt is None else chosen_rt.get("transitions_pending"))
    for x in (chosen_rt or {}).get("src_time_anomalies", []):
        report["pending_manual"].append({"kind": "check.source_time", "status": "PENDING_MANUAL", **x,
                                         "instructions": f"{x['track']} {x['edit_id']}: two frame reads say source "
                                                         f"frame {x['frame_read']} but the API time says "
                                                         f"{x['time_shown_frame']}: check the first frame visually"})
    for x in (chosen_rt or {}).get("tail_overhangs", []):
        report["pending_manual"].append({"kind": "check.tail_overhang", "status": "PENDING_MANUAL", **x,
                                         "instructions": f"{x['track']} {x['edit_id']}: the event ends "
                                                         f"{x['frames_past_end']} frame(s) past the last frame of "
                                                         f"{Path(x['path']).name}: check the hold/black at its end"})
    report["roundtrip"] = (chosen_rt or {}).get("counts")


def import_md(report: dict) -> str:
    lines = [f"# Resolve import: {'PASS' if report['ok'] else 'FAIL'}", "",
             f"- project: **{report['project']['name']}** ({'new' if report['project'].get('created') else 'reused'}), "
             f"Resolve {report['resolve'].get('version')}",
             f"- timeline: {report['timeline']['name']} ({report['timeline']['source']})",
             f"- path that passed validation: **{report['method'] or 'none'}** (status: {report.get('status')})",
             f"- pool: {report['pool']['imported']} imported, {len(report['pool']['failed'])} failed "
             f"in {report['pool']['rounds']} round(s); proxies linked "
             f"{sum(1 for v in report['proxies'].values() if v['status'] == 'linked')}/{len(report['proxies'])}",
             f"- media with a start timecode: {report['timecode']['media_with_start_tc']}", "",
             "## Attempts", ""]
    for a in report["attempts"]:
        if a.get("skipped"):
            lines.append(f"- {a['method']}: skipped ({a['skipped']})")
        elif not a.get("imported"):
            lines.append(f"- {a['method']}: import refused {a.get('errors', '')}")
        else:
            c = a["counts"]
            lines.append(f"- {a['method']}: {'PASS' if a['ok'] else 'FAIL'} - paired {c['paired']}/{c['expected']}, "
                         f"mismatches {c['mismatches']}, missing {c['missing']}, extra {c['extra']}"
                         + (f"; errors {a['errors']}" if a.get("errors") else ""))
    if report["pool"]["failed"]:
        lines += ["", "## Media that did not import"] + [f"- {p}: {r}" for p, r in report["pool"]["failed"].items()]
    pend = report["pending_manual"]
    lines += ["", f"## PENDING_MANUAL ({len(pend)})", ""]
    lines += [f"- [{p['kind']}] {p.get('instructions', '')}" for p in pend[:80]]
    return "\n".join(lines) + "\n"


def write_import_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    j, m = out_dir / "resolve_import.json", out_dir / "resolve_import.md"
    with atomic_output(j) as tmp:
        tmp.write_bytes((json.dumps(report, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8"))
    with atomic_output(m) as tmp:
        tmp.write_bytes(import_md(report).encode("utf-8"))
    return j, m


def verify_current(resolve, plan: Plan, *, prefixes=(PROJECT_PREFIX, PILOT_PREFIX)) -> list[dict]:
    """Read-only re-check of the OPEN project's timelines named after this plan; only a project this adapter made."""
    pm = resolve.GetProjectManager()
    cur = rt._try(pm, "GetCurrentProject")
    pname = rt._try(cur, "GetName") if cur is not None else None
    if not pname or not any(re.fullmatch(rf"{re.escape(p)} rc[1-9][0-9]*", pname) for p in prefixes):
        raise ResolveError(f"the open project {pname!r} was not created by this adapter; not reading it")
    out = []
    for i in range(1, (rt._try(cur, "GetTimelineCount") or 0) + 1):
        tl = cur.GetTimelineByIndex(i)
        tname = rt._try(tl, "GetName") or ""
        if not tname.startswith(plan.timeline_name):
            continue
        obs = rt.read_timeline(tl)
        vfr = {}
        for ev in obs["events"]:
            p, fps = ev["clip"].get("File Path"), rt._num(ev["clip"].get("FPS"))
            if p in plan.vfr and fps:
                vfr[p] = Fraction(fps).limit_denominator(1001)
        expected = rt.expected_events(plan.layout, plan.volumes, vfr) if vfr else plan.expected
        res = rt.diff(expected, obs, identity=plan.identity, tc_probe=plan.tc_probe, conventions=plan.conventions,
                      tl_rate=plan.layout.timeline.rate, cuts=plan.layout.cuts)
        stem = "verify_" + re.sub(r"[^A-Za-z0-9_]+", "_", tname.rsplit("[", 1)[-1]).strip("_")
        j, _ = rt.write_report(res, plan.work_dir, stem, title=f"Resolve round trip ({tname})")
        out.append({"timeline": tname, "ok": res["ok"], "counts": res["counts"], "report": str(j)})
    return out


# --- building a plan from the real project --------------------------------------------------------------------------
def _backup(src: Path, dst: Path) -> None:
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        d.close()
        s.close()


def decisions_from_manifest(manifest: Mapping) -> tuple[Timeline, list[EditDecision]]:
    edl = manifest["edl"]
    tl = Timeline.model_validate(edl["timeline"])
    out = [EditDecision.model_validate(r) for name, recs in sorted(edl["tracks"].items())
           for r in recs if "edit_id" in r]
    return tl, out


def pilot_decisions(timeline: Timeline, decisions: Sequence[EditDecision], v1_seqs: Sequence[int], *,
                    timeline_id: str = PILOT_TIMELINE, name: Optional[str] = None) -> tuple[Timeline, list[EditDecision]]:
    """A small, valid sub-timeline: the chosen V1 events back to back (the realtime rule re-applied), their linked A
    events moved with them, a dissolve kept only when both of its sides are chosen and adjacent."""
    v1 = {d.seq: d for d in decisions if d.track == "V1"}
    chosen = [v1[s] for s in sorted(set(v1_seqs))]
    links: dict[str, list[EditDecision]] = {}
    for d in decisions:
        if d.track.startswith("A") and d.link_group is not None:
            links.setdefault(d.link_group, []).append(d)
    rate = timeline.rate
    out, t, cum = [], 0, Fraction(0)
    aseq: dict[str, int] = {}
    for i, d in enumerate(chosen):
        prev_ok = i > 0 and chosen[i - 1].seq == d.seq - 1 and chosen[i - 1].transition_out == d.transition_in
        next_ok = (i + 1 < len(chosen) and chosen[i + 1].seq == d.seq + 1
                   and chosen[i + 1].transition_in == d.transition_out)
        tin = d.transition_in if prev_ok else "cut"
        tout = d.transition_out if next_ok else "cut"
        if d.timing_mode == "realtime" and d.decision_source == "planner" and d.real_seconds() > 0:
            out_f = realtime_tl_out(cum, d.real_seconds(), rate)
            cum += d.real_seconds()
        else:
            out_f = t + d.tl_frames
            cum = Fraction(out_f) / rate
        delta = t - d.tl_in
        marks = [EditMarker(**{**m.model_dump(), "tl_frame": m.tl_frame + delta}) for m in d.markers
                 if t <= m.tl_frame + delta < out_f]
        out.append(EditDecision(**{**d.model_dump(), "edit_id": make_edit_id(timeline_id, "V1", i),
                                   "timeline_id": timeline_id, "seq": i, "tl_in": t, "tl_out": out_f,
                                   "transition_in": tin, "transition_out": tout, "markers": marks}))
        for a in sorted(links.get(d.link_group, []) if d.link_group else [], key=lambda x: (x.track, x.seq)):
            same = (a.tl_in, a.tl_out) == (d.tl_in, d.tl_out)
            a_in, a_out = (t, out_f) if same else (a.tl_in + delta, a.tl_out + delta)
            n = aseq.get(a.track, 0)
            aseq[a.track] = n + 1
            amarks = [EditMarker(**{**m.model_dump(), "tl_frame": m.tl_frame + delta}) for m in a.markers
                      if a_in <= m.tl_frame + delta < a_out]
            out.append(EditDecision(**{**a.model_dump(), "edit_id": make_edit_id(timeline_id, a.track, n),
                                       "timeline_id": timeline_id, "seq": n, "tl_in": a_in, "tl_out": a_out,
                                       "transition_in": tin if same else "cut",
                                       "transition_out": tout if same else "cut", "markers": amarks}))
        t = out_f
    ptl = Timeline(**{**timeline.model_dump(), "timeline_id": timeline_id,
                      "name": name or f"{timeline.name} - pilot",
                      "notes": f"M3 T13 pilot: V1 seqs {sorted(set(v1_seqs))} of {timeline.timeline_id}"})
    return ptl, out


def catalog_identity(conn, *, rehash: bool = False) -> Callable[[str], Optional[str]]:
    """path -> asset_id through the catalog: the path record, with the file's size + mtime still matching the
    ingest record (or, with `rehash`, a full sha256 equal to the asset id). Anything else -> None (fail closed)."""
    from travelstudio.ingest.hashing import sha256_file

    @functools.lru_cache(maxsize=None)
    def ident(path: str) -> Optional[str]:
        rec = db.path_record(conn, path) or db.path_record(conn, rt.nfc(path))
        if rec is None:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        if st.st_size != rec["size"] or st.st_mtime_ns != rec["mtime_ns"]:
            return None
        if rehash and sha256_file(Path(path)) != rec["asset_id"]:
            return None
        return rec["asset_id"]
    return ident


def build_plan(root: Path, work_dir: Path, *, pilot: Optional[Sequence[int]] = None,
               renders: Optional[Mapping] = None, timeline_id: Optional[str] = None, rehash: bool = False) -> Plan:
    """Export the project's EDL (catalog timeline if present, else the paper-edit manifest's EDL) from a COPY of the
    catalog into `work_dir`, and plan its import. The real project is only read."""
    from travelstudio.core.project import ProjectPaths, load_config

    paths = ProjectPaths(Path(root))
    cfg = load_config(paths.config)
    pins = dict(cfg.color.edit_lut_pins)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cat = work_dir / "catalog_copy.db"
    for p in (cat, cat.with_name(cat.name + "-wal"), cat.with_name(cat.name + "-shm")):
        p.unlink(missing_ok=True)
    _backup(paths.db, cat)
    conn = db.connect(cat)
    mpath = paths.manifests / MANIFEST
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    tid = timeline_id or (manifest or {}).get("timeline_id")
    tl = db.get_timeline(conn, tid) if tid else None
    intervals = None
    if tl is not None:
        decisions, source = db.edit_decisions_for(conn, tid), "catalog"
        for r in db.list_recipes(conn, "mix"):
            if r.recipe_id == "speech_dip@1" and r.digest() == ((manifest or {}).get("edl", {}).get("recipes", {})
                                                                 .get("mix", {}).get("digest")):
                intervals = r.params.get("intervals")
    elif manifest is not None:
        tl, decisions = decisions_from_manifest(manifest)
        db.put_timeline(conn, tl)
        db.replace_edit_decisions(conn, tl.timeline_id, decisions)
        source = f"manifest:{MANIFEST}"
    else:
        raise ResolveError(f"no timeline {tid!r} in the catalog and no {MANIFEST}")
    cues = (manifest_cues(paths.root, manifest)
            if manifest is not None and manifest.get("timeline_id") == tl.timeline_id else [])
    if pilot:
        tl, decisions = pilot_decisions(tl, decisions, pilot)
        db.put_timeline(conn, tl)
        db.replace_edit_decisions(conn, tl.timeline_id, decisions)
        source += f" + pilot V1 seqs {sorted(set(pilot))}"
        intervals, cues = None, []
    export = ox.export_timeline(conn, tl.timeline_id, work_dir / "export", pins=pins, renders=renders)
    inp = ox.load_inputs(conn, tl.timeline_id, pins=pins, renders=renders)
    ffprobe = cfg.tools.ffprobe
    probe = functools.lru_cache(maxsize=None)(lambda p: rt.probe_start_tc(p, ffprobe))
    mix = (manifest or {}).get("mix") or {}
    previews = paths.root / "previews" / "render"
    fallbacks = {}
    for a, x in inp.assets.items():
        if x.kind.value == "photo" and a in inp.originals:
            p = previews / f"{a.split(':', 1)[1][:16]}.jpg"
            if p.exists():
                fallbacks[inp.originals[a]] = str(p)
    plan = make_plan(inp, work_dir, name=tl.name, source=source, identity=catalog_identity(conn, rehash=rehash),
                     tc_probe=probe, overrides={k: mix.get(k) for k in ("ambience_conflict_list", "owner_added")},
                     intervals=intervals, cues=cues, otio_path=export.otio_path, fcpxml_path=export.fcpxml_path,
                     export_report=export.report)
    plan.still_fallbacks = fallbacks
    return plan


# --- CLI ----------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    from travelstudio.core.project import resolve_project

    ap = argparse.ArgumentParser(prog="python -m travelstudio.interchange.resolve",
                                 description="Import the edit into a NEW Resolve project and diff it frame-accurately.")
    ap.add_argument("--project", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="read-only: connect, list projects, print the plan")
    mode.add_argument("--import", dest="do_import", action="store_true", help="create the new project and import")
    mode.add_argument("--verify-current", action="store_true",
                      help="read-only: diff the open project's timelines (only a project this adapter created)")
    ap.add_argument("--pilot", nargs="?", const=",".join(map(str, DEFAULT_PILOT)), default=None,
                    help=f"a small pilot timeline from these V1 seqs (default {DEFAULT_PILOT})")
    ap.add_argument("--all-paths", action="store_true", help="try every import method (default for --pilot)")
    ap.add_argument("--out", help="work/report directory (default: a new temp dir)")
    ap.add_argument("--renders", help="JSON file: edit_id -> {plate|move_clip: absolute path}")
    ap.add_argument("--timeline-id")
    ap.add_argument("--rehash", action="store_true", help="identity by full sha256 (slow) instead of size+mtime")
    ap.add_argument("--reuse", "--reuse-pilot", dest="reuse_pilot", metavar="NAME",
                    help="run the attempts inside this already OPEN project the adapter created (pilot or M3 rc); "
                         "new run-tagged timelines, creates no project")
    ap.add_argument("--fresh-bin", action="store_true",
                    help="with --reuse: import the media again into a new bin (fresh pool items)")
    ap.add_argument("--switch-ok", action="store_true",
                    help="allow creating the project although the open project is not empty / not ours "
                         "(Resolve closes it)")
    args = ap.parse_args(argv)
    root = resolve_project(args.project)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="ts_resolve_"))
    pilot = [int(x) for x in args.pilot.split(",")] if args.pilot else None
    renders = json.loads(Path(args.renders).read_text(encoding="utf-8")) if args.renders else None
    plan = build_plan(root, out, pilot=pilot, renders=renders, timeline_id=args.timeline_id, rehash=args.rehash)
    prefix = PILOT_PREFIX if pilot else PROJECT_PREFIX
    if args.do_import:
        report = run_import(connect(), plan, prefix=prefix, all_paths=args.all_paths or bool(pilot),
                            allow_switch=args.switch_ok, reuse_pilot=args.reuse_pilot, fresh_bin=args.fresh_bin)
        print(import_md(report))
        print(f"report: {out / 'resolve_import.json'}")
        return 0 if report["ok"] else 1
    if args.verify_current:
        res = verify_current(connect(), plan)
        print(json.dumps(res, indent=2))
        return 0 if res and all(r["ok"] for r in res) else 1
    try:
        resolve = connect()
    except ResolveUnavailable as exc:
        print(f"Resolve unavailable: {exc}", file=sys.stderr)
        resolve = None
    res = dry_run(resolve, plan, prefix=prefix)
    with atomic_output(out / "dry_run.json") as tmp:
        tmp.write_bytes((json.dumps(res, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
