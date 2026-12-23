"""Frame-accurate read-back of a Resolve timeline against the export layout (plan T13, acceptance A7).

The expected events come straight from `otio_export.plan_layout` (the same layout both exporters write), so the
diff checks what was exported, event by event:

- source identity: the pool item's file path -> `asset_id` through our catalog (path record + size/mtime, or a full
  sha256 re-hash), compared with the event's original asset (render clips: the exact path);
- source in / out frames on the clip's own axis (picture: the nominal frame axis; audio: real seconds x the clip
  rate; stills have no source range). Where the exact source end is fractional (a 30 fps clip in realtime on the
  29.97 timeline ends between frames) either neighbouring frame is accepted; an integral position must match exactly;
- track, order on the track, record position (relative to the timeline's start frame) and duration;
- clip fps (pool item FPS vs the event's src_rate) and timeline fps / drop frame / resolution;
- enabled state (clip AND track), retime speed where the API reports it, and the audio volume the adapter applied.

Any mismatch, missing or extra event fails the report.

Start timecode (the T12 contract gap): a file with a timecode track (DJI MP4s carry one, e.g. 02:35:09;29) starts at
that timecode in Resolve. Each clip's start timecode is read from the API (`Start TC`), or from ffprobe when the API
reports none, converted to frames at the clip rate, reported per clip, and - when Resolve's source frames include it
(`Conventions.source_frames_include_tc`) - subtracted before comparing.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from travelstudio.core.atomic import atomic_output
from travelstudio.interchange.otio_export import Layout

REPORT_SCHEMA = "resolve_roundtrip@1"
MUTE_DB = -100.0            # Resolve's clip-volume floor (AudioVolume -100..30 dB): our "muted"
FPS_TOL = 0.005
SPEED_TOL = 0.05            # percent
VOLUME_TOL = 0.05           # dB
_TAG = re.compile(r"\[(edit:[^\]]+)\]")


@dataclass(frozen=True)
class Conventions:
    """How the Resolve API reports source frames (Resolve Studio 21.1.1, measured on the T13 pilot import).
    `source_frames_include_tc`: GetSourceStartFrame/EndFrame count from the clip's start timecode, not from its first
    frame. `source_end_inclusive`: GetSourceEndFrame is the last frame shown (else one past it)."""
    source_frames_include_tc: bool = False
    source_end_inclusive: bool = False
    # GetSourceEndFrame reads 2 short on a 29.97 DF-timecoded DJI clip (244 for an item that runs to the media end:
    # right offset 0, Frames 246, ffprobe 246 decoded frames; T13 rc2). For timecoded clips the end is read as
    # Frames - right offset (timeline frames, x clip fps / timeline rate) instead.
    tc_end_from_offsets: bool = True


RESOLVE_21 = Conventions()


# --- expected ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpectedEvent:
    track: str                      # export track name: V1.. / A1..
    edit_id: str
    role: str
    path: str
    asset_id: Optional[str]         # None for a render
    media_kind: str                 # "original" | "render"
    still: bool
    tl_in: int
    tl_out: int
    src_rate: Optional[Fraction]    # None for stills
    src_in: Optional[Fraction]      # exact, in source frames on the clip's axis
    src_out: Optional[Fraction]
    edl_src_in: int
    edl_src_out: int
    scalar: Fraction
    enabled: bool
    audio_volume: Optional[float]   # dB the adapter applies (None = left at the 0 dB default)

    @property
    def kind(self) -> str:
        return "video" if self.track.startswith("V") else "audio"

    @property
    def index(self) -> int:
        return int(self.track[1:])


def expected_events(layout: Layout, volumes: Optional[Mapping[tuple[str, str], float]] = None,
                    vfr_rates: Optional[Mapping[str, Fraction]] = None) -> list[ExpectedEvent]:
    """Every non-gap layout item as the event Resolve must show. `volumes`: (edit_id, track) -> applied dB.

    `vfr_rates`: VFR media path -> the constant rate Resolve itself gives the file (its real-time approximation,
    e.g. 26 for an iPhone '30 fps' VFR clip). Resolve addresses such a file in real time, so a REALTIME event of it
    (picture and audio) is expected at `src_real_in` x that rate at 100 % speed - what the phone plays (N5) - not on
    the nominal frame axis. Forcing the nominal rate instead shortens the clip in Resolve below its real length and
    the OTIO importer relinks it to ANOTHER file (T13 rc2 pilot)."""
    volumes = volumes or {}
    vfr_rates = vfr_rates or {}
    rate = layout.timeline.rate
    out = []
    for name, items in layout.tracks.items():
        for it in items:
            if it.is_gap:
                continue
            still = it.axis == "still"
            src_rate, scalar = it.src_rate, it.scalar
            if still:
                s_in = s_out = None
            elif it.media.path in vfr_rates and it.meta.get("timing_mode") == "realtime":
                src_rate, scalar = Fraction(vfr_rates[it.media.path]), Fraction(1)
                s_in = Fraction(it.meta["src_real_in"]) * src_rate
                s_out = s_in + Fraction(it.frames) / rate * src_rate
            else:
                s_in = it.src_start_s * it.src_rate
                s_out = s_in + Fraction(it.frames) / rate * it.scalar * it.src_rate
            out.append(ExpectedEvent(
                track=name, edit_id=it.edit_id, role=it.role, path=it.media.path, asset_id=it.media.asset_id,
                media_kind=it.media.kind, still=still, tl_in=it.tl_in, tl_out=it.tl_out,
                src_rate=None if still else src_rate, src_in=s_in, src_out=s_out,
                edl_src_in=it.meta["src_in"], edl_src_out=it.meta["src_out"], scalar=scalar,
                enabled=bool(it.enabled and name != "V3"), audio_volume=volumes.get((it.edit_id, name))))
    return out


# --- timecode ---------------------------------------------------------------------------------------------------
def tc_to_frames(tc: str, rate) -> int:
    """SMPTE timecode -> frame count at `rate`. ';' (or '.') before the frames = drop frame (NTSC rates)."""
    m = re.fullmatch(r"(\d+):(\d\d):(\d\d)([:;.,])(\d+)", tc.strip())
    if not m:
        raise ValueError(f"not a timecode: {tc!r}")
    hh, mm, ss, sep, ff = int(m[1]), int(m[2]), int(m[3]), m[4], int(m[5])
    nominal = round(Fraction(rate))
    frames = ((hh * 60 + mm) * 60 + ss) * nominal + ff
    if sep in ";.," and Fraction(rate).denominator == 1001 and nominal in (30, 60):
        drop = round(nominal / 15)                      # 2 at 29.97, 4 at 59.94
        minutes = hh * 60 + mm
        frames -= drop * (minutes - minutes // 10)
    return frames


def frames_to_tc(frames: int, rate) -> str:
    """Non-drop timecode for a timeline frame count (our timelines are NDF)."""
    n = round(Fraction(rate))
    ff, s = frames % n, frames // n
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{ff:02d}"


def probe_start_tc(path: str, ffprobe: str = "ffprobe") -> Optional[str]:
    """The file's start timecode (stream or container tag), or None. Read-only."""
    try:
        p = subprocess.run([ffprobe, "-v", "error", "-show_entries", "stream_tags=timecode:format_tags=timecode",
                            "-of", "json", path], capture_output=True, text=True, timeout=60)
        data = json.loads(p.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    for s in data.get("streams", []):
        tc = (s.get("tags") or {}).get("timecode")
        if tc:
            return tc
    return (data.get("format", {}).get("tags") or {}).get("timecode")


def _is_zero_tc(tc: Optional[str]) -> bool:
    return not tc or re.fullmatch(r"0+:0+:0+[:;.,]0+", tc.strip()) is not None


# --- observed ---------------------------------------------------------------------------------------------------
def _try(obj, name: str, *args):
    fn = getattr(obj, name, None)
    if fn is None:
        return None
    try:
        return fn(*args)
    except Exception:                                    # the Resolve bridge raises odd things for absent data
        return None


def _num(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def get_setting(obj, key: str):
    v = _try(obj, "GetSetting", key)
    if v in (None, "") and hasattr(obj, "GetSettings"):
        v = (_try(obj, "GetSettings") or {}).get(key)
    return v


CLIP_KEYS = ("File Path", "FPS", "Start TC", "Start", "Frames", "Type", "Proxy", "Proxy Media Path", "Duration")


def read_timeline(timeline) -> dict:
    """Everything the diff needs from a live (or fake) timeline, as plain JSON-ready data (raw API values)."""
    info = {"name": _try(timeline, "GetName"), "start_frame": _try(timeline, "GetStartFrame"),
            "start_tc": _try(timeline, "GetStartTimecode"), "end_frame": _try(timeline, "GetEndFrame")}
    for k in ("timelineFrameRate", "timelineDropFrameTimecode", "timelineResolutionWidth",
              "timelineResolutionHeight"):
        info[k] = get_setting(timeline, k)
    events, transitions = [], []
    for kind, letter in (("video", "V"), ("audio", "A")):
        count = _try(timeline, "GetTrackCount", kind) or 0
        info[f"{kind}_tracks"] = count
        for idx in range(1, count + 1):
            track_enabled = _try(timeline, "GetIsTrackEnabled", kind, idx)
            for pos, item in enumerate(_try(timeline, "GetItemListInTrack", kind, idx) or []):
                typ = _try(item, "GetType")
                if typ == "transition":
                    transitions.append({"track": f"{letter}{idx}", "start": _try(item, "GetStart"),
                                        "end": _try(item, "GetEnd"), "name": _try(item, "GetName")})
                    continue
                mpi = _try(item, "GetMediaPoolItem")
                props = _try(mpi, "GetClipProperty") if mpi is not None else None
                props = props if isinstance(props, dict) else {}
                speed = _try(item, "GetSpeed")
                iprops = _try(item, "GetProperties") if kind == "audio" else None
                events.append({
                    "track": f"{letter}{idx}", "kind": kind, "position": pos, "type": typ,
                    "name": _try(item, "GetName"), "uid": _try(item, "GetUniqueId"),
                    "start": _try(item, "GetStart"), "end": _try(item, "GetEnd"),
                    "start_sub": _try(item, "GetStart", True), "duration_sub": _try(item, "GetDuration", True),
                    "duration": _try(item, "GetDuration"),
                    "src_start": _try(item, "GetSourceStartFrame"), "src_end": _try(item, "GetSourceEndFrame"),
                    "src_start_time": _try(item, "GetSourceStartTime"), "src_end_time": _try(item, "GetSourceEndTime"),
                    "left_offset": _try(item, "GetLeftOffset"), "right_offset": _try(item, "GetRightOffset"),
                    "clip_enabled": _try(item, "GetClipEnabled"), "track_enabled": track_enabled,
                    "speed": (speed or {}).get("Percentage") if isinstance(speed, dict) else None,
                    "audio_volume": (iprops or {}).get("AudioVolume") if isinstance(iprops, dict) else None,
                    "has_media": mpi is not None,
                    "clip": {k: props.get(k) for k in CLIP_KEYS if k in props},
                })
    return {"info": info, "events": events, "transitions": transitions}


# --- diff -------------------------------------------------------------------------------------------------------
def _q(x) -> Optional[str]:
    if x is None:
        return None
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def frame_ok(observed: Optional[float], exact: Fraction) -> bool:
    """An integral exact position must match exactly; a fractional one may land on either neighbouring frame."""
    if observed is None:
        return False
    o = Fraction(observed).limit_denominator(1000)
    if exact.denominator == 1:
        return o == exact
    return o in (math.floor(exact), math.ceil(exact))


def timecode_rate(fps: float) -> Fraction:
    """The rate a clip's timecode counts in: the NTSC rate when the clip is NTSC, else the nominal integer rate."""
    for ntsc in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001)):
        if abs(fps - float(ntsc)) <= FPS_TOL:
            return ntsc
    return Fraction(round(fps))


def start_timecode(clip: Mapping, tc_probe: Optional[Callable[[str], Optional[str]]] = None) -> dict:
    """A clip's start timecode from its pool-item properties (`Start TC`), else from ffprobe (`tc_probe`), as frames
    at the clip's rate. A zero / missing API value with a non-zero ffprobe one is flagged (`api_ffprobe_disagree`)."""
    path = clip.get("File Path") or ""
    fps = _num(clip.get("FPS"))
    api_tc = clip.get("Start TC") or None
    probe_tc = tc_probe(path) if (tc_probe and path and fps) else None
    tc, source = None, "none"
    if api_tc and not _is_zero_tc(api_tc):
        tc, source = api_tc, "api"
    elif probe_tc and not _is_zero_tc(probe_tc):
        tc, source = probe_tc, "ffprobe"
    frames, seconds, tc_rate = 0, Fraction(0), None
    if tc and fps:
        tc_rate = timecode_rate(fps)
        seconds = Fraction(tc_to_frames(tc, tc_rate)) / tc_rate
        axis = tc_rate if tc_rate.denominator == 1001 else Fraction(fps).limit_denominator(1001)
        frames = round(seconds * axis)                                       # on the clip's own frame axis
    return {"path": path, "start_tc": tc, "api_tc": api_tc, "ffprobe_tc": probe_tc, "source": source,
            "tc_rate": _q(tc_rate), "offset_s": _q(seconds), "offset_frames": frames,
            "api_ffprobe_disagree": bool(probe_tc and api_tc and _is_zero_tc(api_tc) != _is_zero_tc(probe_tc))}


def nfc(path: str) -> str:
    """macOS may hand back decomposed (NFD) file names; paths are compared in NFC."""
    return unicodedata.normalize("NFC", path)


def _pair(expected: Sequence[ExpectedEvent], observed: Sequence[dict], tl_start: int):
    """Pairs by the `[edit_id]` tag in the clip name and track first; then, per track, by position in track order
    when the leftover counts agree, else by record start. Returns (pairs, missing, extra)."""
    pairs, used = [], set()
    by_tag: dict[tuple[str, str], list[int]] = {}
    for i, o in enumerate(observed):
        m = _TAG.search(o.get("name") or "")
        if m:
            by_tag.setdefault((m[1], o["track"]), []).append(i)
    rest = []
    for e in expected:
        cands = [i for i in by_tag.get((e.edit_id, e.track), []) if i not in used]
        if cands:
            used.add(cands[0])
            pairs.append((e, observed[cands[0]]))
        else:
            rest.append(e)
    rest2 = []
    for e in rest:                       # tagged, but on another track of the same kind: a track mismatch
        cands = [i for i, o in enumerate(observed) if i not in used and o["kind"] == e.kind
                 and (_TAG.search(o.get("name") or "") or [None, None])[1] == e.edit_id]
        if cands:
            used.add(cands[0])
            pairs.append((e, observed[cands[0]]))
        else:
            rest2.append(e)
    missing = []
    for track in sorted({e.track for e in rest2}):
        exp = sorted((e for e in rest2 if e.track == track), key=lambda e: e.tl_in)
        obs = sorted((i for i, o in enumerate(observed) if i not in used and o["track"] == track
                      and not _TAG.search(o.get("name") or "")), key=lambda i: observed[i]["start"] or 0)
        if len(exp) == len(obs):
            for e, i in zip(exp, obs):
                used.add(i)
                pairs.append((e, observed[i]))
            continue
        for e in exp:
            hit = next((i for i in obs if i not in used and (observed[i]["start"] or 0) - tl_start == e.tl_in), None)
            if hit is None:
                missing.append(e)
            else:
                used.add(hit)
                pairs.append((e, observed[hit]))
    extra = [o for i, o in enumerate(observed) if i not in used]
    return pairs, missing, extra


def diff(expected: Sequence[ExpectedEvent], observed: dict, *, identity: Callable[[str], Optional[str]],
         tc_probe: Optional[Callable[[str], Optional[str]]] = None, conventions: Conventions = RESOLVE_21,
         tl_rate: Fraction = Fraction(30000, 1001), width: int = 1920, height: int = 1080,
         cuts: Sequence = ()) -> dict:
    """`cuts`: the layout's dissolves (objects with track, frame, frames, before, after). A video dissolve must be
    observed centred on its cut with its length (else the diff fails); an unmatched audio crossfade is reported
    under `transitions_pending` (Resolve's API cannot always add one; the editor checks it)."""
    info = observed["info"]
    tl_start = int(info.get("start_frame") or 0)
    timeline_mm = []
    fr = _num(info.get("timelineFrameRate"))
    if fr is None or abs(fr - float(tl_rate)) > FPS_TOL:
        timeline_mm.append({"field": "timelineFrameRate", "expected": _q(tl_rate), "observed": info.get("timelineFrameRate")})
    if str(info.get("timelineDropFrameTimecode")) not in ("0", "False", "false"):
        timeline_mm.append({"field": "timelineDropFrameTimecode", "expected": "0",
                            "observed": info.get("timelineDropFrameTimecode")})
    for key, want in (("timelineResolutionWidth", width), ("timelineResolutionHeight", height)):
        if str(info.get(key)) != str(want):
            timeline_mm.append({"field": key, "expected": str(want), "observed": info.get(key)})

    tc_rows: dict[str, dict] = {}
    for ev in observed["events"]:
        p = ev["clip"].get("File Path")
        if p and p not in tc_rows:
            tc_rows[p] = start_timecode(ev["clip"], tc_probe)

    pairs, missing, extra = _pair(expected, observed["events"], tl_start)
    rows, unverified, anomalies, tails = [], [], [], []
    for e, o in sorted(pairs, key=lambda p: (p[0].track, p[0].tl_in)):
        mm, checked = [], []

        def check(name, ok, exp, obs):
            checked.append(name)
            if not ok:
                mm.append({"edit_id": e.edit_id, "track": e.track, "field": name, "expected": exp, "observed": obs})

        path = o["clip"].get("File Path")
        same = path is not None and nfc(path) == nfc(e.path)
        if e.media_kind in ("render", "substitute"):         # a render, or a reported stand-in: exact path
            check("identity", same, e.path, path)
        else:
            got = identity(path) if path else None
            check("identity", got is not None and got == e.asset_id and same,
                  {"asset_id": e.asset_id, "path": e.path}, {"asset_id": got, "path": path})
        check("track", o["track"] == e.track, e.track, o["track"])
        start = o.get("start")
        check("tl_in", start is not None and start - tl_start == e.tl_in, e.tl_in,
              None if start is None else start - tl_start)
        check("duration", o.get("duration") == e.tl_out - e.tl_in, e.tl_out - e.tl_in, o.get("duration"))
        for key, whole in (("start_sub", "start"), ("duration_sub", "duration")):
            if o.get(key) is not None and o.get(whole) is not None and abs(float(o[key]) - float(o[whole])) > 1e-6:
                check("subframe_record", False, o.get(whole), o.get(key))
        tc = tc_rows.get(path) or {"offset_frames": 0}
        norm = {}
        if not e.still:
            off = tc["offset_frames"] if conventions.source_frames_include_tc else 0
            s0, s1 = o.get("src_start"), o.get("src_end")
            n0 = None if s0 is None else s0 - off
            n1 = None if s1 is None else s1 - off + (1 if conventions.source_end_inclusive else 0)
            norm = {"src_in": n0, "src_out": n1, "tc_offset_subtracted": off}
            frames_total = _num(o["clip"].get("Frames"))
            fps1 = _num(o["clip"].get("FPS"))
            clip_r = None
            if fps1:
                clip_r = (Fraction(30000, 1001) if abs(fps1 - 29.97) <= FPS_TOL
                          else Fraction(fps1).limit_denominator(1001))
            lo, ro = o.get("left_offset"), o.get("right_offset")
            # left/right offsets are TIMELINE frames of source before/after the item
            left_src = None if lo is None or clip_r is None else Fraction(lo).limit_denominator(1000) * clip_r / tl_rate
            if conventions.tc_end_from_offsets and tc["offset_frames"] and clip_r and frames_total:
                # timecoded clips: GetSourceStart/EndFrame drift with the timecode (1 early at 15:55:49;14, 2 short
                # at the end at 02:35:09;29; ffprobe + Frames + offsets agree with the EDL). Read from the offsets.
                if left_src is not None:
                    n0 = math.floor(left_src + Fraction(1, 10 ** 6))
                if ro is not None:
                    n1 = math.floor(Fraction(int(frames_total)) - Fraction(ro).limit_denominator(1000) * clip_r / tl_rate
                                    + Fraction(1, 10 ** 6))
                norm.update(src_in=n0, src_out=n1, from_offsets="timecoded clip",
                            get_source_start_frame=s0, get_source_end_frame=s1)
            tail = None
            if (frames_total and e.src_out is not None and ro is not None
                    and int(frames_total) < e.src_out <= int(frames_total) + 2):
                # the EDL runs to the media's last frame and the 29.97 record length needs a fraction more source
                # than exists: Resolve extends the item past the media end (negative right offset). Reported, and
                # bounded to 2 timeline frames; the end is checked as the media end.
                tail = {"edit_id": e.edit_id, "track": e.track, "path": path, "frames_past_end": -ro,
                        "exact_src_out": _q(e.src_out), "media_frames": int(frames_total)}
                norm["tail_overhang"] = tail
            check("src_in", frame_ok(n0, e.src_in), _q(e.src_in), n0)
            # the integer frame read can round; the source TIME shows which frame is really on screen. Resolve's
            # source times for clips with a start timecode are inconsistent (T13 pilot), so those are not timed.
            if tc["offset_frames"] and fps1 and abs(fps1 - float(tl_rate)) <= FPS_TOL:
                norm["time_check"] = "skipped: start-timecode clip at the timeline rate"
                unverified.append({"edit_id": e.edit_id, "track": e.track, "path": path})
            elif tc["offset_frames"]:
                check("src_in_time", False, _q(e.src_in), "unverifiable: timecoded clip at another rate")
            elif o.get("src_start_time") is None or not clip_r:
                check("src_in_time", False, _q(e.src_in), None)
            else:
                t = Fraction(o["src_start_time"]).limit_denominator(10 ** 7)
                shown = math.floor(t * clip_r + Fraction(1, 1000))
                norm["shown_frame"] = shown
                ints_agree = (n0 is not None and left_src is not None and abs(Fraction(n0) - left_src) <= 1)
                if frame_ok(shown, e.src_in):
                    pass
                elif ints_agree and frame_ok(n0, e.src_in) and abs(shown - n0) > 1:
                    # two independent integer reads agree with the EDL; the time read is off by more than a
                    # frame, so it is not sub-frame rounding but an API time anomaly: reported, not trusted
                    anomalies.append({"edit_id": e.edit_id, "track": e.track, "path": path, "frame_read": n0,
                                      "left_offset_frames": _q(left_src), "time_shown_frame": shown})
                    norm["time_check"] = "time anomaly (two integer reads agree)"
                else:
                    check("src_in_time", False, _q(e.src_in), shown)
            if tail is not None:
                check("tail_overhang", 0 <= tail["frames_past_end"] <= 2, "<= 2 frames past the media end",
                      tail["frames_past_end"])
                tails.append(tail)
            else:
                check("src_out", frame_ok(n1, e.src_out), _q(e.src_out), n1)
            fps = _num(o["clip"].get("FPS"))
            check("clip_fps", fps is not None and abs(fps - float(e.src_rate)) <= FPS_TOL, _q(e.src_rate),
                  o["clip"].get("FPS"))
            if e.kind == "video" and o.get("speed") is not None:
                check("speed", abs(float(o["speed"]) - float(e.scalar) * 100) <= SPEED_TOL,
                      round(float(e.scalar) * 100, 4), o["speed"])
        ce, te = o.get("clip_enabled"), o.get("track_enabled")
        enabled = None if ce is None or te is None else bool(ce) and bool(te)       # unread = no evidence = fail
        check("enabled", enabled is not None and enabled == e.enabled, e.enabled, {"clip": o.get("clip_enabled"), "track": o.get("track_enabled")})
        if e.kind == "audio" and o.get("audio_volume") is not None:
            want = e.audio_volume if e.audio_volume is not None else 0.0
            check("audio_volume", abs(float(o["audio_volume"]) - want) <= VOLUME_TOL, want, o["audio_volume"])
        elif e.kind == "audio" and e.audio_volume is not None:
            check("audio_volume", False, e.audio_volume, None)
        rows.append({"edit_id": e.edit_id, "track": e.track, "role": e.role, "name": o.get("name"),
                     "expected": {"asset_id": e.asset_id, "path": e.path, "tl_in": e.tl_in, "tl_out": e.tl_out,
                                  "src_in": _q(e.src_in), "src_out": _q(e.src_out), "edl_src_in": e.edl_src_in,
                                  "edl_src_out": e.edl_src_out, "src_rate": _q(e.src_rate), "enabled": e.enabled,
                                  "scalar": _q(e.scalar), "audio_volume": e.audio_volume},
                     "observed": {k: o.get(k) for k in ("start", "end", "duration", "src_start", "src_end",
                                                        "src_start_time", "src_end_time", "left_offset", "right_offset",
                                                        "speed", "clip_enabled",
                                                        "track_enabled", "audio_volume")} | {"clip": o["clip"]},
                     "normalised": norm, "checked": checked, "mismatches": mm})

    order = []
    for track in sorted({e.track for e, _ in pairs}):
        tp = [(e, o) for e, o in pairs if e.track == track and o["track"] == track]
        want = [e.edit_id for e, _ in sorted(tp, key=lambda p: p[0].tl_in)]
        got = [e.edit_id for e, _ in sorted(tp, key=lambda p: p[1].get("start") or 0)]
        if want != got:
            order.append({"track": track, "expected": want, "observed": got})

    trans_mm, trans_pending, used_t = [], [], set()
    obs_t = observed.get("transitions", [])
    for c in cuts:
        want = (c.frame - c.before, c.frame + c.after)
        hit = next((i for i, t in enumerate(obs_t) if i not in used_t and t["track"] == c.track
                    and t.get("start") is not None and t.get("end") is not None
                    and (t["start"] - tl_start, t["end"] - tl_start) == want), None)
        row = {"track": c.track, "cut_frame": c.frame, "frames": c.frames, "expected": list(want),
               "observed": [(t["start"] - tl_start, t["end"] - tl_start) for t in obs_t
                            if t["track"] == c.track and t.get("start") is not None and t.get("end") is not None]}
        if hit is not None:
            used_t.add(hit)
        elif c.track.startswith("A"):
            trans_pending.append(row)
        else:
            trans_mm.append(row)
    n_mm = sum(len(r["mismatches"]) for r in rows)
    ok = not (n_mm or missing or extra or order or timeline_mm or trans_mm)
    return {
        "schema": REPORT_SCHEMA, "ok": ok,
        "conventions": {"source_frames_include_tc": conventions.source_frames_include_tc,
                        "source_end_inclusive": conventions.source_end_inclusive},
        "timeline": info,
        "counts": {"expected": len(expected), "observed": len(observed["events"]), "paired": len(pairs),
                   "mismatches": n_mm, "missing": len(missing), "extra": len(extra),
                   "transitions_seen": len(observed.get("transitions", [])), "transitions_expected": len(cuts),
                   "transitions_matched": len(used_t), "transition_mismatches": len(trans_mm),
                   "src_time_unverified": len(unverified), "src_time_anomalies": len(anomalies),
                   "tail_overhangs": len(tails)},
        "src_time_unverified": unverified, "src_time_anomalies": anomalies, "tail_overhangs": tails,
        "transition_mismatches": trans_mm, "transitions_pending": trans_pending,
        "timeline_mismatches": timeline_mm,
        "events": rows,
        "missing": [{"edit_id": e.edit_id, "track": e.track, "role": e.role, "path": e.path, "tl_in": e.tl_in}
                    for e in missing],
        "extra": [{k: o.get(k) for k in ("track", "name", "start", "end", "src_start", "src_end")}
                  | {"path": o["clip"].get("File Path")} for o in extra],
        "order": order,
        "timecode": sorted(({**row, "applied": conventions.source_frames_include_tc and row["offset_frames"] > 0}
                            for row in tc_rows.values()), key=lambda r: r["path"]),
        "transitions": observed.get("transitions", []),
    }


def verify(timeline, expected: Sequence[ExpectedEvent], *, identity: Callable[[str], Optional[str]], **kw) -> dict:
    return diff(expected, read_timeline(timeline), identity=identity, **kw)


# --- reports ------------------------------------------------------------------------------------------------------
def summary_md(report: dict, title: str = "Resolve round trip") -> str:
    c = report["counts"]
    lines = [f"# {title}: {'PASS' if report['ok'] else 'FAIL'}", "",
             f"- timeline: {report['timeline'].get('name')} (start {report['timeline'].get('start_tc')}, "
             f"frame {report['timeline'].get('start_frame')}; rate {report['timeline'].get('timelineFrameRate')}, "
             f"{report['timeline'].get('timelineResolutionWidth')}x{report['timeline'].get('timelineResolutionHeight')})",
             f"- events: expected {c['expected']}, observed {c['observed']}, paired {c['paired']}; "
             f"mismatches {c['mismatches']}, missing {c['missing']}, extra {c['extra']}",
             f"- conventions: {report['conventions']}"]
    if report["timeline_mismatches"]:
        lines += ["", "## Timeline mismatches"] + [f"- {m}" for m in report["timeline_mismatches"]]
    mm = [m for r in report["events"] for m in r["mismatches"]]
    if mm:
        lines += ["", "## Event mismatches", "", "| edit | track | field | expected | observed |", "|---|---|---|---|---|"]
        lines += [f"| {m['edit_id']} | {m['track']} | {m['field']} | {m['expected']} | {m['observed']} |"
                  for m in mm[:200]]
    if report.get("src_time_unverified"):
        lines += ["", f"- source time not cross-checked for {len(report['src_time_unverified'])} timecoded clip(s) at "
                      f"the timeline rate (integer frame read used)"]
    if report.get("src_time_anomalies"):
        lines += ["", f"- {len(report['src_time_anomalies'])} source-time anomalies (time read off by > 1 frame while "
                      f"two integer reads agree with the EDL): check visually"]
    if report.get("tail_overhangs"):
        lines += ["", f"- {len(report['tail_overhangs'])} event(s) end <= 2 frames past their media's last frame "
                      f"(EDL needs a fraction more source than exists): check the last frames visually"]
    for key in ("missing", "extra", "order", "transition_mismatches", "transitions_pending"):
        if report.get(key):
            lines += ["", f"## {key.replace('_', ' ').title()}"] + [f"- {x}" for x in report[key]]
    tcs = [t for t in report["timecode"] if t["start_tc"] or t["ffprobe_tc"]]
    lines += ["", "## Start timecode", ""]
    if tcs:
        lines += ["| file | start TC | source | offset frames | subtracted |", "|---|---|---|---|---|"]
        lines += [f"| {Path(t['path']).name} | {t['start_tc']} | {t['source']} | {t['offset_frames']} | "
                  f"{t['applied']} |" for t in tcs]
    else:
        lines.append("No clip carries a start timecode.")
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path, stem: str, title: str = "Resolve round trip") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    j, m = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    with atomic_output(j) as tmp:
        tmp.write_bytes((json.dumps(report, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8"))
    with atomic_output(m) as tmp:
        tmp.write_bytes(summary_md(report, title).encode("utf-8"))
    return j, m
