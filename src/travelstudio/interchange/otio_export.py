"""SQLite EDL -> OpenTimelineIO 0.18 (plan T12; spec: originals as media, editable layers, nothing dropped).

The canonical edit is the `EditDecision` rows of one timeline. This module turns them into an export LAYOUT (one
list of clips/gaps per export track, transitions, markers) that both writers share - the OTIO writer here and the
FCPXML writer in `interchange.fcpxml` - so the two files always describe the same edit.

Layout (owner-approved blurred fill, R3):
- EDL V1 picture events become layers: export V1 = the background-plate layer (the ORIGINAL clip, cover-scaled and
  blurred per the framing recipe; a pre-rendered plate is named in metadata only), V2 = the original clip scaled to
  fit. Photos: V2 = the pre-rendered move clip (T14 output, when given) and the original photo on a disabled V3.
- EDL A tracks map one to one. Muted / speech-muted audio stays on its track as clips; gain, mute and speech-mute
  spans are metadata (the mix is T15's).
- Gaps are explicit `Gap` items. Dissolves are `Transition`s centred on the cut. Markers (moment id + rationale for
  every picture event, plus every EditMarker) sit on the timeline's top-level stack, in timeline frames.
- Time is rational: timeline 30000/1001; a clip's source start is `src_in` on the source's nominal frame axis
  (`src_rate`), its duration the record duration. Non-realtime modes and VFR realtime carry a LinearTimeWarp
  (frame-axis speed); exact rational values and the real pts span live in `metadata["travelstudio"]`.
- Media references are ORIGINAL asset paths (file URLs). Proxies are metadata only; any proxy / sidecar path as a
  media reference is an `ExportError` (fail closed).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Optional, Sequence
from urllib.parse import unquote, urlparse

import opentimelineio as otio

from travelstudio.catalog import db
from travelstudio.core.atomic import atomic_output
from travelstudio.core.models import AssetKind, CreativeRecipe, EditDecision, MediaAsset, Timeline
from travelstudio.core.rational import fmt_rational
from travelstudio.editorial.validation import check_tracks
from travelstudio.interchange.capabilities import FORMATS, REGISTRY_VERSION, CapabilityLog

EXPORTER_VERSION = "otio_export@1"
NS = "travelstudio"
BOTH = FORMATS
# framing recipe -> (export V1 role, export V2 role); None = explicit gap
_FRAMING_LAYERS = {
    "blurred_fill@1": ("plate", "fit"),
    "fill_frame@1": ("fill", None),
    "pillarbox@1": (None, "fit"),
    "crop_reframe@1": (None, "crop"),
}
_FRAMING_CONSTRUCT = {"blurred_fill@1": "framing.blurred_fill", "fill_frame@1": "framing.fill_frame",
                      "pillarbox@1": "framing.pillarbox", "crop_reframe@1": "framing.crop_reframe"}


class ExportError(ValueError):
    """The EDL cannot be exported faithfully (fail closed: nothing is written)."""


# --- inputs ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExportInputs:
    """Everything an export reads, resolved from the catalog (or built directly in tests). Pure data."""
    timeline: Timeline
    decisions: tuple[EditDecision, ...]
    assets: Mapping[str, MediaAsset]
    originals: Mapping[str, str]                          # asset_id -> absolute ORIGINAL path
    offline: frozenset[str] = frozenset()                 # asset ids whose original path is not online
    proxies: Mapping[str, str] = field(default_factory=dict)          # asset_id -> edit proxy path (metadata)
    forbidden_paths: frozenset[str] = frozenset()         # proxy / sidecar paths: never a media reference
    renders: Mapping[str, Mapping[str, str]] = field(default_factory=dict)   # edit_id -> {plate|move_clip: path}
    # asset_id -> [(start, end)] audio-clock seconds; a missing key or None value = speech NOT analysed
    speech: Optional[Mapping[str, Optional[Sequence]]] = None
    recipes: Mapping[str, CreativeRecipe] = field(default_factory=dict)      # digest -> recipe

    def replace(self, **kw) -> "ExportInputs":
        return dataclasses.replace(self, **kw)


SPEECH_RECIPE = "speech@2"      # analysis.speech.SPEECH_RECIPE (not imported: that module loads whisper deps)


def _speech_from_catalog(conn, asset_id: str) -> Optional[list[tuple[Fraction, Fraction]]]:
    """speech@2 segment timings of an asset (audio clock), or None when no shot of it has an ok speech@2 analysis
    (= NOT analysed, which is never reported as 'no speech')."""
    spans, analysed = set(), False
    for shot in db.shots_for(conn, asset_id):
        a = db.get_analysis(conn, shot.shot_id, "speech")
        if a is None or a.status != "ok" or a.payload is None or a.recipe_version != SPEECH_RECIPE:
            continue
        analysed = True
        for seg in a.payload.segments:                     # TIMINGS always from `segments` (never forced ones)
            spans.add((Fraction(str(seg.start)), Fraction(str(seg.end))))
    return sorted(spans) if analysed else None


def load_inputs(conn, timeline_id: str, *, pins: Optional[dict], renders: Optional[Mapping] = None,
                speech: Optional[Mapping[str, Sequence]] = None) -> ExportInputs:
    """Read a timeline and everything its export needs through the catalog repo functions. `pins` = the project's
    `color.edit_lut_pins` (always pass it: the edit proxy recorded in metadata must be the editorial one).
    `speech` None = load speech@2 segment timings from the catalog."""
    from travelstudio.ingest.pipeline import edit_proxy_for, resolve_proxy_path

    timeline = db.get_timeline(conn, timeline_id)
    if timeline is None:
        raise ExportError(f"unknown timeline {timeline_id}")
    decisions = tuple(db.edit_decisions_for(conn, timeline_id))
    if not decisions:
        raise ExportError(f"timeline {timeline_id} has no edit decisions")
    assets, originals, offline, proxies, forbidden = {}, {}, set(), {}, set()
    for aid in sorted({d.asset_id for d in decisions}):
        asset = db.get_asset(conn, aid)
        if asset is None:
            raise ExportError(f"{aid} is not in the catalog")
        assets[aid] = asset
        online = db.online_paths(conn, aid)
        if online:
            originals[aid] = online[0]
        elif asset.paths:
            originals[aid] = sorted(asset.paths)[0]
            offline.add(aid)
        else:
            raise ExportError(f"{aid} has no recorded original path")
        for role in ("analysis", "edit"):
            p = resolve_proxy_path(conn, db.get_proxy(conn, aid, role=role))
            if p is not None:
                forbidden.add(str(p))
        for sid in asset.sidecars:
            side = db.get_asset(conn, sid)
            forbidden.update(side.paths if side else [])
            forbidden.update(db.online_paths(conn, sid))
        if asset.kind == AssetKind.VIDEO:
            p = resolve_proxy_path(conn, edit_proxy_for(conn, asset, pins=pins))
            if p is not None:
                proxies[aid] = str(p)
    recipes = {}
    for d in decisions:
        for dig in (d.framing_recipe_digest, d.photo_move_recipe_digest):
            if dig and dig not in recipes:
                r = db.get_recipe(conn, dig)
                if r is not None:
                    recipes[dig] = r
    if speech is None:
        speech = {aid: _speech_from_catalog(conn, aid) for aid in sorted({d.asset_id for d in decisions
                                                                          if d.track.startswith("A")})}
    return ExportInputs(timeline=timeline, decisions=decisions, assets=assets, originals=originals,
                        offline=frozenset(offline), proxies=proxies, forbidden_paths=frozenset(forbidden),
                        renders={k: dict(v) for k, v in (renders or {}).items()}, speech=speech, recipes=recipes)


# --- layout -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Media:
    path: str
    kind: str                           # "original" | "render"
    asset_id: Optional[str]             # the original's id (None for a render)
    rate: Optional[Fraction]            # None for stills
    frames: Optional[int]               # available frames on the nominal axis (None for stills)
    width: int
    height: int
    has_video: bool
    has_audio: bool
    audio_channels: Optional[int] = None
    audio_rate: Optional[int] = None
    proxy: Optional[str] = None
    offline: bool = False
    extent_s: Optional[Fraction] = None     # VFR: real seconds the file spans (audio is addressed in real time)

    @property
    def available_frames(self) -> Optional[int]:
        """Available range on the nominal frame axis, widened for VFR media to cover the real-time extent too (the
        same file carries nominal-axis picture clips and real-axis audio clips)."""
        if self.still or self.frames is None:
            return None
        if self.extent_s is None:
            return self.frames
        return max(self.frames, math.ceil(self.extent_s * self.rate))

    @property
    def still(self) -> bool:
        return self.rate is None

    @property
    def url(self) -> str:
        return Path(self.path).as_uri()


@dataclass(frozen=True)
class Item:
    track: str
    tl_in: int
    tl_out: int
    role: Optional[str] = None          # None = gap
    edit_id: Optional[str] = None
    media: Optional[Media] = None
    src_rate: Optional[Fraction] = None    # the rate the source start is expressed at
    src_start_s: Fraction = Fraction(0)    # source start in seconds: picture = src_in/src_rate (nominal frame axis);
    #                                        audio = src_real_in (audio is clocked in real time by every NLE)
    scalar: Fraction = Fraction(1)         # source seconds (on that axis) per timeline second
    axis: str = "nominal_frame_axis"       # | "real_time" (audio) | "render" | "still"
    enabled: bool = True
    meta: Mapping = field(default_factory=dict)

    @property
    def is_gap(self) -> bool:
        return self.role is None

    @property
    def frames(self) -> int:
        return self.tl_out - self.tl_in


@dataclass(frozen=True)
class Cut:
    track: str
    frame: int                          # the cut point (timeline frame)
    frames: int                         # dissolve length
    before: int                         # frames before the cut
    after: int
    edit_ids: tuple[str, str]


@dataclass(frozen=True)
class Mark:
    frame: int
    name: str
    comment: str
    kind: str                           # "event" | "edit_marker"
    meta: Mapping


@dataclass
class Layout:
    timeline: Timeline
    tracks: dict[str, list[Item]]
    cuts: list[Cut]
    marks: list[Mark]
    log: CapabilityLog

    def track_kind(self, name: str) -> str:
        return "video" if name.startswith("V") else "audio"


def _q(x: Fraction) -> str:
    return fmt_rational(Fraction(x))


def _media_for(inp: ExportInputs, asset: MediaAsset) -> Media:
    path = inp.originals.get(asset.asset_id)
    if path is None:
        raise ExportError(f"no original path for {asset.asset_id}")
    if path in inp.forbidden_paths:
        raise ExportError(f"{asset.asset_id}: media reference {path!r} is a proxy/sidecar path, not the original")
    if path not in asset.paths:
        raise ExportError(f"{asset.asset_id}: {path!r} is not one of the asset's recorded original paths")
    if not Path(path).is_absolute():
        raise ExportError(f"{asset.asset_id}: original path {path!r} is not absolute")
    audio = [s for s in asset.streams if s.codec_type == "audio"]
    w = asset.display_width or asset.width or 0
    h = asset.display_height or asset.height or 0
    photo = asset.kind == AssetKind.PHOTO
    return Media(path=path, kind="original", asset_id=asset.asset_id, rate=None if photo else asset.rate,
                 frames=None if photo else asset.frame_count, width=w, height=h, has_video=True,
                 has_audio=bool(audio) and not photo, audio_channels=audio[0].channels if audio else None,
                 audio_rate=audio[0].sample_rate if audio else None, proxy=inp.proxies.get(asset.asset_id),
                 offline=asset.asset_id in inp.offline, extent_s=_real_extent(inp, asset))


def _real_extent(inp: ExportInputs, asset: MediaAsset) -> Optional[Fraction]:
    if not asset.vfr or asset.kind == AssetKind.PHOTO:
        return None
    ends = [d.src_real_out for d in inp.decisions if d.asset_id == asset.asset_id]
    if asset.duration is not None:
        ends.append(Fraction(str(asset.duration)))
    return max(ends) if ends else None


def _render_media(inp: ExportInputs, d: EditDecision, path: str) -> Media:
    if path in inp.forbidden_paths or path in set(inp.originals.values()):
        raise ExportError(f"{d.edit_id}: render path {path!r} is a proxy/sidecar or an original, not a render")
    if not Path(path).is_absolute():
        raise ExportError(f"{d.edit_id}: render path {path!r} is not absolute")
    return Media(path=path, kind="render", asset_id=None, rate=inp.timeline.rate, frames=d.tl_frames,
                 width=inp.timeline.width, height=inp.timeline.height, has_video=True, has_audio=False)


def frame_axis_speed(d: EditDecision, asset: MediaAsset) -> Fraction:
    """Source seconds on the NOMINAL frame axis per timeline second. 1 for constant-rate realtime (the NLE cadence
    dup/drops); for VFR realtime and the frame-for-frame modes, exactly src_in..src_out over the record duration."""
    if d.timing_mode == "realtime" and not asset.vfr:
        return Fraction(1)
    return (Fraction(d.src_frames) / d.src_rate) / d.tl_seconds()


def _speech_mute(inp: ExportInputs, d: EditDecision) -> dict:
    if inp.speech is None or inp.speech.get(d.asset_id) is None:
        return {"source": "not_analyzed", "spans_src_real": [], "spans_tl": []}
    spans_real, spans_tl = [], []
    ri, ro = d.src_real_in, d.src_real_out
    k = Fraction(1) if d.timing_mode == "realtime" or d.real_seconds() == 0 else d.tl_seconds() / d.real_seconds()
    for s, e in sorted((Fraction(str(a)), Fraction(str(b))) for a, b in inp.speech[d.asset_id]):
        s, e = s + d.av_offset_s, e + d.av_offset_s        # audio clock -> video clock
        if not (s < ro and e > ri):
            continue
        cs, ce = max(s, ri), min(e, ro)
        f0 = d.tl_in + math.floor((cs - ri) * k * d.tl_rate)
        f1 = d.tl_in + math.ceil((ce - ri) * k * d.tl_rate)
        spans_real.append([_q(cs), _q(ce)])
        spans_tl.append([max(d.tl_in, f0), min(d.tl_out, f1)])
    return {"source": "analyzed", "spans_src_real": spans_real, "spans_tl": spans_tl}


def _decision_meta(d: EditDecision, asset: MediaAsset, inp: ExportInputs, role: str) -> dict:
    framing = None
    if d.framing_recipe_id is not None:
        r = inp.recipes.get(d.framing_recipe_digest)
        framing = {"recipe_id": d.framing_recipe_id, "digest": d.framing_recipe_digest,
                   "params": r.params if r is not None else None}
    return {
        "edit_id": d.edit_id, "edl_track": d.track, "seq": d.seq, "role": role, "asset_id": d.asset_id,
        "moment_id": d.moment_id, "shot_id": d.shot_id, "timing_mode": d.timing_mode, "vfr": asset.vfr,
        "src_rate": _q(d.src_rate), "src_in": d.src_in, "src_out": d.src_out,
        "src_real_in": _q(d.src_real_in), "src_real_out": _q(d.src_real_out),
        "tl_rate": _q(d.tl_rate), "tl_in": d.tl_in, "tl_out": d.tl_out, "speed": _q(d.speed),
        "frame_axis_speed": _q(frame_axis_speed(d, asset)) if asset.kind != AssetKind.PHOTO else "1/1",
        "audio_sync_required": d.audio_sync_required,
        "override": d.override.model_dump(mode="json") if d.override else None,
        "framing": framing, "transition_in": d.transition_in, "transition_out": d.transition_out,
        "link_group": d.link_group, "link_offset": d.link_offset, "av_offset_s": _q(d.av_offset_s),
        "decision_source": d.decision_source, "rationale": d.rationale,
        "original_offline": d.asset_id in inp.offline,
    }


def audio_speed(d: EditDecision) -> Fraction:
    """Real source seconds per timeline second for an AUDIO event: 1 for realtime (the record duration is the real
    duration +-1 frame), real span / record duration for the frame-for-frame modes."""
    if d.timing_mode == "realtime" or d.real_seconds() == 0:
        return Fraction(1)
    return d.real_seconds() / d.tl_seconds()


def _timing_constructs(log: CapabilityLog, d: EditDecision, asset: MediaAsset, *, audio: bool = False) -> None:
    if asset.kind == AssetKind.PHOTO:
        return
    if asset.vfr and not audio:
        log.use("timing.vfr_source", BOTH, d.edit_id)
    if d.timing_mode == "slow_motion":
        log.use("timing.slow_motion", BOTH, d.edit_id)
    elif d.timing_mode == "creative_conform":
        log.use("timing.creative_conform", BOTH, d.edit_id)
    elif asset.vfr and not audio:
        log.use("timing.vfr_realtime", BOTH, d.edit_id)
    elif d.src_rate != d.tl_rate:
        log.use("timing.realtime_cadence", BOTH, d.edit_id)


def _clip(track: str, d: EditDecision, asset: MediaAsset, media: Media, role: str, inp: ExportInputs, *,
          enabled: bool = True, extra: Optional[dict] = None) -> Item:
    meta = _decision_meta(d, asset, inp, role)
    meta.update(extra or {})
    if media.kind == "render":
        rate, start, scalar, axis = inp.timeline.rate, Fraction(0), Fraction(1), "render"
    elif media.still:
        rate, start, scalar, axis = inp.timeline.rate, Fraction(0), Fraction(1), "still"
    elif track.startswith("A"):
        rate, start, scalar, axis = d.src_rate, d.src_real_in, audio_speed(d), "real_time"
    else:
        rate, start, scalar = d.src_rate, Fraction(d.src_in) / d.src_rate, frame_axis_speed(d, asset)
        axis = "nominal_frame_axis"
    meta["source_axis"] = axis
    return Item(track=track, tl_in=d.tl_in, tl_out=d.tl_out, role=role, edit_id=d.edit_id, media=media,
                src_rate=rate, src_start_s=start, scalar=scalar, axis=axis, enabled=enabled, meta=meta)


def _gap(track: str, tl_in: int, tl_out: int) -> Item:
    return Item(track=track, tl_in=tl_in, tl_out=tl_out)


def _with_gaps(track: str, items: list[Item]) -> list[Item]:
    """Explicit gaps from frame 0 between clips; adjacent gaps merged."""
    out: list[Item] = []
    t = 0
    for it in sorted(items, key=lambda x: x.tl_in):
        if it.tl_in < t:
            raise ExportError(f"{track}: {it.edit_id} overlaps the previous event")
        if it.tl_in > t:
            out.append(_gap(track, t, it.tl_in))
        out.append(it)
        t = it.tl_out
    merged: list[Item] = []
    for it in out:
        if it.is_gap and merged and merged[-1].is_gap:
            merged[-1] = _gap(track, merged[-1].tl_in, it.tl_out)
        else:
            merged.append(it)
    return merged


def plan_layout(inp: ExportInputs) -> Layout:
    tl = inp.timeline
    log = CapabilityLog()
    bad_tracks = sorted({d.track for d in inp.decisions if d.track.startswith("V") and d.track != "V1"})
    if bad_tracks:
        raise ExportError(f"EDL video tracks {bad_tracks} are not exportable yet (only V1 picture events map to the "
                          f"plate/fit/photo layers); nothing is dropped silently")
    issues = check_tracks(tl, inp.decisions)
    if issues:
        raise ExportError("timeline structure is invalid: " + "; ".join(f"{i.edit_id or 'timeline'} [{i.code}]"
                                                                         for i in issues))
    for d in inp.decisions:
        if d.asset_id not in inp.assets:
            raise ExportError(f"{d.edit_id}: asset {d.asset_id} missing")
    v1 = sorted((d for d in inp.decisions if d.track == "V1"), key=lambda d: d.seq)
    layers: dict[str, list[Item]] = {"V1": [], "V2": [], "V3": []}
    marks: list[Mark] = []
    has_photo = False
    for d in v1:
        asset = inp.assets[d.asset_id]
        media = _media_for(inp, asset)
        photo = asset.kind == AssetKind.PHOTO
        renders = inp.renders.get(d.edit_id, {})
        unknown = sorted(set(renders) - {"plate", "move_clip"})
        if unknown:
            raise ExportError(f"{d.edit_id}: unknown render roles {unknown}")
        if d.framing_recipe_id not in _FRAMING_LAYERS:
            raise ExportError(f"{d.edit_id}: framing recipe {d.framing_recipe_id} has no interchange layout")
        r1, r2 = _FRAMING_LAYERS[d.framing_recipe_id]
        log.use(_FRAMING_CONSTRUCT[d.framing_recipe_id], BOTH, d.edit_id)
        _timing_constructs(log, d, asset)
        if media.proxy:
            log.use("media.proxy", BOTH, d.edit_id)
        if media.offline:
            log.use("media.offline_original", BOTH, d.edit_id)
        if r1 is not None:
            extra = {}
            if r1 == "plate":
                plate = renders.get("plate")
                if plate is not None and (plate in inp.forbidden_paths or not Path(plate).is_absolute()):
                    raise ExportError(f"{d.edit_id}: plate path {plate!r} is a proxy/sidecar or not absolute")
                extra["plate"] = {"recipe_id": d.framing_recipe_id, "digest": d.framing_recipe_digest,
                                  "path": plate, "rendered": plate is not None}
            layers["V1"].append(_clip("V1", d, asset, media, r1, inp, extra=extra))
        if photo:
            has_photo = True
            move = {"recipe_id": d.photo_move_recipe_id, "digest": d.photo_move_recipe_digest}
            if renders.get("move_clip"):
                rm = _render_media(inp, d, renders["move_clip"])
                layers["V2"].append(_clip("V2", d, asset, rm, "move_clip", inp,
                                          extra={"photo_move": {**move, "rendered": True}}))
                log.use("photo.move", BOTH, d.edit_id)
            else:
                layers["V2"].append(_clip("V2", d, asset, media, "still", inp,
                                          extra={"photo_move": {**move, "rendered": False}}))
                log.use("photo.move_unrendered", BOTH, d.edit_id)
            layers["V3"].append(_clip("V3", d, asset, media, "photo_original", inp, enabled=False))
        elif r2 is not None:
            layers["V2"].append(_clip("V2", d, asset, media, r2, inp))
        if d.moment_id or d.rationale:
            marks.append(Mark(frame=d.tl_in, name=d.moment_id or d.edit_id, comment=d.rationale, kind="event",
                              meta={"kind": "event", "edit_id": d.edit_id, "moment_id": d.moment_id,
                                    "shot_id": d.shot_id, "rationale": d.rationale}))
            log.use("marker", BOTH, d.edit_id)
    for d in sorted(inp.decisions, key=lambda x: (x.track, x.seq)):
        for m in d.markers:
            marks.append(Mark(frame=m.tl_frame, name=m.label, comment=d.rationale, kind="edit_marker",
                              meta={"kind": "edit_marker", "edit_id": d.edit_id, "moment_id": m.moment_id,
                                    "rationale": d.rationale}))
            log.use("marker", BOTH, d.edit_id)
    if not has_photo:
        del layers["V3"]
    audio_tracks = sorted({d.track for d in inp.decisions if d.track.startswith("A")}, key=lambda t: int(t[1:]))
    for name in audio_tracks:
        items = []
        for d in sorted((x for x in inp.decisions if x.track == name), key=lambda x: x.seq):
            asset = inp.assets[d.asset_id]
            media = _media_for(inp, asset)
            if not media.has_audio:
                raise ExportError(f"{d.edit_id}: {d.asset_id} has no audio stream")
            muted = d.audio_role == "muted"
            speechy = d.audio_role in ("location", "dialogue")       # N8: all speech muted
            audio = {"role": d.audio_role, "gain_db": d.gain_db, "muted": muted,
                     "effective_gain_db": None if muted else d.gain_db,
                     "speech_mute": _speech_mute(inp, d) if speechy else None}
            _timing_constructs(log, d, asset, audio=True)
            if asset.vfr:
                log.use("audio.vfr_real_axis", BOTH, d.edit_id)
            if speechy and audio["speech_mute"]["source"] == "not_analyzed":
                log.use("audio.speech_unanalyzed", BOTH, d.edit_id)
            if muted:
                log.use("audio.muted", BOTH, d.edit_id)
            if d.gain_db != 0:
                log.use("audio.gain", BOTH, d.edit_id)
            if audio["speech_mute"] and audio["speech_mute"]["spans_tl"]:
                log.use("audio.speech_mute", BOTH, d.edit_id)
            if d.link_group is not None:
                log.use("audio.av_link", BOTH, d.edit_id)
            if media.proxy:
                log.use("media.proxy", BOTH, d.edit_id)
            if media.offline:
                log.use("media.offline_original", BOTH, d.edit_id)
            items.append(_clip(name, d, asset, media, "audio", inp, extra={"audio": audio}))
        layers[name] = items
    for d in v1:
        if d.link_group is not None:
            log.use("audio.av_link", BOTH, d.edit_id)
    tracks = {name: _with_gaps(name, items) for name, items in layers.items()}
    if len(tracks) > 1:
        log.use("fcpxml.lanes_anchored", ["fcpxml"], v1[0].edit_id)
    cuts = _cuts(inp, tracks, log)
    marks.sort(key=lambda m: (m.frame, m.kind, m.name, m.meta.get("edit_id") or ""))
    return Layout(timeline=tl, tracks=tracks, cuts=cuts, marks=marks, log=log)


def _source_room(it: Item, inp: ExportInputs) -> tuple[Optional[Fraction], Optional[Fraction]]:
    """Seconds of source available before the item's start and after its end, on its own source axis
    (None = unlimited: stills)."""
    if it.axis == "still":
        return None, None
    if it.axis == "render":
        return Fraction(0), Fraction(0)          # move clips are rendered to the exact record length
    asset = inp.assets[it.meta["asset_id"]]
    end = it.src_start_s + it.frames / inp.timeline.rate * it.scalar
    if it.axis == "real_time":
        total = Fraction(str(asset.duration)) if asset.duration is not None else None
        if total is None and asset.frame_count is not None and not asset.vfr:
            total = Fraction(asset.frame_count) / asset.rate
    else:
        total = Fraction(asset.frame_count) / asset.rate if asset.frame_count is not None else None
    return it.src_start_s, (None if total is None else total - end)


def _cuts(inp: ExportInputs, tracks: Mapping[str, list[Item]], log: CapabilityLog) -> list[Cut]:
    """Dissolves (centred on the cut) for every adjacent pair on every layer, with real source handles checked
    on each item's own axis (an original without enough handle fails closed). A dissolve whose other side is
    nothing (timeline start/end, or a gap) is a fade: recorded as `transition.edge_fade` (metadata only)."""
    out: list[Cut] = []
    rate = inp.timeline.rate
    by_track: dict[str, list[EditDecision]] = {}
    for d in inp.decisions:
        by_track.setdefault(d.track, []).append(d)
    for edl_track, items in sorted(by_track.items()):
        items = sorted(items, key=lambda x: x.seq)
        targets = ["V1", "V2", "V3"] if edl_track == "V1" else [edl_track]
        paired_in, paired_out = set(), set()
        for prev, cur in zip(items, items[1:]):
            if prev.tl_out != cur.tl_in or not prev.transition_out.startswith("dissolve:"):
                continue
            paired_out.add(prev.edit_id)
            paired_in.add(cur.edit_id)
            n = int(prev.transition_out.split(":", 1)[1])
            before, after = n // 2, n - n // 2
            for name in targets:
                if name not in tracks:
                    continue
                left = [it for it in tracks[name] if it.tl_out == cur.tl_in]
                right = [it for it in tracks[name] if it.tl_in == cur.tl_in]
                if not left or not right or (left[0].is_gap and right[0].is_gap):
                    continue
                lt, rt = left[0], right[0]
                if before > lt.frames or after > rt.frames:
                    raise ExportError(f"{cur.edit_id}: dissolve:{n} longer than the items around the cut on {name}")
                # the incoming item shows `before` frames ahead of its start; the outgoing `after` frames past its end
                for it, need, side in ((rt, before, "before its start"), (lt, after, "after its end")):
                    if it.is_gap:
                        continue
                    pre, post = _source_room(it, inp)
                    room = pre if side.startswith("before") else post
                    need_s = Fraction(need) / rate * it.scalar
                    if it.axis == "render" and need_s > 0:
                        log.use("transition.render_handles", BOTH, it.edit_id)
                    elif room is not None and room < need_s:
                        raise ExportError(f"{it.edit_id}: dissolve:{n} on {name} needs {float(need_s):.3f} s of "
                                          f"source {side}, only {float(room):.3f} s available")
                out.append(Cut(track=name, frame=cur.tl_in, frames=n, before=before, after=after,
                               edit_ids=(prev.edit_id, cur.edit_id)))
                log.use("transition.dissolve", BOTH, cur.edit_id)
                if name.startswith("A"):
                    log.use("transition.audio_dissolve", BOTH, cur.edit_id)
        for d in items:
            if ((d.transition_in.startswith("dissolve:") and d.edit_id not in paired_in)
                    or (d.transition_out.startswith("dissolve:") and d.edit_id not in paired_out)):
                log.use("transition.edge_fade", BOTH, d.edit_id)
    return sorted(out, key=lambda c: (c.track, c.frame))


# --- OTIO -------------------------------------------------------------------------------------------------------
def _rt(value, rate: Fraction) -> otio.opentime.RationalTime:
    return otio.opentime.RationalTime(float(value), float(rate))


def rate_from_otio(rate: float) -> Fraction:
    """Exact rate back from OTIO's float (all our rates have denominators <= 1001)."""
    return Fraction(rate).limit_denominator(1001)


def _media_ref(m: Media) -> otio.schema.ExternalReference:
    available = None
    if not m.still and m.frames is not None:
        available = otio.opentime.TimeRange(_rt(0, m.rate), _rt(m.available_frames, m.rate))
    return otio.schema.ExternalReference(
        target_url=m.url, available_range=available,
        metadata={NS: {"kind": m.kind, "asset_id": m.asset_id, "path": m.path, "offline": m.offline,
                       "proxy": {"path": m.proxy, "role": "edit"} if m.proxy else None}})


def _otio_item(it: Item, tl_rate: Fraction):
    dur = _rt(it.frames, tl_rate)
    if it.is_gap:
        return otio.schema.Gap(source_range=otio.opentime.TimeRange(_rt(0, tl_rate), dur))
    name = f"{Path(it.media.path).name} [{it.edit_id}]"
    clip = otio.schema.Clip(name=name, media_reference=_media_ref(it.media),
                            source_range=otio.opentime.TimeRange(_rt(it.src_start_s * it.src_rate, it.src_rate),
                                                                 dur),
                            metadata={NS: dict(it.meta)})
    clip.enabled = it.enabled
    if it.role == "plate":
        clip.effects.append(otio.schema.Effect(name="blurred_fill_background",
                                               effect_name="travelstudio.blurred_fill_background",
                                               metadata={NS: dict(it.meta.get("framing") or {})}))
    if it.scalar != 1:
        clip.effects.append(otio.schema.LinearTimeWarp(
            name="travelstudio_speed", time_scalar=float(it.scalar),
            metadata={NS: {"speed": _q(it.scalar), "basis": it.axis}}))
    return clip


def build_otio(inp: ExportInputs, layout: Optional[Layout] = None) -> tuple[otio.schema.Timeline, CapabilityLog]:
    layout = layout or plan_layout(inp)
    tl = layout.timeline
    rate = tl.rate
    out = otio.schema.Timeline(name=tl.name, global_start_time=_rt(0, rate))
    out.metadata[NS] = {"exporter": EXPORTER_VERSION, "capabilities_registry": REGISTRY_VERSION,
                        "timeline": tl.model_dump(mode="json"), "width": tl.width, "height": tl.height}
    for name, items in layout.tracks.items():
        kind = otio.schema.TrackKind.Video if name.startswith("V") else otio.schema.TrackKind.Audio
        track = otio.schema.Track(name=name, kind=kind)
        if name == "V3":
            track.enabled = False
            track.metadata[NS] = {"purpose": "original photos for re-editing (disabled)"}
        cuts = {c.frame: c for c in layout.cuts if c.track == name}
        for it in items:
            c = cuts.get(it.tl_in)
            if c is not None and len(track):
                track.append(otio.schema.Transition(
                    name=f"dissolve:{c.frames}", transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
                    in_offset=_rt(c.before, rate), out_offset=_rt(c.after, rate),
                    metadata={NS: {"alignment": "centre", "frames": c.frames, "edit_ids": list(c.edit_ids)}}))
            track.append(_otio_item(it, rate))
        out.tracks.append(track)
    for m in layout.marks:
        color = otio.schema.MarkerColor.GREEN if m.kind == "event" else otio.schema.MarkerColor.BLUE
        out.tracks.markers.append(otio.schema.Marker(
            name=m.name, marked_range=otio.opentime.TimeRange(_rt(m.frame, rate), _rt(1, rate)), color=color,
            comment=m.comment, metadata={NS: dict(m.meta)}))
    _assert_no_proxy_refs(otio_media_paths(out), inp)
    return out, layout.log


def otio_media_paths(tl: otio.schema.Timeline) -> list[str]:
    out = []
    for clip in tl.find_clips():
        ref = clip.media_reference
        if isinstance(ref, otio.schema.ExternalReference):
            out.append(url_to_path(ref.target_url))
    return out


def url_to_path(url: str) -> str:
    u = urlparse(url)
    return unquote(u.path) if u.scheme == "file" else url


def _assert_no_proxy_refs(paths: Sequence[str], inp: ExportInputs) -> None:
    bad = sorted(set(paths) & set(inp.forbidden_paths))
    if bad:
        raise ExportError(f"proxy/sidecar paths used as media references: {bad}")


def otio_text(inp: ExportInputs, layout: Optional[Layout] = None) -> tuple[str, CapabilityLog]:
    tl, log = build_otio(inp, layout)
    return otio.adapters.write_to_string(tl, "otio_json") + "\n", log


def write_otio(inp: ExportInputs, path: Path) -> CapabilityLog:
    text, log = otio_text(inp)
    with atomic_output(Path(path)) as tmp:
        tmp.write_bytes(text.encode("utf-8"))
    return log


# --- round trip ---------------------------------------------------------------------------------------------------
NATIVE_DIGITS = 6     # native (float) OTIO seconds are compared at microsecond precision


def _event(track: str, tl_in: int, tl_out: int, meta: Mapping, media_meta: Mapping, url: str, enabled: bool,
           native_start_s: float, native_end_s: float, native_rate: Optional[Fraction]) -> dict:
    return {"track": track, "edit_id": meta["edit_id"], "role": meta["role"], "asset_id": media_meta["asset_id"],
            "source_asset_id": meta["asset_id"], "media_kind": media_meta["kind"], "target_url": url,
            "enabled": enabled, "tl_in": tl_in, "tl_out": tl_out, "src_rate": Fraction(meta["src_rate"]),
            "src_in": meta["src_in"], "src_out": meta["src_out"], "timing_mode": meta["timing_mode"],
            "source_axis": meta["source_axis"],
            # rebuilt from NATIVE OTIO fields only (source_range start, record duration x LinearTimeWarp scalar)
            "native_src_start_s": native_start_s, "native_src_end_s": native_end_s, "native_src_rate": native_rate}


def events_match(got: Sequence[dict], want: Sequence[dict]) -> bool:
    """Exact on every field except the native float seconds (within 1 microsecond)."""
    if len(got) != len(want):
        return False
    floats = ("native_src_start_s", "native_src_end_s")
    for g, w in zip(got, want):
        if {k: v for k, v in g.items() if k not in floats} != {k: v for k, v in w.items() if k not in floats}:
            return False
        if any(abs(g[k] - w[k]) > 10 ** -NATIVE_DIGITS for k in floats):
            return False
    return True


def events_from_otio(tl: otio.schema.Timeline) -> list[dict]:
    """Every clip of a (re-read) OTIO timeline as a plain event: identity, record range, and the source range
    rebuilt from native OTIO fields (start + duration x time_scalar)."""
    if tl.global_start_time is None:
        raise ExportError("OTIO timeline has no global_start_time: its rate is unknown")
    rate = float(rate_from_otio(tl.global_start_time.rate))
    out = []
    for track in tl.tracks:
        for child in track:
            if not isinstance(child, otio.schema.Clip):
                continue
            r = track.range_of_child(child)
            tl_in = round(r.start_time.value_rescaled_to(rate))
            n = round(r.duration.value_rescaled_to(rate))
            meta, mm = child.metadata[NS], child.media_reference.metadata[NS]
            start = child.source_range.start_time
            scalar = 1.0
            for e in child.effects:
                if isinstance(e, otio.schema.LinearTimeWarp):
                    scalar *= e.time_scalar
            s0 = start.to_seconds()
            s1 = s0 + child.source_range.duration.to_seconds() * scalar
            out.append(_event(track.name, tl_in, tl_in + n, meta, mm, child.media_reference.target_url,
                              bool(child.enabled and track.enabled), s0, s1, rate_from_otio(start.rate)))
    return out


def expected_events(inp: ExportInputs, layout: Optional[Layout] = None) -> list[dict]:
    """The events an OTIO export of `inp` must read back as (straight from the layout, exact arithmetic)."""
    layout = layout or plan_layout(inp)
    out = []
    for name, items in layout.tracks.items():
        for it in items:
            if it.is_gap:
                continue
            mm = {"asset_id": it.media.asset_id, "kind": it.media.kind}
            end = it.src_start_s + Fraction(it.frames) / layout.timeline.rate * it.scalar
            out.append(_event(name, it.tl_in, it.tl_out, it.meta, mm, it.media.url, it.enabled and name != "V3",
                              float(it.src_start_s), float(end), it.src_rate))
    return out


# --- one-call export ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExportResult:
    otio_path: Path
    fcpxml_path: Path
    report_path: Path
    report: dict


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_timeline(conn, timeline_id: str, out_dir: Path, *, pins: Optional[dict],
                    renders: Optional[Mapping] = None, speech: Optional[Mapping[str, Sequence]] = None,
                    stem: Optional[str] = None) -> ExportResult:
    """Write `<stem>.otio`, `<stem>.fcpxml` and `<stem>.export_report.json` (atomic; byte-identical on re-run).
    The FCPXML self-check and the OTIO round trip must pass, or nothing is written."""
    from travelstudio.interchange import capabilities as caps
    from travelstudio.interchange import fcpxml as fx

    inp = load_inputs(conn, timeline_id, pins=pins, renders=renders, speech=speech)
    stem = stem or timeline_id.split(":", 1)[1]
    layout = plan_layout(inp)
    o_text, o_log = otio_text(inp, layout)
    f_text, f_log = fx.build_fcpxml(inp, layout)
    problems = fx.self_check(f_text, inp, layout)
    if problems:
        raise ExportError("FCPXML self-check failed: " + "; ".join(problems))
    back = otio.adapters.read_from_string(o_text, "otio_json")
    round_trip = events_match(events_from_otio(back), expected_events(inp, layout))
    if not round_trip:
        raise ExportError("OTIO round trip does not reproduce the EDL")
    no_proxy = not (set(otio_media_paths(back)) | set(fx.media_paths(f_text))) & set(inp.forbidden_paths)
    if not no_proxy:
        raise ExportError("a proxy/sidecar path is used as a media reference")
    out_dir = Path(out_dir)
    o_path, f_path = out_dir / f"{stem}.otio", out_dir / f"{stem}.fcpxml"
    r_path = out_dir / f"{stem}.export_report.json"
    with tempfile.TemporaryDirectory() as td:              # DTD check BEFORE anything is written (fail closed)
        probe = Path(td) / f_path.name
        probe.write_bytes(f_text.encode("utf-8"))
        dtd = fx.dtd_validate(probe)
    if dtd.startswith("invalid"):
        raise ExportError(f"FCPXML fails the local DTD: {dtd}")
    for p, text in ((o_path, o_text), (f_path, f_text)):
        with atomic_output(p) as tmp:
            tmp.write_bytes(text.encode("utf-8"))
    counts = {"decisions": len(inp.decisions), "transitions": len(layout.cuts), "markers": len(layout.marks)}
    for name, items in layout.tracks.items():
        counts[f"{name}.clips"] = sum(1 for it in items if not it.is_gap)
        counts[f"{name}.gaps"] = sum(1 for it in items if it.is_gap)
    report = caps.build_report(
        timeline_id=timeline_id, log=o_log.merged(f_log), counts=counts,
        outputs={"otio": {"file": o_path.name, "sha256": _sha(o_path), "format": "otio_json (OTIO 0.18)"},
                 "fcpxml": {"file": f_path.name, "sha256": _sha(f_path), "format": "FCPXML 1.10"}},
        checks={"fcpxml_self_check": problems, "fcpxml_dtd": dtd,
                "otio_round_trip": round_trip, "no_proxy_media_references": no_proxy},
        acceptance_gaps=[] if dtd.startswith("valid") else
        [f"FCPXML schema validity unverified ({dtd}); structural self-check passed"])
    caps.write_report(report, r_path)
    return ExportResult(otio_path=o_path, fcpxml_path=f_path, report_path=r_path, report=report)
