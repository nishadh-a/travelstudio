"""Unsupported-construct registry for timeline interchange (plan T12, risk R3).

Every editorial construct the exporters meet is looked up here. A construct that OTIO or FCPXML cannot express
natively is written with a recorded FALLBACK, never silently dropped: the exporters call `CapabilityLog.use()` for
each occurrence and the export report lists every construct used, per format, with its fallback and the edit ids
it touched. Using a construct that is not in the registry is an error (fail closed), so a new construct cannot slip
through an export unreported.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from travelstudio.core.atomic import atomic_output

REGISTRY_VERSION = "interchange_capabilities@1"
REPORT_SCHEMA = "interchange_report@1"
FORMATS = ("otio", "fcpxml")


@dataclass(frozen=True)
class Capability:
    construct: str
    description: str
    native: Mapping[str, bool]          # format -> expressible natively
    fallback: Mapping[str, str]         # format -> how it is written when not native ("" when native)


def _cap(construct: str, description: str, otio: str | None, fcpxml: str | None) -> Capability:
    """`otio` / `fcpxml` = the fallback text, or None when that format expresses the construct natively."""
    return Capability(construct, description, {"otio": otio is None, "fcpxml": fcpxml is None},
                      {"otio": otio or "", "fcpxml": fcpxml or ""})


_PLATE_RENDER = ("the pre-rendered background plate (blur only, no foreground) is named in the clip metadata "
                 "(`travelstudio.plate`) for relinking; the media reference stays the ORIGINAL")
REGISTRY: dict[str, Capability] = {c.construct: c for c in (
    _cap("framing.blurred_fill", "blurred_fill@1: blurred, darkened cover-scaled background + fit foreground",
         "V1 = the original clip as the background-plate layer (cover scale + blur/eq/tmix/vignette params as a "
         "`travelstudio.blurred_fill_background` effect and metadata; " + _PLATE_RENDER + "); V2 = the original "
         "clip scaled to fit (OTIO carries no transforms: fit is metadata)",
         "V1 (primary storyline) = the original clip with adjust-conform type=fill (native cover scale); the blur, "
         "eq, temporal smoothing and vignette have no FCPXML subset equivalent: params in clip metadata; "
         + _PLATE_RENDER + "; V2 (lane 1) = the original clip, adjust-conform type=fit (native)"),
    _cap("framing.fill_frame", "fill_frame@1: near-16:9 source scaled to fill the frame",
         "V1 = the original clip; the fill scale is metadata only (OTIO carries no transforms); V2 = explicit gap",
         None),
    _cap("framing.pillarbox", "pillarbox@1: fit on black (never auto-chosen)",
         "V1 = explicit gap (black); V2 = the original clip, fit scale as metadata", None),
    _cap("framing.crop_reframe", "crop_reframe@1: crop to fill (never auto-chosen)",
         "V1 = explicit gap; V2 = the original clip, crop as metadata only",
         "V1 = gap; V2 = the original clip with adjust-conform type=fill (a centred crop); any reframe offset is "
         "metadata only"),
    _cap("photo.move", "photo_move: a rendered push/pan over a still",
         "V2 = the pre-rendered move clip (a render, not the original); V3 (disabled) = the original photo for "
         "re-editing; V1 = the original photo as the background-plate layer",
         "lane 1 = the pre-rendered move clip; lane 2 = the original photo, enabled=0; spine = the photo plate"),
    _cap("photo.move_unrendered", "a photo_move whose move clip has not been rendered yet (T14 output absent)",
         "V2 = the ORIGINAL still with no move (placeholder; the move recipe id+digest in metadata); rendering the "
         "move later replaces it", "lane 1 = the original still, no move; recipe in metadata"),
    _cap("timing.vfr_source", "a VFR source (Meta glasses, iPhone slo-mo) on a picture layer, in any timing mode",
         "addressed on the NOMINAL frame axis (frame n at n/src_rate; available range = frame_count at the nominal "
         "rate): matches frame-indexing NLEs (Resolve); the real pts span is metadata only",
         "start/timeMap/asset duration on the NOMINAL frame axis (frame-indexed, Resolve-style). Final Cut Pro "
         "addresses media by timestamp, so in FCP these clips show other frames and the asset looks short: the "
         "FCPXML is Resolve-oriented for VFR media (T13 verifies in Resolve)"),
    _cap("timing.vfr_realtime", "realtime playback of a VFR source, timed by real presentation timestamps",
         "source range on the nominal frame axis (src_in at src_rate) + a LinearTimeWarp so exactly src_in..src_out "
         "plays over the realtime duration: endpoints exact, intra-clip cadence linearised; exact real pts span "
         "(`src_real_in/out`) in metadata",
         "start on the nominal frame axis + a linear timeMap (src_in..src_out over the realtime duration); the "
         "real pts span in metadata"),
    _cap("timing.slow_motion", "slow_motion: frame-for-frame playback of a high-rate source",
         "LinearTimeWarp(time_scalar = speed, float) + the exact rational speed in metadata", None),
    _cap("timing.creative_conform", "creative_conform: frame-for-frame playback at an NTSC/integer rate pair",
         "LinearTimeWarp(time_scalar = speed, float) + the exact rational speed in metadata", None),
    _cap("timing.realtime_cadence", "realtime playback of a constant-rate source at another rate (dup/drop cadence)",
         None, None),
    _cap("transition.edge_fade", "a dissolve with nothing on its other side (timeline start/end or a gap): a fade",
         "not written as a transition (plays as a cut); transition_in/out stay in clip metadata for T16",
         "not written as a transition (plays as a cut); transition_in/out stay in clip metadata"),
    _cap("transition.render_handles", "a dissolve onto/off a pre-rendered move clip, rendered to the exact length",
         "written; the move clip has no handle frames, so the NLE may shorten the dissolve or hold a frame",
         "written; no handle frames in the move clip (the NLE may shorten the dissolve)"),
    _cap("transition.audio_dissolve", "a dissolve between two audio events", None,
         "written as a transition carrying the Cross Dissolve video filter (no audio-crossfade effect in the "
         "subset); the NLE applies its default audio crossfade"),
    _cap("fcpxml.lanes_anchored", "every non-V1 layer as one connected storyline anchored to the first spine item",
         None, "lanes V2/V3/An are connected storylines anchored to the FIRST V1 element (exact positions; in FCP, "
         "moving/deleting that first clip moves the lanes; Resolve flattens to tracks)"),
    _cap("transition.dissolve", "dissolve:<n> at a cut, centred on the cut (n//2 frames before, the rest after)",
         None, None),
    _cap("marker", "EditMarkers + one marker per picture event carrying moment id and rationale",
         None, None),
    _cap("audio.gain", "clip gain_db",
         "metadata only (`travelstudio.audio.gain_db`); OTIO has no volume", None),
    _cap("audio.muted", "audio_role=muted: the clip stays on its track, silent",
         "clip kept (enabled); muted + gain in metadata; OTIO has no volume",
         "clip kept; adjust-volume amount=-96dB (FCP's floor) + role/gain in metadata"),
    _cap("audio.vfr_real_axis", "audio of a VFR file, addressed in real time while its picture is on the nominal "
         "frame axis", "audio source range in real seconds (start = src_real_in); the media's available_range is "
         "widened to cover the real extent (max of nominal frames and real duration)",
         "audio start/timeMap in real seconds; asset duration widened to the real extent; the same asset's picture "
         "clips stay on the nominal frame axis"),
    _cap("audio.speech_unanalyzed", "a location/dialogue clip whose asset has no speech@2 analysis",
         "speech_mute.source = not_analyzed: speech intervals are UNKNOWN (never reported as 'no speech'); T15 must "
         "analyse or mute the clip", "same (metadata); plays unmuted in an NLE"),
    _cap("audio.speech_mute", "speech intervals muted inside a location clip (owner note N8; the mix is T15's)",
         "mute spans (timeline frames + real source seconds) in metadata only; plays unmuted in an NLE",
         "mute spans in metadata only (no volume keyframes in the subset); plays unmuted in an NLE"),
    _cap("audio.av_link", "link_group / link_offset: a V event and its A events from one asset kept in sync",
         "linked by position only; link_group, link_offset and av_offset_s in metadata",
         "connected audio lanes, linked by position only; link data in metadata"),
    _cap("media.proxy", "edit proxies for responsive editing",
         "metadata only (`travelstudio.proxy`); never a media reference (T13 links them as proxy media)",
         "metadata only; no proxy-media media-rep is written"),
    _cap("media.offline_original", "an original whose recorded path is offline",
         "the media reference points at the last recorded original path (relink needed); flagged in metadata",
         "media-rep src = the last recorded original path (relink needed)"),
)}


@dataclass
class CapabilityLog:
    """Occurrences of registry constructs during one export (deterministic: sorted on output)."""
    uses: dict[tuple[str, str], set[str]] = field(default_factory=dict)     # (construct, format) -> edit ids

    def use(self, construct: str, formats: Iterable[str], edit_id: str) -> None:
        if construct not in REGISTRY:
            raise KeyError(f"construct {construct!r} is not in the capability registry: register it with its "
                           f"fallback before exporting it (nothing is dropped silently)")
        for fmt in formats:
            if fmt not in FORMATS:
                raise ValueError(f"unknown interchange format {fmt!r}")
            self.uses.setdefault((construct, fmt), set()).add(edit_id)

    def merged(self, other: "CapabilityLog") -> "CapabilityLog":
        out = CapabilityLog({k: set(v) for k, v in self.uses.items()})
        for k, v in other.uses.items():
            out.uses.setdefault(k, set()).update(v)
        return out

    def entries(self) -> list[dict]:
        """One row per (construct, format) used: native flag, fallback text, edit ids."""
        rows = []
        for (construct, fmt), ids in sorted(self.uses.items()):
            cap = REGISTRY[construct]
            rows.append({"construct": construct, "format": fmt, "native": cap.native[fmt],
                         "fallback": cap.fallback[fmt], "count": len(ids), "edit_ids": sorted(ids)})
        return rows

    def fallbacks(self) -> list[dict]:
        return [r for r in self.entries() if not r["native"]]


def registry_table() -> list[dict]:
    return [{"construct": c.construct, "description": c.description, "native": dict(sorted(c.native.items())),
             "fallback": dict(sorted(c.fallback.items()))} for _, c in sorted(REGISTRY.items())]


def build_report(*, timeline_id: str, log: CapabilityLog, outputs: Mapping[str, Mapping], counts: Mapping[str, int],
                 checks: Mapping[str, object], acceptance_gaps: Iterable[str] = ()) -> dict:
    """The export report (JSON-ready, deterministic: no wall-clock times)."""
    return {
        "schema": REPORT_SCHEMA,
        "registry": REGISTRY_VERSION,
        "timeline_id": timeline_id,
        "outputs": {k: dict(v) for k, v in sorted(outputs.items())},
        "counts": dict(sorted(counts.items())),
        "constructs": log.entries(),
        "fallbacks": log.fallbacks(),
        "dropped": [],                  # by construction: an unregistered construct raises instead
        "checks": dict(sorted(checks.items())),
        "acceptance_gaps": list(acceptance_gaps),
        "registry_table": registry_table(),
    }


def write_report(report: Mapping, path: Path) -> Path:
    data = (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    with atomic_output(Path(path)) as tmp:
        tmp.write_bytes(data)
    return Path(path)
