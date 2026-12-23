"""Pure edit validation (spec §9.2-9.3, plan T7; acceptance A16/A17). No I/O: callers pass the catalog records.

Rules:
- timeline: every decision belongs to the timeline and its rate; (track, seq) unique; per track, seq order = time
  order and no overlaps; V1 is contiguous from frame 0 (no gaps).
- sources: ORIGINAL media only (no sidecars / LRF proxies), status ok, nominal rate = the asset's, range inside the
  asset, inside its moment and shot when referenced.
- timing: `realtime` on-screen duration = REAL source duration +-1 timeline frame (deterministic cadence; VFR is
  measured on real pts and fails closed without them); `creative_conform` / `slow_motion` are frame-for-frame
  (timeline frames = source frames). creative_conform only at NTSC/integer pairs and never on VFR; slow motion needs a
  source >= 2x the timeline rate. The planner may use a non-realtime mode only where the conform policy allows it.
- audio-sync guard: speech / important audio (`audio_sync_required`) => realtime unless the owner overrides; speech
  inside the range must set the flag. `speech_spans` are on the AUDIO clock (seconds from the audio stream's start,
  as whisper reports them) and are shifted onto the video clock by the decision's `av_offset_s`.
- real time is fail-closed: a span that cannot be verified (VFR without pts, missing rate, bad range) is an error
  in EVERY timing mode.
- planner realtime events on V1 follow `realtime_tl_out` exactly (cumulative real time, nearest, ties to even);
  other realtime events keep the +-1 frame guard.
- transitions: a cut point's transition_out equals the next event's transition_in on the same track; dissolves need
  source handles (src_in - d >= 0, src_out + d <= end) on the side they apply to.
- sync links: one V event + A events of the same asset per `link_group`, explicit signed `link_offset`s that match
  the source offset; linked events overlap.
- audio-only assets (music beds) are not editable yet: defined in T15.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping, Optional, Sequence

from travelstudio.core.models import (AssetKind, AssetStatus, CreativeRecipe, EditDecision, FramingRecipe,
                                      MediaAsset, Moment, ReviewDecision, Shot, Timeline)
from travelstudio.editorial.conform import (PtsSource, conform_allows, is_ntsc_pair, realtime_tl_out,
                                            source_real_span)


@dataclass(frozen=True, order=True)
class Issue:
    edit_id: str            # "" for timeline-level issues
    code: str
    message: str


class EditValidationError(ValueError):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("; ".join(f"{i.edit_id or 'timeline'}: [{i.code}] {i.message}" for i in issues))


def _speech_overlaps(spans: Iterable, start: Fraction, end: Fraction, av_offset: Fraction) -> bool:
    """`spans` on the audio clock; shifted by av_offset (audio start - video start) onto the video clock."""
    for s, e in spans:
        if Fraction(str(s)) + av_offset < end and Fraction(str(e)) + av_offset > start:
            return True
    return False


def _handle_frames(d: EditDecision, n: int) -> int:
    """Source frames needed for an n-timeline-frame dissolve handle."""
    if d.timing_mode != "realtime":
        return n
    return math.ceil(Fraction(n) * d.src_rate / d.tl_rate)


def validate_decision(d: EditDecision, asset: MediaAsset, *, moment: Optional[Moment] = None,
                      shot: Optional[Shot] = None, pts: PtsSource | None = None,
                      conform_policy: Optional[CreativeRecipe] = None,
                      speech_spans: Optional[Sequence] = None) -> list[Issue]:
    """All rule violations of one decision against its source records (empty list = valid). `pts` = the asset's
    real presentation timestamps (see `source_real_span`); `speech_spans` = (start, end) real seconds of speech in
    the asset, on the AUDIO clock (shifted by `d.av_offset_s`)."""
    out: list[Issue] = []

    def bad(code: str, msg: str) -> None:
        out.append(Issue(d.edit_id, code, msg))

    if asset.asset_id != d.asset_id:
        bad("asset.mismatch", f"decision references {d.asset_id}, got the record of {asset.asset_id}")
        return out
    if asset.kind == AssetKind.AUDIO:
        bad("asset.audio_unsupported", "audio-only assets (music beds) in edit decisions are defined in T15")
        return out
    if asset.kind == AssetKind.SIDECAR or asset.sidecar_of is not None:
        bad("asset.not_original", "decisions must reference the original asset, not a sidecar/LRF proxy")
    if asset.status != AssetStatus.OK:
        bad("asset.status", f"asset status is {asset.status.value}")
    for name, n in (("transition_in", d.transition_in), ("transition_out", d.transition_out)):
        if n.startswith("dissolve:") and int(n.split(":", 1)[1]) > d.tl_frames:
            bad("transition.length", f"{name} {n} is longer than the clip ({d.tl_frames} frames)")

    if asset.kind == AssetKind.PHOTO:
        if not d.track.startswith("V"):
            bad("photo.track", "photos belong on a video track")
        if d.photo_move_recipe_id is None:
            bad("photo.move", "a photo decision needs a photo_move recipe (id + digest)")
        if (d.src_in, d.src_out) != (0, 1):
            bad("range.photo", "a photo's source range is [0, 1)")
        if d.timing_mode != "realtime" or d.src_real_in != 0 or d.src_real_out != 0:
            bad("photo.timing", "photos are realtime with a zero real span (duration comes from the photo move)")
        return sorted(out)

    if d.photo_move_recipe_id is not None:
        bad("photo.move", "a photo_move recipe is only for photo assets")
    for side, n, ok in (("transition_in", d.transition_in, lambda k: d.src_in - k >= 0),
                        ("transition_out", d.transition_out,
                         lambda k: asset.frame_count is None or d.src_out + k <= asset.frame_count)):
        if n.startswith("dissolve:"):
            k = _handle_frames(d, int(n.split(":", 1)[1]))
            if not ok(k):
                bad("transition.handles", f"{side} {n} needs {k} source frames of handle beyond the range")
    if asset.rate is not None and d.src_rate != asset.rate:
        bad("rate.mismatch", f"src_rate {d.src_rate} != asset rate {asset.rate}")
    if asset.frame_count is not None and d.src_out > asset.frame_count:
        bad("range.asset", f"[{d.src_in}, {d.src_out}) exceeds the asset's {asset.frame_count} frames")
    if d.moment_id is not None:
        if moment is None:
            bad("moment.unknown", f"moment {d.moment_id} not supplied/found")
        elif moment.moment_id != d.moment_id or moment.asset_id != d.asset_id:
            bad("moment.mismatch", f"moment record {moment.moment_id} does not match")
        elif d.src_in < moment.src_in or d.src_out > moment.src_out:
            bad("range.moment", f"[{d.src_in}, {d.src_out}) outside moment [{moment.src_in}, {moment.src_out})")
    if d.shot_id is not None:
        if shot is None:
            bad("shot.unknown", f"shot {d.shot_id} not supplied/found")
        elif shot.shot_id != d.shot_id or shot.asset_id != d.asset_id:
            bad("shot.mismatch", f"shot record {shot.shot_id} does not match")
        elif d.src_in < shot.src_in or d.src_out > shot.src_out:
            bad("range.shot", f"[{d.src_in}, {d.src_out}) outside shot [{shot.src_in}, {shot.src_out})")

    # stored real span must agree with the real pts (tolerance: half a nominal source frame + 1 ms pts rounding)
    try:
        real = source_real_span(asset, d.src_in, d.src_out, pts=pts)
    except ValueError as exc:                                  # VfrTimingError included: fail closed, every mode
        real = None
        bad("real_span.unverified", f"{exc}; the real span cannot be verified (fail closed)")
    if real is not None:
        tol = Fraction(1, 2) / d.src_rate + Fraction(1, 1000)
        if abs(real[0] - d.src_real_in) > tol or abs(real[1] - d.src_real_out) > tol:
            bad("real_span.mismatch", f"stored real span [{float(d.src_real_in):.3f}, {float(d.src_real_out):.3f}] "
                                      f"s != source [{float(real[0]):.3f}, {float(real[1]):.3f}] s")

    if d.timing_mode == "realtime":
        if abs(d.tl_frames - d.real_seconds() * d.tl_rate) > 1:
            bad("duration.realtime", f"{d.tl_frames} timeline frames ({float(d.tl_seconds()):.3f} s) != real source "
                                     f"duration {float(d.real_seconds()):.3f} s +-1 frame")
    else:
        if d.tl_frames != d.src_frames:
            bad("duration.frame_for_frame", f"{d.timing_mode}: {d.tl_frames} timeline frames != "
                                            f"{d.src_frames} source frames")
        if d.timing_mode == "creative_conform":
            if asset.vfr:
                bad("conform.vfr", "VFR sources are conformed by timestamp (realtime), never by frame index")
            if not is_ntsc_pair(d.src_rate, d.tl_rate):
                bad("conform.ratio", f"{d.src_rate} -> {d.tl_rate} is not an NTSC/integer pair: realtime only")
        if d.timing_mode == "slow_motion" and d.src_rate < 2 * d.tl_rate:
            bad("slow_motion.rate", f"slow motion needs a source >= 2x the timeline rate ({d.src_rate})")
        if d.audio_sync_required and d.override is None:
            bad("sync.guard", f"{d.timing_mode} on a shot with speech/important audio needs an owner override")
        if d.decision_source == "planner" and (conform_policy is None or not conform_allows(
                conform_policy, d.src_rate, d.tl_rate, d.timing_mode, audio_role=d.audio_role,
                sync=d.audio_sync_required)):
            bad("conform.policy", f"the planner may use {d.timing_mode} only where the conform policy allows it")
    if speech_spans and not d.audio_sync_required and _speech_overlaps(speech_spans, d.src_real_in,
                                                                       d.src_real_out, d.av_offset_s):
        bad("sync.flag", "speech lies inside the range: audio_sync_required must be true")
    return sorted(out)


def check_tracks(timeline: Timeline, decisions: Sequence[EditDecision]) -> list[Issue]:
    """Timeline-level structure: membership, rate, unique (track, seq), order, overlaps, V1 contiguity."""
    out: list[Issue] = []
    seen: set[tuple[str, int]] = set()
    by_track: dict[str, list[EditDecision]] = defaultdict(list)
    for d in decisions:
        if d.timeline_id != timeline.timeline_id:
            out.append(Issue(d.edit_id, "timeline.mismatch", f"belongs to {d.timeline_id}"))
        if d.tl_rate != timeline.rate:
            out.append(Issue(d.edit_id, "timeline.rate", f"tl_rate {d.tl_rate} != timeline rate {timeline.rate}"))
        if (d.track, d.seq) in seen:
            out.append(Issue(d.edit_id, "seq.duplicate", f"duplicate seq {d.seq} on {d.track}"))
        seen.add((d.track, d.seq))
        by_track[d.track].append(d)
    if decisions and "V1" not in by_track:
        out.append(Issue("", "track.missing_v1", "a timeline needs a V1 picture track"))
    for track, items in by_track.items():
        items = sorted(items, key=lambda x: x.seq)
        if track == "V1" and items[0].tl_in != 0:
            out.append(Issue(items[0].edit_id, "track.start", f"V1 starts at frame {items[0].tl_in}, not 0"))
        for prev, cur in zip(items, items[1:]):
            if cur.tl_in < prev.tl_in:
                out.append(Issue(cur.edit_id, "track.order", f"seq {cur.seq} starts before seq {prev.seq}"))
            elif cur.tl_in < prev.tl_out:
                out.append(Issue(cur.edit_id, "track.overlap", f"overlaps {prev.edit_id} by "
                                                               f"{prev.tl_out - cur.tl_in} frames"))
            elif track == "V1" and cur.tl_in > prev.tl_out:
                out.append(Issue(cur.edit_id, "track.gap", f"{cur.tl_in - prev.tl_out}-frame gap after "
                                                           f"{prev.edit_id}"))
            if cur.tl_in == prev.tl_out and prev.transition_out != cur.transition_in:
                out.append(Issue(cur.edit_id, "transition.pair", f"transition_in {cur.transition_in} != "
                                                                 f"{prev.edit_id} transition_out {prev.transition_out}"))
    out += _realtime_rule(timeline, by_track.get("V1", []))
    out += _links(decisions)
    return sorted(out)


def _realtime_rule(timeline: Timeline, v1: Sequence[EditDecision]) -> list[Issue]:
    """Planner realtime events must sit exactly where `realtime_tl_out` puts them (cumulative exact real time).
    After any other event (owner, frame-for-frame, photo) the running time resyncs to its actual out point."""
    out: list[Issue] = []
    cum = Fraction(0)
    for d in sorted(v1, key=lambda x: x.seq):
        if d.timing_mode == "realtime" and d.decision_source == "planner" and d.real_seconds() > 0:
            want = realtime_tl_out(cum, d.real_seconds(), timeline.rate)
            if d.tl_out != want:
                out.append(Issue(d.edit_id, "duration.realtime_rule",
                                 f"planner realtime tl_out {d.tl_out} != {want} (cumulative real-time rule)"))
            cum += d.real_seconds()
        else:
            cum = Fraction(d.tl_out) / timeline.rate
    return out


def _links(decisions: Sequence[EditDecision]) -> list[Issue]:
    groups: dict[str, list[EditDecision]] = defaultdict(list)
    for d in decisions:
        if d.link_group is not None:
            groups[d.link_group].append(d)
    out: list[Issue] = []
    for g, items in sorted(groups.items()):
        vids = [d for d in items if d.track.startswith("V")]
        auds = [d for d in items if d.track.startswith("A")]
        anchor = sorted(items, key=lambda d: d.edit_id)[0].edit_id
        if len(vids) != 1:
            out.append(Issue(anchor, "link.video", f"{g}: {len(vids)} video events (need exactly 1)"))
            continue
        if not auds:
            out.append(Issue(anchor, "link.audio", f"{g}: no audio events"))
        v = vids[0]
        for a in auds:
            if a.asset_id != v.asset_id:
                out.append(Issue(a.edit_id, "link.asset", f"{g}: linked to a different asset"))
                continue
            if a.tl_in - v.tl_in != a.link_offset:
                out.append(Issue(a.edit_id, "link.offset", f"{g}: starts {a.tl_in - v.tl_in} frames from its V event, "
                                                           f"link_offset says {a.link_offset}"))
            if not (a.tl_in < v.tl_out and a.tl_out > v.tl_in):
                out.append(Issue(a.edit_id, "link.overlap", f"{g}: does not overlap its V event"))
            if a.timing_mode == v.timing_mode == "realtime" and abs(
                    (a.src_real_in - v.src_real_in) * v.tl_rate - a.link_offset) > 1:
                out.append(Issue(a.edit_id, "link.sync", f"{g}: source offset "
                                                         f"{float(a.src_real_in - v.src_real_in):.3f} s does not match "
                                                         f"link_offset {a.link_offset} frames (out of sync)"))
    return out


def validate_timeline(timeline: Timeline, decisions: Sequence[EditDecision], assets: Mapping[str, MediaAsset], *,
                      moments: Optional[Mapping[str, Moment]] = None, shots: Optional[Mapping[str, Shot]] = None,
                      pts: Optional[Mapping[str, PtsSource]] = None,
                      conform_policy: Optional[CreativeRecipe] = None,
                      speech: Optional[Mapping[str, Sequence]] = None,
                      recipes: Optional[Mapping[str, CreativeRecipe | FramingRecipe]] = None) -> list[Issue]:
    """Every issue of a timeline, sorted (deterministic regardless of input order). Mappings are keyed by id;
    `recipes` by digest (when given, every framing reference must resolve)."""
    out = check_tracks(timeline, decisions)
    moments, shots, pts, speech = moments or {}, shots or {}, pts or {}, speech or {}
    offsets: dict[str, set] = defaultdict(set)
    for d in decisions:
        offsets[d.asset_id].add(d.av_offset_s)
    for aid, seen in sorted(offsets.items()):
        if len(seen) > 1:
            first = sorted(d.edit_id for d in decisions if d.asset_id == aid)[0]
            out.append(Issue(first, "av_offset.inconsistent", f"{aid}: decisions disagree on av_offset_s "
                                                              f"{sorted(str(x) for x in seen)} (one probe per asset)"))
    if (conform_policy is not None and timeline.conform_policy_digest is not None
            and conform_policy.digest() != timeline.conform_policy_digest):
        out.append(Issue("", "timeline.policy", "conform policy differs from the one the timeline records"))
    for d in decisions:
        asset = assets.get(d.asset_id)
        if asset is None:
            out.append(Issue(d.edit_id, "asset.unknown", f"{d.asset_id} not in the catalog"))
            continue
        out += validate_decision(d, asset, moment=moments.get(d.moment_id) if d.moment_id else None,
                                 shot=shots.get(d.shot_id) if d.shot_id else None, pts=pts.get(d.asset_id),
                                 conform_policy=conform_policy, speech_spans=speech.get(d.asset_id))
        if recipes is not None:
            for rid, dig, kind in ((d.framing_recipe_id, d.framing_recipe_digest, "framing"),
                                   (d.photo_move_recipe_id, d.photo_move_recipe_digest, "photo_move")):
                if dig is None:
                    continue
                r = recipes.get(dig)
                r_kind = "framing" if isinstance(r, FramingRecipe) else getattr(r, "kind", None)
                if r is None:
                    out.append(Issue(d.edit_id, "recipe.unknown", f"{kind} recipe {dig} not found"))
                elif r.recipe_id != rid or r_kind != kind:
                    out.append(Issue(d.edit_id, "recipe.mismatch", f"digest belongs to {r_kind} {r.recipe_id}"))
    return sorted(out)


def assert_valid(timeline: Timeline, decisions: Sequence[EditDecision], assets: Mapping[str, MediaAsset],
                 **kw) -> None:
    issues = validate_timeline(timeline, decisions, assets, **kw)
    if issues:
        raise EditValidationError(issues)


def approval_state(reviews: Iterable[ReviewDecision], gate: str, subject_id: str) -> Optional[ReviewDecision]:
    """The owner's current decision on `subject_id` at a gate: the latest matching ReviewDecision (created_at, then
    review_id). A review of another subject never counts. Nothing else changes approval state."""
    mine = [r for r in reviews if r.gate == gate and r.subject_id == subject_id and r.by == "owner"]
    return max(mine, key=lambda r: (r.created_at, r.review_id)) if mine else None
