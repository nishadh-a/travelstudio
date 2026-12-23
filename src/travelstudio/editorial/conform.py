"""Timing of source media on the timeline (spec §9.3, plan T7/T11): real-time spans and the conform policy.

Nominal frame/rate is NOT real time for VFR media (the iPhone "120 fps" slo-mo files run ~29.4 fps on average:
nominal 15.8 s, real 66.25 s). Every `realtime` duration is therefore measured on REAL presentation timestamps.
`source_real_span` is pure: the caller injects the pts (signals@2 `(frame, t_real)` samples, a probe, or any
frame -> seconds callable); T11 wires the real probe.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Sequence, Union

from travelstudio.core.models import CreativeRecipe, MediaAsset
from travelstudio.core.rational import fmt_rational, parse_seconds

PtsSource = Union[Callable[[int], Union[Fraction, float, int, str]], Sequence]
NTSC_PAIRS: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(30), Fraction(30000, 1001)),
    (Fraction(24), Fraction(24000, 1001)),
    (Fraction(60), Fraction(60000, 1001)),
)


class VfrTimingError(ValueError):
    """A VFR source was timed without real presentation timestamps."""


def _sample(s) -> tuple[int, Fraction]:
    if isinstance(s, tuple) and len(s) == 2:
        frame, t = s
    else:                                    # e.g. analysis.signals.SignalSample
        frame, t = s.frame, s.t_real
    return int(frame), parse_seconds(t)


def _samples(samples: Sequence) -> list[tuple[int, Fraction]]:
    pts = sorted(_sample(s) for s in samples)
    frames = [f for f, _ in pts]
    if len(set(frames)) != len(frames):
        raise ValueError("pts samples must have unique frame indices")
    if len(pts) < 2:
        raise ValueError("at least two pts samples are needed to interpolate real time")
    if any(t1 < t0 for (_, t0), (_, t1) in zip(pts, pts[1:])):
        raise ValueError("pts samples must be non-decreasing in time")
    return pts


def _interp(pts: list[tuple[int, Fraction]], frame: int) -> Fraction:
    # piecewise linear; outside the sampled range, extend the nearest segment
    for (f0, t0), (f1, t1) in zip(pts, pts[1:]):
        if frame <= f1:
            break
    return t0 + (t1 - t0) * Fraction(frame - f0, f1 - f0)


def source_real_span(asset: MediaAsset, src_in: int, src_out: int, *, pts: PtsSource | None = None,
                     last_frame_duration: Fraction | None = None) -> tuple[Fraction, Fraction]:
    """Real presentation time (exact seconds on the VIDEO clock, from the video's first frame) of source frames
    [src_in, src_out). The end is the instant the last used frame ends: the pts of frame `src_out` when it exists;
    when `src_out == frame_count` (no next frame) it is the last frame's pts + its duration (`last_frame_duration`
    when the probe knows it, else the preceding frame interval).
    Constant-rate media without `pts`: frames / nominal rate. VFR media REQUIRE `pts` (never guessed from the
    nominal rate): a callable frame -> seconds, or `(frame, t_real)` samples / objects with `.frame` + `.t_real`
    (interpolated linearly, exact)."""
    if src_in < 0 or src_out <= src_in:
        raise ValueError(f"invalid source range [{src_in}, {src_out})")
    if asset.frame_count is not None and src_out > asset.frame_count:
        raise ValueError(f"source range [{src_in}, {src_out}) exceeds the asset's {asset.frame_count} frames")
    if pts is None:
        if asset.vfr:
            raise VfrTimingError(f"{asset.asset_id} is VFR: real time needs presentation timestamps (pts)")
        if asset.rate is None:
            raise ValueError(f"{asset.asset_id} has no frame rate")
        return Fraction(src_in) / asset.rate, Fraction(src_out) / asset.rate
    if callable(pts):
        at = lambda f: parse_seconds(pts(f))                                    # noqa: E731
    else:
        table = _samples(pts)
        at = lambda f: _interp(table, f)                                        # noqa: E731
    start = at(src_in)
    if asset.frame_count is not None and src_out == asset.frame_count:
        last = at(src_out - 1)
        if last_frame_duration is not None:
            dur = parse_seconds(last_frame_duration)
        elif src_out - 1 > 0:
            dur = last - at(src_out - 2)
        else:
            raise ValueError("a one-frame span at the end needs last_frame_duration")
        end = last + dur
    else:
        end = at(src_out)
    if end < start:
        raise ValueError("pts run backwards over the source range")
    return start, end


def realtime_tl_out(tl_in_real_cum: Fraction, real_seconds: Fraction, tl_rate: Fraction) -> int:
    """The deterministic realtime rule (T11): an event's timeline out frame is the cumulative on-screen time at its
    end x timeline rate, rounded to nearest (ties to even). `tl_in_real_cum` = on-screen seconds before the event
    (sum of previous events' real durations on the track). Accumulating in exact seconds keeps a long timeline from
    drifting; each event is within +-1 frame of its own real duration."""
    return round((Fraction(tl_in_real_cum) + Fraction(real_seconds)) * Fraction(tl_rate))


def is_ntsc_pair(src_rate: Fraction, tl_rate: Fraction) -> bool:
    """30<->29.97, 24<->23.976, 60<->59.94 or identical rates: frame-for-frame changes speed by <= 0.1%."""
    if src_rate == tl_rate:
        return True
    return any({src_rate, tl_rate} == {a, b} for a, b in NTSC_PAIRS)


def default_conform_policy() -> CreativeRecipe:
    """conform_policy@1 (spec §9.3, amendment 3): `realtime` everywhere by default; the planner may use
    `creative_conform` only for silent / music-bed b-roll (no sync-required audio) at NTSC/integer pairs, where the
    0.1% speed change is invisible. Non-integer ratios and VFR sources are always realtime; slow motion is an owner
    decision only."""
    rules = []
    for a, b in NTSC_PAIRS:
        for src, tl in ((a, b), (b, a)):
            rules.append({"src_rate": fmt_rational(src), "tl_rate": fmt_rational(tl), "modes": ["creative_conform"],
                          "audio_roles": ["muted", "music"]})
    return CreativeRecipe(recipe_id="conform_policy@1", kind="conform_policy", version=1, source="default",
                          params={"default_mode": "realtime", "rules": rules, "vfr": "realtime_only"})


def conform_allows(policy: CreativeRecipe, src_rate: Fraction, tl_rate: Fraction, mode: str, *, audio_role: str,
                   sync: bool) -> bool:
    """Whether a conform policy lets the PLANNER pick `mode` for this pair. Owner decisions are checked by
    validation rules instead (they may use any frame-for-frame mode the guards allow)."""
    if policy.kind != "conform_policy":
        raise ValueError(f"{policy.recipe_id} is not a conform policy")
    if mode == policy.params.get("default_mode", "realtime"):
        return True
    if sync:
        return False
    for rule in policy.params.get("rules", []):
        if (Fraction(rule["src_rate"]) == src_rate and Fraction(rule["tl_rate"]) == tl_rate
                and mode in rule.get("modes", []) and audio_role in rule.get("audio_roles", [])):
            return True
    return False
