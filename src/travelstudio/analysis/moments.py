"""moments@1: rule-based moment detection inside continuous recordings (M3 T5).

A shot is the technical unit; a moment is the editorial unit. One 60 s take can hold several moments without any cut.
Everything here is deterministic local rules over signals@2 + the M2 payloads (speech timings, L2 semantic, salience);
every constant lives in the frozen, versioned `MomentRecipe`.

Algorithm (plan T5):
1. Shots shorter than `short_shot_s` (real seconds) -> one moment = the whole shot (no fragmentation).
2. Novelty per sample = weighted sum of robust-z composition change and audio onset (both normalised per shot) plus
   event indicators: smoothed motion-state change, brief raw motion events (whip pan / jolt that the 3-sample majority
   erases), face appearance/disappearance, speech start/end (from segment TIMINGS, not loudness). Motion magnitude is
   never used: a motion peak alone is only a boundary candidate, never evidence of a meaningful moment.
   Peaks >= `novelty_threshold`, greedily at least `peak_min_dist_s` apart (REAL time) -> boundaries.
3. Segments between boundaries; segments shorter than `min_segment_s` merge into the more similar neighbour.
4. Candidates = 1..`max_segments` adjacent segments spanning [min_len_s, max_len_s]; segments longer than max_len_s
   are covered by windows (regular grid + windows anchored on events: speech, onsets, faces, L2 evidence frames).
   Each is scored by salience, faces, voiced share, audio peak, L2 evidence frames inside, camera stability.
5. Hard boundary snapping: a cut on a moving sample moves (<= snap_s) to a static sample or a motion-state change;
   never inside a speech segment (extend to its start - pad / end + pad; the shot's own edges are the only exception);
   integer source frames rounded outward, inclusive in / exclusive out, inside the parent shot.
6. Kinds by rule (see `_kind`).
7. Selection: same-kind NMS (IoU >= nms_iou, or near-containment), different-kind overlaps kept and recorded in
   evidence (only near-duplicates >= cross_kind_max_iou are dropped); density cap ~1 per density_s; score floor except
   for the shot's best.
8. Description from L2: the shot description + actions/expressions/gestures/... when at least one L2 evidence frame
   (the frames actually sent) lies inside the span -> `l2_evidence`; otherwise the shot text is carried as
   `inherited_from_shot` (semantic uncertainty). L2 lists are shot-level, so "inside" means "the model saw this span".
   No L2 at all -> a measured rules summary (`rules`).
9. Confidence = number of independent signal families agreeing (speech, faces, audio transient, L2 evidence, visual
   change) mapped through `confidence_levels`. Visual/motion alone caps at the second level (0.3).

moments@2 (`MomentRecipe2`, the default; @1 stays available unchanged for comparison), after the T6 evaluation of @1
showed it was audio/speech-driven and blind to purely visual events:
* visual-event channel: robust-z brightness shift over `luma_window_s` (reveal, lights up / out) and sustained
  composition change over `comp_window_s` (new scene, set piece); its rise adds to the novelty, its crossings and
  salience peaks anchor windows, it scores (`s_visual`) and forms its own `scene` confidence family (camera motion
  is a separate `camera` family). A visual event names `scenic_reveal` (few faces) or `action` (people, static frame).
* `speech` only for nearby human dialogue: trusted segments with a language decision AND (faces present OR the voice
  louder than the shot median); otherwise the voice is ambient (ride/show soundtrack, PA).
* a face growing close to the camera + an audio onset -> `reaction`.
* coverage: in shots >= coverage_min_shot_s, every coverage_bin_s stretch whose interest (visual novelty, onset z,
  salience z) is in the shot's top tertile gets a moment first (exempt from the floor, inside the density cap).

moments@3 (`MomentRecipe3`, the default since the @1/@2 review; @1/@2 stay reproducible): dialogue counts trusted
long monologues; shots < 1.0 s real get no moment, shots < min_len_s keep a whole-shot moment with confidence <= 0.3;
the speech rule is NEVER violated, frame-exact (an in-point that would round into trusted speech rounds up, an
out-point rounds down; @1/@2 allowed up to one frame at abutting segments).

Stage (all recipes): provenance `created_at` = the input epoch, i.e. the latest `created_at` among the technical,
speech and semantic analyses the moments derive from (deterministic for identical inputs); a shot that loses its
technical row or its signals artifact loses its `rules` moments (with an error entry); summary lengths are real
seconds.

Times: everything mixing audio/speech with frames uses `t_real` (VFR / slo-mo safe); real time <-> frame conversion
interpolates the samples' (frame, t_real) pairs, the sample `frame` being authoritative.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from travelstudio.catalog import db
from travelstudio.core.atomic import exclusive_lock
from travelstudio.core.jobs import JobRunner, inputs_hash
from travelstudio.core.models import AssetKind, AssetStatus, Evidence, ModelRun, Moment, make_moment_id
from travelstudio.core.project import ProjectPaths

MOMENTS_RECIPE = "moments@1"
STAGE = "moments"


class MomentRecipe(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str = MOMENTS_RECIPE
    # 1 short shots / lengths (real seconds)
    short_shot_s: float = 6.0
    min_len_s: float = 2.5
    max_len_s: float = 12.0
    target_min_s: float = 3.0
    target_max_s: float = 8.0
    max_segments: int = 3
    window_s: float = 6.0               # windows covering an over-long segment
    window_stride_s: float = 3.0
    event_lead: float = 0.35            # an event sits at 35% of its anchored window (lead-in before it)
    # 2 novelty
    w_comp: float = 0.8                 # x robust z of composition change
    w_onset: float = 0.6                # x robust z of audio onset (transients: claps, laughs)
    w_motion: float = 2.5               # smoothed motion-state change (segment context)
    w_brief_motion: float = 1.0         # one-sample raw motion event (whip-pan reveal / jolt)
    w_face: float = 2.0                 # face appearance / disappearance
    w_speech: float = 3.0               # speech segment start / end
    z_cap: float = 6.0
    comp_floor: float = 0.03            # minimum robust scale (Bhattacharyya distance)
    onset_floor: float = 0.02           # minimum robust scale (onset strength; noise baseline is shot-specific)
    novelty_threshold: float = 2.5
    peak_min_dist_s: float = 1.5
    min_segment_s: float = 1.5
    # speech segments that drive the hard rule (whisper sometimes emits one "segment" over minutes of ambience)
    speech_min_cps: float = 1.0         # text chars per second below which a segment longer than speech_short_s ...
    speech_short_s: float = 2.0         # ... is not trusted as speech
    # 5 snapping
    speech_pad_s: float = 0.25
    snap_s: float = 0.5
    length_margin_s: float = 0.1        # keeps outward frame rounding inside [min_len_s, max_len_s]
    # 4 scoring (weights sum to 1)
    s_salience: float = 0.2
    s_faces: float = 0.2
    s_speech: float = 0.2
    s_audio: float = 0.15
    s_l2: float = 0.15
    s_stability: float = 0.1
    face_area_full: float = 0.04        # largest face >= 4% of the frame counts as a fully visible face
    onset_peak_z: float = 3.0           # audio transient
    loud_jump_db: float = 6.0           # loudness jump over the shot median (within-shot comparison only)
    loud_full_db: float = 12.0
    off_target_factor: float = 0.9      # score factor for lengths outside [target_min_s, target_max_s]
    lead_in_s: float = 0.75             # an audio transient this close to the in point leaves no lead-in ...
    lead_in_factor: float = 0.9         # ... and costs this score factor
    # 7 selection
    nms_iou: float = 0.5
    nms_containment: float = 0.3        # same kind, the shorter one >= 30% inside the longer -> dropped (anti-fragmentation)
    cross_kind_max_iou: float = 0.6     # different kinds may overlap, but near-duplicates are dropped
    other_overlap_max: float = 0.5      # an `other` moment adds nothing over a kept moment it half-covers -> dropped
    density_s: float = 6.0
    floor_score: float = 0.25
    # 6 kinds
    speech_share: float = 0.5
    face_share: float = 0.5
    camera_move_s: float = 2.0
    action_static_share: float = 0.6
    action_comp_z: float = 1.0
    establishing_static_share: float = 0.7
    establishing_within_s: float = 12.0
    scenic_beats: str = "awe,calm"
    wide_words: str = "wide,establishing,landscape,skyline,panorama,panoramic,aerial,vista,exterior,overview,cityscape"
    # 9 confidence by number of agreeing independent signal families (0..4+)
    confidence_levels: str = "0.1,0.3,0.55,0.75,0.9"


RECIPE_V1 = MomentRecipe()


class MomentRecipe2(MomentRecipe):
    """moments@2 (controller T6 evaluation of @1: audio/speech-driven, blind to purely visual events, soundtrack
    labelled as speech). Adds a visual-event channel, a dialogue-aware speech kind, close-face reactions and
    coverage-oriented selection for long takes. @1 is untouched (its own class, its own params)."""
    id: str = "moments@2"
    # visual-event channel
    luma_window_s: float = 3.0          # brightness shift over this window (reveal / lights up / lights out)
    luma_floor: float = 2.0             # minimum robust scale, 8-bit luma levels
    comp_window_s: float = 2.0          # sustained composition change = trailing sum over this window
    comp_sum_floor: float = 0.08
    visual_event_z: float = 2.5         # a visual event: luma-shift or sustained-composition z at least this
    w_visual: float = 1.5               # novelty: x rise of the visual curve (onset of a sustained change)
    sal_floor: float = 0.5
    # close-face reaction (someone turns to / leans into the camera)
    face_close_area: float = 0.04       # largest face at least 4% of the frame ...
    face_close_jump: float = 0.025      # ... having grown by this much within face_close_window_s
    face_close_window_s: float = 2.0
    w_face_close: float = 2.0
    reaction_onset_z: float = 2.0       # audio onset needed with a close face
    # dialogue-aware speech kind
    dialogue_face_share: float = 0.25
    # scoring weights (sum 1)
    s_salience: float = 0.15
    s_faces: float = 0.15
    s_speech: float = 0.15
    s_audio: float = 0.1
    s_l2: float = 0.1
    s_stability: float = 0.05
    s_visual: float = 0.3
    floor_score: float = 0.2
    # coverage for long takes
    coverage_min_shot_s: float = 30.0
    coverage_bin_s: float = 10.0
    coverage_quantile: float = 0.6667   # bins at or above this quantile of bin interest are guaranteed a moment
    coverage_min_overlap: float = 0.6   # a moment counts for a bin when >= 60% of it lies inside the bin
    whole_shot_grid: bool = True        # grid windows over the whole shot (not only over-long segments)


RECIPE_V2 = MomentRecipe2()


class MomentRecipe3(MomentRecipe2):
    """moments@3 (review of @1/@2; @1/@2 stay reproducible):
    * dialogue voiced share and its loudness check include trusted LONG segments (monologues > max_len_s), as @1's
      voiced share does (@2 ignored them and labelled monologues ambient);
    * short-shot policy: shots shorter than `min_shot_s` real seconds get NO moment (reported as skipped_subsecond);
      shots shorter than `min_len_s` keep a whole-shot moment with confidence capped at `short_shot_confidence`
      and a `short_shot` evidence note;
    * frame-exact speech rule: an in-point that rounds into trusted speech is rounded UP (ceil), an out-point
      DOWN (floor); no edge is ever even a fraction of a frame inside a trusted segment (@1/@2: <= 1 frame)."""
    id: str = "moments@3"
    min_shot_s: float = 1.0
    short_shot_confidence: float = 0.3
    frame_exact: bool = True


RECIPE_V3 = MomentRecipe3()
RECIPE = RECIPE_V3
RECIPES = {RECIPE_V1.id: RECIPE_V1, RECIPE_V2.id: RECIPE_V2, RECIPE_V3.id: RECIPE_V3}


def recipe_params(recipe: MomentRecipe = RECIPE) -> dict:
    return recipe.model_dump(mode="json")


@dataclass
class Candidate:
    t_in: float
    t_out: float
    f_in: int
    f_out: int
    kind: str = "other"
    score: float = 0.0
    confidence: float = 0.0
    origin: str = "segments"
    feats: dict = field(default_factory=dict)
    families: list = field(default_factory=list)
    rule: str = ""
    overlaps: list = field(default_factory=list)       # (other f_in, other kind, iou)


# --- time base ----------------------------------------------------------------------------------------------------
class _Clock:
    """Real seconds (from asset start) <-> absolute source frames for one shot."""

    def __init__(self, shot, sig):
        self.rate = Fraction(shot.rate)
        self.vfr = bool(sig.vfr)
        fr = np.array([s.frame for s in sig.samples], dtype=float)
        tr = np.array([s.t_real for s in sig.samples], dtype=float)
        ok = np.concatenate([[True], np.diff(tr) > 0]) if len(tr) else np.array([], bool)
        self.fr, self.tr = fr[ok], tr[ok]
        self.src_in, self.src_out = shot.src_in, shot.src_out
        self.t0, self.t1 = self.time_of(shot.src_in), self.time_of(shot.src_out)
        self.frame_s = (self.t1 - self.t0) / max(1, shot.src_out - shot.src_in)

    def _slope(self, i, j):
        return (self.tr[j] - self.tr[i]) / (self.fr[j] - self.fr[i])

    def time_of(self, f) -> float:
        if not self.vfr or len(self.fr) < 2:
            if self.vfr and len(self.fr) == 1:
                return float(self.tr[0] + (f - self.fr[0]) / float(self.rate))
            return float(Fraction(int(f)) / self.rate) if float(f).is_integer() else float(f) / float(self.rate)
        if f <= self.fr[0]:
            return float(self.tr[0] + (f - self.fr[0]) * self._slope(0, 1))
        if f >= self.fr[-1]:
            return float(self.tr[-1] + (f - self.fr[-1]) * self._slope(-2, -1))
        return float(np.interp(f, self.fr, self.tr))

    def frame_of(self, t) -> float:
        if not self.vfr or len(self.fr) < 2:
            if self.vfr and len(self.fr) == 1:
                return float(self.fr[0] + (t - self.tr[0]) * float(self.rate))
            return t * float(self.rate)
        if t <= self.tr[0]:
            return float(self.fr[0] + (t - self.tr[0]) / self._slope(0, 1))
        if t >= self.tr[-1]:
            return float(self.fr[-1] + (t - self.tr[-1]) / self._slope(-2, -1))
        return float(np.interp(t, self.tr, self.fr))


# --- small helpers ------------------------------------------------------------------------------------------------
def _robust_z(x, floor: float, cap: float) -> np.ndarray:
    a = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)   # a NaN never poisons a shot
    if not a.size:
        return a
    med = float(np.median(a))
    scale = max(1.4826 * float(np.median(np.abs(a - med))), floor)
    return np.clip((a - med) / scale, 0.0, cap)


def _levels(recipe) -> list[float]:
    return [float(v) for v in recipe.confidence_levels.split(",")]


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _iou(a: Candidate, b: Candidate) -> float:
    inter = _overlap(a.t_in, a.t_out, b.t_in, b.t_out)
    union = (a.t_out - a.t_in) + (b.t_out - b.t_in) - inter
    return inter / union if union > 0 else 0.0


def _contain(a: Candidate, b: Candidate) -> float:
    inter = _overlap(a.t_in, a.t_out, b.t_in, b.t_out)
    return inter / max(1e-9, min(a.t_out - a.t_in, b.t_out - b.t_in))


class _Speech:
    """Speech segment timings (real seconds from asset start; M2 `segments`, never the forced re-transcription).
    * `segs` (hard no-cut rule + voiced share): plausible segments no longer than max_len_s.
    * `long`: plausible segments longer than max_len_s (whisper merged several lines). No moment of at most max_len_s
      can contain them, so they count as voiced but cannot constrain cuts; a cut inside one is recorded in evidence.
    * `untrusted`: implausible text density for the length (e.g. 33 characters over 354 s of crowd noise) = whisper
      spanning non-speech; ignored, surfaced in evidence."""

    def __init__(self, speech, t0, t1, recipe=None):
        r = recipe or RECIPE
        self.language = speech.language if speech is not None else None
        self.segs, self.long, self.untrusted = [], [], []
        for g in sorted((speech.segments if speech else []), key=lambda g: (g.start, g.end)):
            a, b = float(g.start), float(g.end)
            if b <= a or b <= t0 or a >= t1:
                continue
            cps = round(len((g.text or "").strip()) / (b - a), 2)
            if b - a > r.speech_short_s and cps < r.speech_min_cps:
                self.untrusted.append((a, b, cps))
            elif b - a > r.max_len_s:
                self.long.append((a, b, cps))
            else:
                self.segs.append((a, b))

    def inside(self, x, tol=1e-6) -> bool:
        return any(a + tol < x < b - tol for a, b in self.segs)

    def escape(self, x, direction, pad, lo, hi) -> float:
        """Move a cut out of speech. direction -1: segments with a-pad < x < b push x to a-pad (start before it);
        +1: segments with a < x < b+pad push x to b+pad (end after it). If the padded point is itself inside another
        segment, the bare edge is used. Clamped to [lo, hi] (the shot's own edges are the only allowed cut in speech)."""
        for _ in range(4 * len(self.segs) + 2):
            hit = None
            for a, b in self.segs:
                if (direction < 0 and a - pad + 1e-9 < x < b - 1e-9) or (direction > 0 and a + 1e-9 < x < b + pad - 1e-9):
                    hit = (a, b)
                    break
            if hit is None:
                break
            a, b = hit
            y = a - pad if direction < 0 else b + pad
            if self.inside(y):
                y = a if direction < 0 else b
            if (direction < 0 and y <= lo) or (direction > 0 and y >= hi):
                return lo if direction < 0 else hi
            x = y
        return min(max(x, lo), hi)

    def voiced(self, a, b) -> float:
        spans = self.segs + [(s, e) for s, e, _ in self.long]
        return min(1.0, sum(_overlap(a, b, s, e) for s, e in spans) / max(1e-9, b - a))

    def starts_in(self, a, b) -> bool:
        return any(a <= s <= b for s, _ in self.segs)


# --- shot analysis --------------------------------------------------------------------------------------------------
class _Shot:
    def __init__(self, shot, sig, speech, semantic, salience, recipe):
        self.shot, self.r = shot, recipe
        self.clock = _Clock(shot, sig)
        self.samples = sig.samples
        self.T = np.array([s.t_real for s in sig.samples], dtype=float)
        self.t0, self.t1 = self.clock.t0, self.clock.t1
        self.speech = _Speech(speech, self.t0, self.t1, recipe)
        self.sem = semantic if (semantic is not None and getattr(semantic, "kind", None) == "semantic") else None
        self.zc = _robust_z([s.comp_change for s in sig.samples], recipe.comp_floor, recipe.z_cap)
        on = [s.audio_onset for s in sig.samples]
        self.zo = (_robust_z([o or 0.0 for o in on], recipe.onset_floor, recipe.z_cap) if any(o is not None for o in on)
                   else np.zeros(len(on)))
        loud = [s.loudness_db for s in sig.samples if s.loudness_db is not None]
        self.loud_med = float(np.median(loud)) if loud else None
        sal = [s.salience for s in sig.samples]
        self.sal_max = max(sal) if sal and max(sal) > 0 else None
        self.ms = [s.motion_state for s in sig.samples]
        self.raw = [s.motion_state_raw for s in sig.samples]
        self.evidence_frames = sorted(set(self.sem.evidence_frames)) if self.sem else []
        self.novelty, self.reasons = self._novelty()

    # cell k = (T[k-1], T[k]]
    def _cell(self, k):
        return (self.T[k - 1] if k else self.t0), self.T[k]

    def _novelty(self):
        r, n = self.r, len(self.samples)
        nov, why = np.zeros(n), [dict() for _ in range(n)]
        for k in range(1, n):
            lo, hi = self._cell(k)
            parts = {"comp": r.w_comp * self.zc[k], "onset": r.w_onset * self.zo[k]}
            if self.ms[k] != self.ms[k - 1]:
                parts["motion_change"] = r.w_motion
            if k + 1 < n and self.raw[k] != self.raw[k - 1] and self.raw[k] != self.raw[k + 1] and self.raw[k] != "static":
                parts["brief_motion"] = r.w_brief_motion
            p, q = self.samples[k - 1], self.samples[k]
            if p.face_checked and q.face_checked and (p.face_count > 0) != (q.face_count > 0):
                parts["face_" + ("appear" if q.face_count else "leave")] = r.w_face
            if any(lo < a <= hi for a, _ in self.speech.segs):
                parts["speech_start"] = r.w_speech
            elif any(lo < b <= hi for _, b in self.speech.segs):
                parts["speech_end"] = r.w_speech
            nov[k] = sum(parts.values())
            why[k] = {k2: round(float(v), 3) for k2, v in parts.items() if v > 0}
        return nov, why

    def boundaries(self) -> list[tuple[float, str]]:
        r, pad = self.r, self.r.speech_pad_s
        picks = []
        order = sorted(range(1, len(self.samples)), key=lambda k: (-self.novelty[k], k))
        for k in order:
            if self.novelty[k] < r.novelty_threshold:
                break
            lo, hi = self._cell(k)
            why = self.reasons[k]
            if "speech_start" in why:
                x = min(a for a, _ in self.speech.segs if lo < a <= hi) - pad
            elif "speech_end" in why:
                x = max(b for _, b in self.speech.segs if lo < b <= hi) + pad
            else:
                x = (lo + hi) / 2
            if self.speech.inside(x):         # never a boundary inside speech: nearest clean side
                e, l = self.speech.escape(x, -1, pad, self.t0, self.t1), self.speech.escape(x, +1, pad, self.t0, self.t1)
                x = e if x - e <= l - x else l
            if not (self.t0 < x < self.t1):
                continue
            if all(abs(x - y) >= r.peak_min_dist_s for y, _ in picks):
                top = max(why, key=lambda key: why[key]) if why else "novelty"
                picks.append((x, f"novelty {self.novelty[k]:.2f} ({top})"))
        return sorted((float(x), w) for x, w in picks)

    # -- features of a span ---------------------------------------------------------------------------------------
    def _idx(self, a, b):
        lo = int(np.searchsorted(self.T, a - 1e-9, side="left"))          # T is increasing: same set as a scan
        hi = int(np.searchsorted(self.T, b + 1e-9, side="right"))
        idx = list(range(lo, hi))
        if not idx and len(self.samples):
            idx = [int(np.argmin(np.abs(self.T - (a + b) / 2)))]
        return idx

    def features(self, a, b, f_in, f_out) -> dict:
        r = self.r
        idx = self._idx(a, b)
        S = [self.samples[k] for k in idx]
        checked = [s for s in S if s.face_checked]
        face_share = (sum(1 for s in checked if s.face_count > 0) / len(checked)) if checked else 0.0
        areas = [s.face_largest_area for s in checked if s.face_count > 0]
        onset_z = max((float(self.zo[k]) for k in idx), default=0.0)
        louds = [s.loudness_db for s in S if s.loudness_db is not None]
        jump = (max(louds) - self.loud_med) if (louds and self.loud_med is not None) else 0.0
        smooth = [self.ms[k] for k in idx]
        run, best = 0.0, 0.0
        for k in idx:
            lo, hi = self._cell(k)
            run = run + (min(hi, b) - max(lo, a)) if self.ms[k] == "pan_tilt" else 0.0
            best = max(best, run)
        inside = [f for f in self.evidence_frames if f_in <= f < f_out]
        changes = [k for k in idx if k and (self.ms[k] != self.ms[k - 1] or "brief_motion" in self.reasons[k])]
        return dict(
            voiced=self.speech.voiced(a, b), speech_start=self.speech.starts_in(a, b),
            face_share=face_share, face_max=max((s.face_count for s in checked), default=0),
            face_area=float(np.mean(areas)) if areas else 0.0, onset_z=onset_z, loud_jump=float(jump),
            sal=(max(s.salience for s in S) / self.sal_max) if (S and self.sal_max) else 0.0,
            stability=sum(1 for m in smooth if m in ("static", "pan_tilt")) / max(1, len(smooth)),
            static_share=sum(1 for m in smooth if m == "static") / max(1, len(smooth)),
            pan_run=best, comp_z_mean=float(np.mean([self.zc[k] for k in idx])) if idx else 0.0,
            comp_z_max=max((float(self.zc[k]) for k in idx), default=0.0), motion_events=len(changes),
            l2_inside=inside, idx=idx)

    def _sem_words(self, attr):
        return [x for x in (getattr(self.sem, attr) or [])] if self.sem else []

    def kind(self, a, b, F) -> tuple[str, str]:
        r = self.r
        audio_peak = F["onset_z"] >= r.onset_peak_z
        l2 = bool(F["l2_inside"])
        if F["voiced"] >= r.speech_share:
            return "speech", f"voiced share {F['voiced']:.2f} >= {r.speech_share}"
        # L2 lists are shot-level: they name a kind only with LOCAL corroboration inside the span
        vocal = F["voiced"] > 0 or F["speech_start"]
        if l2 and self._sem_words("interactions") and F["face_max"] >= 2 and (audio_peak or vocal):
            return "interaction", "L2 interaction (evidence frame inside) + >= 2 faces + sound"
        if F["face_share"] >= r.face_share and audio_peak:
            if F["face_max"] >= 2:
                return "interaction", f"{F['face_max']} faces + audio transient"
            return "reaction", "faces + audio transient"
        if l2 and self._sem_words("emotional_reactions") and F["face_share"] > 0 and (audio_peak or vocal):
            return "reaction", "L2 emotional reaction (evidence frame inside) + face + sound"
        if F["speech_start"] and audio_peak:
            return "reaction", "short vocal burst (speech start + audio transient)"
        if l2 and self._sem_words("gestures") and F["face_share"] >= r.face_share:
            return "gesture", "L2 gesture (evidence frame inside) + people visible"
        if F["pan_run"] >= r.camera_move_s:
            beat = self.sem.emotional_beat if self.sem else None
            if F["face_share"] == 0 and (beat in r.scenic_beats.split(",") or self._wide()):
                return "scenic_reveal", f"steady pan/tilt {F['pan_run']:.1f}s, no faces, beat={beat}"
            return "camera_move", f"steady pan/tilt {F['pan_run']:.1f}s"
        if F["static_share"] >= r.action_static_share and F["comp_z_mean"] >= r.action_comp_z:
            return "action", f"static camera, composition z {F['comp_z_mean']:.2f}"
        if (F["static_share"] >= r.establishing_static_share and F["face_share"] == 0 and self._wide()
                and a - self.t0 <= r.establishing_within_s):
            return "establishing", "first static faceless wide span"
        return "other", "no rule matched"

    def _wide(self) -> bool:
        comp = (self.sem.composition or "").lower() if self.sem else ""
        return any(re.search(rf"\b{w}\b", comp) for w in self.r.wide_words.split(","))

    def families(self, F) -> list[str]:
        r, out = self.r, []
        if F["voiced"] >= 0.3 or F["speech_start"]:
            out.append("speech")
        if F["face_share"] >= r.face_share:
            out.append("faces")
        if F["onset_z"] >= r.onset_peak_z:
            out.append("audio")
        if F["l2_inside"] and self.sem is not None:
            out.append("l2")
        if F["motion_events"] or F["pan_run"] >= r.camera_move_s or F["comp_z_max"] >= r.onset_peak_z:
            out.append("visual")
        return out

    def score(self, a, b, F) -> float:
        r = self.r
        faces = F["face_share"] * (0.5 + 0.5 * min(1.0, F["face_area"] / r.face_area_full))
        audio = 0.5 * min(1.0, F["onset_z"] / (2 * r.onset_peak_z)) + 0.5 * min(1.0, max(0.0, F["loud_jump"]) / r.loud_full_db)
        nr = self.sem.narrative_relevance if (self.sem and self.sem.narrative_relevance is not None) else 0.5
        l2 = min(1.0, len(F["l2_inside"]) / 2) * (0.5 + 0.5 * nr)
        s = (r.s_salience * F["sal"] + r.s_faces * faces + r.s_speech * min(1.0, F["voiced"]) + r.s_audio * audio
             + r.s_l2 * l2 + r.s_stability * F["stability"])
        if not (r.target_min_s <= b - a <= r.target_max_s) and (b - a) < (self.t1 - self.t0) - 1e-6:
            s *= r.off_target_factor
        if F["onset_z"] >= r.onset_peak_z and a > self.t0 + 1e-6:
            k = max(F["idx"], key=lambda j: (self.zo[j], -j))
            if self._cell(k)[0] < a + r.lead_in_s:
                s *= r.lead_in_factor
        return float(min(1.0, max(0.0, s)))

    # -- candidates ---------------------------------------------------------------------------------------------------
    def segments(self, bounds) -> list[tuple[float, float]]:
        r = self.r
        edges = [self.t0] + [x for x, _ in bounds] + [self.t1]
        segs = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]
        while len(segs) > 1:
            short = [i for i, (a, b) in enumerate(segs) if b - a < r.min_segment_s]
            if not short:
                break
            i = min(short, key=lambda j: (segs[j][1] - segs[j][0], j))
            if i == 0:
                j = 1
            elif i == len(segs) - 1:
                j = i - 1
            else:
                j = min((i - 1, i + 1), key=lambda n: (self._dissim(segs[i], segs[n]), n))
            lo, hi = min(i, j), max(i, j)
            segs[lo:hi + 1] = [(segs[lo][0], segs[hi][1])]
        return segs

    def _dissim(self, s, t) -> float:
        fs, ft = self.features(*s, 0, 0), self.features(*t, 0, 0)
        return (abs(fs["voiced"] - ft["voiced"]) + abs(fs["face_share"] - ft["face_share"])
                + abs(fs["static_share"] - ft["static_share"]) + 0.2 * abs(fs["comp_z_mean"] - ft["comp_z_mean"]))

    def events(self, a, b) -> list[float]:
        r, ev = self.r, []
        ev += [s for s, _ in self.speech.segs if a <= s <= b]
        for k in range(1, len(self.samples)):
            if not (a <= self.T[k] <= b):
                continue
            lo, hi = self._cell(k)
            w = self.reasons[k]
            if self.zo[k] >= r.onset_peak_z or "brief_motion" in w or "face_appear" in w:
                ev.append((lo + hi) / 2)
        ev += [self.clock.time_of(f) for f in self.evidence_frames if a <= self.clock.time_of(f) <= b]
        return sorted(set(round(e, 3) for e in ev))

    def windows(self, a, b) -> list[tuple[float, float, str]]:
        r, W, out = self.r, self.r.window_s, []
        x = a
        while x + W <= b + 1e-9:
            out.append((x, x + W, "grid"))
            x += r.window_stride_s
        out.append((b - W, b, "grid"))
        for e in self.events(a, b):
            out.append((e - r.event_lead * W, e + (1 - r.event_lead) * W, "event"))
        for s, e in self.speech.segs:                       # a line of dialogue as its own window
            if a <= s < b and e - s + 2 * r.speech_pad_s <= r.max_len_s:
                lo, hi = s - r.speech_pad_s, e + r.speech_pad_s
                if hi - lo < W:
                    lo, hi = lo - (W - (hi - lo)) / 2, hi + (W - (hi - lo)) / 2
                out.append((lo, hi, "speech"))
        return out

    def raw_candidates(self, segs) -> list[tuple[float, float, str]]:
        r, out = self.r, []
        for i in range(len(segs)):
            for j in range(i, min(i + r.max_segments, len(segs))):
                a, b = segs[i][0], segs[j][1]
                if b - a > r.max_len_s:
                    if j == i:
                        out += self.windows(a, b)
                    break
                if b - a >= r.min_len_s:
                    out.append((a, b, "segments"))
        if not out:
            out += self.windows(self.t0, self.t1)
        W = r.window_s                                      # event-anchored windows everywhere (lead-in before it)
        out += [(e - r.event_lead * W, e + (1 - r.event_lead) * W, "event") for e in self.events(self.t0, self.t1)]
        return out

    # -- snapping -------------------------------------------------------------------------------------------------------
    def _motion_snap(self, x) -> float:
        if not len(self.T):
            return x
        k = int(np.searchsorted(self.T, x - 1e-9))
        k = min(k, len(self.T) - 1)
        if self.raw[k] == "static":
            return x
        best = None
        j0 = max(0, int(np.searchsorted(self.T, x - self.r.snap_s - 1e-9, side="left")))   # options of cell j lie in
        j1 = min(len(self.T), int(np.searchsorted(self.T, x + self.r.snap_s + 1e-9, side="right")) + 1)  # [T[j-1], T[j]]
        for j in range(j0, j1):
            lo, hi = self._cell(j)
            opts = []
            if j and self.ms[j] != self.ms[j - 1]:
                opts.append((lo + hi) / 2)
            if self.raw[j] == "static":
                opts.append(hi if hi < self.t1 else (lo + hi) / 2)
            for p in opts:
                d = abs(p - x)
                if d <= self.r.snap_s and (best is None or (d, p) < best):
                    best = (d, p)
        return best[1] if best else x

    def snap(self, a, b) -> Optional[tuple[int, int]]:
        r, sp, lo, hi = self.r, self.speech, self.t0, self.t1
        pad, mn, mx = r.speech_pad_s, r.min_len_s, r.max_len_s - r.length_margin_s
        a, b = max(lo, self._motion_snap(a)), min(hi, self._motion_snap(b))
        for din, dout in ((-1, +1), (+1, +1), (-1, -1), (+1, -1)):
            x, y = sp.escape(a, din, pad, lo, hi), sp.escape(b, dout, pad, lo, hi)
            if y - x < mn:                                    # too short: grow out, then in
                y = sp.escape(min(hi, x + mn), +1, pad, lo, hi)
                if y - x < mn:
                    x = sp.escape(max(lo, y - mn), -1, pad, lo, hi)
            if mn <= y - x <= mx:
                f = self._frames(x, y)
                if f is not None:
                    return f
        return None

    def _frames(self, x, y) -> Optional[tuple[int, int]]:
        c, sh = self.clock, self.shot
        fi = max(sh.src_in, min(sh.src_out - 1, int(math.floor(c.frame_of(x) + 1e-6))))
        fo = max(fi + 1, min(sh.src_out, int(math.ceil(c.frame_of(y) - 1e-6))))
        tol = c.frame_s + 1e-6
        ti, to = c.time_of(fi), c.time_of(fo)
        if (fi > sh.src_in and self.speech.inside(ti, tol)) or (fo < sh.src_out and self.speech.inside(to, tol)):
            return None
        if not (self.r.min_len_s - 1e-6 <= to - ti <= self.r.max_len_s + 1e-6):
            return None
        return fi, fo


class _ShotV2(_Shot):
    """moments@2 rules on top of @1 (see MomentRecipe2)."""

    def _trailing(self, k, window):
        """Index of the latest sample at least `window` real seconds before sample k (or 0)."""
        j = int(np.searchsorted(self.T, self.T[k] - window + 1e-9, side="right")) - 1
        return max(0, min(j, k))

    def _prep_v2(self):
        if hasattr(self, "V"):
            return
        r, n = self.r, len(self.samples)
        lvl = np.cumsum([s.luma_delta for s in self.samples]) if n else np.zeros(0)
        shift = np.array([abs(lvl[k] - lvl[self._trailing(k, r.luma_window_s)]) for k in range(n)])
        csum = np.concatenate([[0.0], np.cumsum([s.comp_change for s in self.samples])])
        sus = np.array([csum[k + 1] - csum[self._trailing(k, r.comp_window_s) + 1] for k in range(n)])
        self.z_luma = _robust_z(shift, r.luma_floor, r.z_cap)
        self.z_sus = _robust_z(sus, r.comp_sum_floor, r.z_cap)
        self.V = np.maximum(self.z_luma, self.z_sus) if n else np.zeros(0)
        self.z_sal = _robust_z([s.salience for s in self.samples], r.sal_floor, r.z_cap)
        close = []
        for k in range(n):
            q = self.samples[k]
            j = self._trailing(k, r.face_close_window_s)
            prev = [self.samples[i].face_largest_area if self.samples[i].face_count else 0.0 for i in range(j, k)]
            close.append(bool(q.face_checked and q.face_count and q.face_largest_area >= r.face_close_area
                              and prev and q.face_largest_area - min(prev) >= r.face_close_jump))
        self.face_close = close
        self.interest = np.maximum.reduce([self.V, self.zo, self.z_sal]) if n else np.zeros(0)

    def _novelty(self):
        self._prep_v2()
        nov, why = super()._novelty()
        r = self.r
        for k in range(1, len(self.samples)):
            rise = max(0.0, float(self.V[k] - self.V[k - 1]))
            if rise > 0:
                nov[k] += r.w_visual * rise
                why[k]["visual"] = round(r.w_visual * rise, 3)
            if self.face_close[k] and not self.face_close[k - 1]:
                nov[k] += r.w_face_close
                why[k]["face_close"] = r.w_face_close
        return nov, why

    def _dialogue(self, a, b, F) -> float:
        """Voiced share of TRUSTED segments that look like nearby human dialogue (faces present, or louder than the
        shot median while voiced, with a language decision); otherwise the voice is ambient (soundtrack, PA)."""
        if self.speech.language is None:
            return 0.0
        v = sum(_overlap(a, b, s, e) for s, e in self.speech.segs) / max(1e-9, b - a)
        if v <= 0:
            return 0.0
        if F["face_share"] >= self.r.dialogue_face_share:
            return min(1.0, v)
        louds = [self.samples[k].loudness_db for k in F["idx"] if self.samples[k].loudness_db is not None
                 and self.speech.inside(self.T[k], 0.0)]
        if louds and self.loud_med is not None and float(np.mean(louds)) > self.loud_med:
            return min(1.0, v)
        return 0.0

    def features(self, a, b, f_in, f_out) -> dict:
        F = super().features(a, b, f_in, f_out)
        idx = F["idx"]
        F["vis_max"] = max((float(self.V[k]) for k in idx), default=0.0)
        F["luma_z"] = max((float(self.z_luma[k]) for k in idx), default=0.0)
        F["sal_z"] = max((float(self.z_sal[k]) for k in idx), default=0.0)
        F["face_close"] = any(self.face_close[k] for k in idx)
        F["ambient_voice"] = F["voiced"]
        F["voiced"] = self._dialogue(a, b, F)
        F["speech_start"] = F["speech_start"] and F["voiced"] > 0
        return F

    def kind(self, a, b, F) -> tuple[str, str]:
        r = self.r
        if F["voiced"] >= r.speech_share:
            return "speech", f"dialogue share {F['voiced']:.2f} >= {r.speech_share} (faces or above-median voice)"
        if F["face_close"] and F["onset_z"] >= r.reaction_onset_z:
            return "reaction", "face comes close to the camera + audio onset"
        k, rule = super().kind(a, b, F)
        if k not in ("other", "camera_move", "action", "establishing"):
            return k, rule
        if F["vis_max"] >= r.visual_event_z and F["face_share"] < r.face_share:
            what = "brightness shift" if F["luma_z"] >= F["vis_max"] - 1e-9 else "sustained composition change"
            if F["face_max"] > 0 and F["static_share"] >= r.action_static_share:
                return "action", f"visual event: {what} z {F['vis_max']:.2f}, people in a static frame (set piece)"
            return "scenic_reveal", f"visual event: {what} z {F['vis_max']:.2f}, few faces"
        if F["ambient_voice"] >= r.speech_share and k == "other":
            return "other", "ambient voice/soundtrack (not nearby dialogue)"
        return k, rule

    def families(self, F) -> list[str]:
        r, out = self.r, []
        if F["voiced"] >= 0.3 or F["speech_start"]:
            out.append("speech")
        if F["face_share"] >= r.face_share or F["face_close"]:
            out.append("faces")
        if F["onset_z"] >= r.onset_peak_z:
            out.append("audio")
        if F["l2_inside"] and self.sem is not None:
            out.append("l2")
        if F["vis_max"] >= r.visual_event_z or F["sal_z"] >= r.onset_peak_z:
            out.append("scene")
        if F["motion_events"] or F["pan_run"] >= r.camera_move_s:
            out.append("camera")
        return out

    def score(self, a, b, F) -> float:
        base = super().score(a, b, F)
        return float(min(1.0, base + self.r.s_visual * min(1.0, F["vis_max"] / (2 * self.r.visual_event_z))))

    def events(self, a, b) -> list[float]:
        ev = super().events(a, b)
        r = self.r
        for k in range(1, len(self.samples)):
            if not (a <= self.T[k] <= b):
                continue
            up = self.V[k] >= r.visual_event_z and self.V[k - 1] < r.visual_event_z
            if up or (self.face_close[k] and not self.face_close[k - 1]) or (
                    self.z_sal[k] >= r.onset_peak_z and self.z_sal[k] >= self.z_sal[k - 1]
                    and (k + 1 >= len(self.samples) or self.z_sal[k] >= self.z_sal[k + 1])):
                lo, hi = self._cell(k)
                ev.append(round((lo + hi) / 2, 3))
        return sorted(set(ev))

    def raw_candidates(self, segs) -> list[tuple[float, float, str]]:
        out = super().raw_candidates(segs)
        if self.r.whole_shot_grid:
            out += [w for w in self.windows(self.t0, self.t1) if w[2] == "grid"]
        return out

    def coverage_bins(self) -> list[tuple[float, float]]:
        """Consecutive coverage_bin_s stretches whose interest (max of visual novelty, audio onset z, salience z) is
        in the shot's top tertile, most interesting first. Long shots only."""
        r = self.r
        if self.t1 - self.t0 < r.coverage_min_shot_s or not len(self.samples):
            return []
        edges = list(np.arange(self.t0, self.t1, r.coverage_bin_s)) + [self.t1]
        if len(edges) > 2 and edges[-1] - edges[-2] < r.coverage_bin_s / 2:
            edges.pop(-2)
        bins = []
        for lo, hi in zip(edges, edges[1:]):
            vals = [float(self.interest[k]) for k in range(len(self.samples)) if lo <= self.T[k] < hi]
            bins.append((max(vals) if vals else 0.0, float(lo), float(hi)))
        q = float(np.quantile([b[0] for b in bins], r.coverage_quantile))
        top = [b for b in bins if b[0] >= q and b[0] > 0]
        return [(lo, hi) for _, lo, hi in sorted(top, key=lambda b: (-b[0], b[1]))]


class _ShotV3(_ShotV2):
    """moments@3 rules on top of @2 (see MomentRecipe3)."""

    def _dialogue(self, a, b, F) -> float:
        if self.speech.language is None:
            return 0.0
        spans = self.speech.segs + [(s, e) for s, e, _ in self.speech.long]
        v = sum(_overlap(a, b, s, e) for s, e in spans) / max(1e-9, b - a)
        if v <= 0:
            return 0.0
        if F["face_share"] >= self.r.dialogue_face_share:
            return min(1.0, v)
        louds = [self.samples[k].loudness_db for k in F["idx"] if self.samples[k].loudness_db is not None
                 and any(s < self.T[k] < e for s, e in spans)]
        if louds and self.loud_med is not None and float(np.mean(louds)) > self.loud_med:
            return min(1.0, v)
        return 0.0

    def _frames(self, x, y) -> Optional[tuple[int, int]]:
        """Frame-exact: in rounds down unless that lands inside trusted speech (then up); out rounds up unless that
        lands inside trusted speech (then down). Never even a fraction of a frame inside a trusted segment."""
        c, sh, sp, eps = self.clock, self.shot, self.speech, 1e-6
        bad = lambda f: sp.inside(c.time_of(f), eps)
        fi = max(sh.src_in, min(sh.src_out - 1, int(math.floor(c.frame_of(x) + 1e-6))))
        if fi > sh.src_in and bad(fi):
            fi += 1
            if fi >= sh.src_out or bad(fi):
                return None
        fo = max(fi + 1, min(sh.src_out, int(math.ceil(c.frame_of(y) - 1e-6))))
        if fo < sh.src_out and bad(fo):
            fo -= 1
            if fo <= fi or bad(fo):
                return None
        ti, to = c.time_of(fi), c.time_of(fo)
        if not (self.r.min_len_s - 1e-6 <= to - ti <= self.r.max_len_s + 1e-6):
            return None
        return fi, fo


def _shot_class(recipe):
    if isinstance(recipe, MomentRecipe3):
        return _ShotV3
    return _ShotV2 if isinstance(recipe, MomentRecipe2) else _Shot


# --- selection ------------------------------------------------------------------------------------------------------
def _clash(c: Candidate, kept, recipe) -> bool:
    for k in kept:
        iou = _iou(c, k)
        if iou >= recipe.cross_kind_max_iou or (k.kind == c.kind and (iou >= recipe.nms_iou
                                                                      or _contain(c, k) >= recipe.nms_containment)) \
                or ("other" in (c.kind, k.kind) and _contain(c, k) >= recipe.other_overlap_max):
            return True
    return False


def _in_bin(c: Candidate, lo, hi, recipe) -> bool:
    return _overlap(c.t_in, c.t_out, lo, hi) >= getattr(recipe, "coverage_min_overlap", 0.6) * (c.t_out - c.t_in)


def select_candidates(cands: list[Candidate], shot_seconds: float, recipe: MomentRecipe = RECIPE,
                      coverage: Optional[list] = None) -> list[Candidate]:
    """NMS (same kind), near-duplicate removal (any kind), density cap, score floor (the best always survives).
    `coverage` (moments@2): (lo, hi) stretches that must get a moment: for each, unless a kept moment already lies
    mostly inside it, the best non-clashing candidate mostly inside it is kept first, exempt from the floor (but
    inside the density cap). Overlaps between the survivors are recorded on each (`overlaps`). Time order."""
    order = sorted(cands, key=lambda c: (-round(c.score, 6), -round(c.confidence, 6), c.f_in, c.f_out, c.kind))
    cap = max(1, round(shot_seconds / recipe.density_s))
    kept: list[Candidate] = []
    forced: list[Candidate] = []
    for lo, hi in (coverage or []):
        if len(forced) >= cap:
            break
        if any(_in_bin(k, lo, hi, recipe) for k in forced):
            continue
        pick = next((c for c in order if _in_bin(c, lo, hi, recipe) and not _clash(c, forced, recipe)), None)
        if pick is not None:
            forced.append(pick)
    seen = {(c.f_in, c.f_out) for c in forced}
    for c in order:
        if (c.f_in, c.f_out) in seen or _clash(c, forced + kept, recipe):
            continue
        kept.append(c)
        seen.add((c.f_in, c.f_out))
    kept = kept[:max(0, cap - len(forced))]
    if forced:
        kept = [c for c in kept if c.score >= recipe.floor_score]
    else:
        kept = kept[:1] + [c for c in kept[1:] if c.score >= recipe.floor_score]
    for c in forced:
        c.rule += " [coverage]"
    kept = forced + kept
    for c in kept:
        c.overlaps = [(k.f_in, k.f_out, k.kind, round(_iou(c, k), 3)) for k in kept
                      if k is not c and _overlap(c.t_in, c.t_out, k.t_in, k.t_out) > 0]
    return sorted(kept, key=lambda c: (c.f_in, c.f_out))


# --- public API -----------------------------------------------------------------------------------------------------
def boundaries(shot, sig, speech, recipe: MomentRecipe = RECIPE) -> list[float]:
    """Detected (speech-safe) boundary times in real seconds from the asset start."""
    return [x for x, _ in _shot_class(recipe)(shot, sig, speech, None, None, recipe).boundaries()]


def _description(S: _Shot, F) -> tuple[Optional[str], str]:
    sem = S.sem
    if sem is not None and sem.description:
        if F["l2_inside"]:
            parts = [sem.description.strip()]
            for name in ("actions", "expressions", "gestures", "interactions", "emotional_reactions"):
                items = getattr(sem, name) or []
                if items:
                    parts.append(f"{name.replace('_', ' ')}: {', '.join(items)}")
            return " | ".join(parts)[:400], "l2_evidence"
        return sem.description.strip()[:400], "inherited_from_shot"
    bits = []
    if F["voiced"] > 0:
        bits.append(f"speech {F['voiced']:.0%}")
    if F["face_max"]:
        bits.append(f"up to {F['face_max']} face(s)")
    if F["onset_z"] >= S.r.onset_peak_z:
        bits.append("audio transient")
    bits.append(f"camera {'static' if F['static_share'] >= 0.5 else 'moving'}")
    return ("measured: " + ", ".join(bits))[:400], "rules"


def _evidence(S: _Shot, c: Candidate, bounds: dict, ids: dict) -> list[Evidence]:
    clock, F, out = S.clock, c.feats, []
    t = lambda f: max(0.0, round(clock.time_of(f), 3))
    for ref, f, x in (("boundary_in", c.f_in, c.t_in), ("boundary_out", c.f_out, c.t_out)):
        why = next((w for bx, w in bounds.items() if abs(bx - x) <= S.r.snap_s), None)
        if why is None:
            why = "shot edge" if f in (S.shot.src_in, S.shot.src_out) else f"{c.origin} window edge"
        out.append(Evidence(frame=f, t=t(f), ref=ref, note=why))
    out.append(Evidence(frame=c.f_in, t=t(c.f_in), ref="kind", note=f"{c.kind}: {c.rule}"))
    out.append(Evidence(frame=c.f_in, t=t(c.f_in), ref="confidence",
                        note=f"{c.confidence:.2f} from signals [{', '.join(c.families) or 'none'}]"))
    if c.origin == "short_shot":
        out.append(Evidence(frame=c.f_in, t=t(c.f_in), ref="short_shot",
                            note=f"shot shorter than {S.r.min_len_s}s: whole shot kept, confidence capped at "
                                 f"{S.r.short_shot_confidence}"))
    idx = F["idx"]
    if F["voiced"] > 0 or F["speech_start"]:
        s0 = next((a for a, _ in S.speech.segs if c.t_in <= a <= c.t_out), c.t_in)
        f = int(min(max(round(clock.frame_of(s0)), c.f_in), c.f_out - 1))
        out.append(Evidence(frame=f, t=t(f), ref="speech", note=f"voiced share {F['voiced']:.2f}"))
    if F["face_max"]:
        k = max(idx, key=lambda j: (S.samples[j].face_count, S.samples[j].face_largest_area, -j))
        out.append(Evidence(frame=S.samples[k].frame, t=t(S.samples[k].frame), ref="faces",
                            note=f"max {F['face_max']} face(s), present in {F['face_share']:.0%} of samples"))
    if F["onset_z"] > 0:
        k = max(idx, key=lambda j: (S.zo[j], -j))
        out.append(Evidence(frame=S.samples[k].frame, t=t(S.samples[k].frame), ref="audio",
                            note=f"onset z {F['onset_z']:.2f}, loudness +{F['loud_jump']:.1f} dB vs shot median"))
    if F["sal"] > 0:
        k = max(idx, key=lambda j: (S.samples[j].salience, -j))
        out.append(Evidence(frame=S.samples[k].frame, t=t(S.samples[k].frame), ref="salience",
                            note=f"salience {S.samples[k].salience:.2f} ({F['sal']:.2f} of shot max)"))
    for f in F["l2_inside"]:
        out.append(Evidence(frame=f, t=t(f), ref="l2_evidence", note="L2 evidence frame inside the span"))
    for a, b, cps in S.speech.untrusted:
        if _overlap(c.t_in, c.t_out, a, b) > 0:
            out.append(Evidence(frame=c.f_in, t=t(c.f_in), ref="speech_untrusted",
                                note=f"whisper segment {a:.2f}-{b:.2f}s ignored ({cps} chars/s)"))
    for a, b, cps in S.speech.long:
        if _overlap(c.t_in, c.t_out, a, b) > 0:
            cut = [x for x in (c.t_in, c.t_out) if a < x < b]
            out.append(Evidence(frame=c.f_in, t=t(c.f_in), ref="speech_long",
                                note=f"whisper segment {a:.2f}-{b:.2f}s longer than {S.r.max_len_s}s ({cps} chars/s)"
                                     + ("; cut inside it (unavoidable)" if cut else "")))
    for fi, fo, kind, iou in c.overlaps:
        out.append(Evidence(frame=max(fi, c.f_in), t=t(max(fi, c.f_in)), ref=ids.get((fi, fo)),
                            note=f"overlaps {kind} moment (IoU {iou:.2f})"))
    return out


def detect_moments(shot, sig, speech, semantic, salience=None, recipe: MomentRecipe = RECIPE, *,
                   input_hashes=(), created_at: Optional[datetime] = None) -> list[Moment]:
    """Pure: signals@2 + payloads -> moments of one shot (time order). `salience` is accepted for the interface; its
    per-sample scores already live in the signals. Deterministic: same inputs -> identical Moments."""
    S = _shot_class(recipe)(shot, sig, speech, semantic, salience, recipe)
    levels = _levels(recipe)
    length = S.t1 - S.t0
    bnds = S.boundaries() if length >= recipe.short_shot_s else []
    bound_why = {x: w for x, w in bnds}

    def build(a, b, fi, fo, origin):
        F = S.features(a, b, fi, fo)
        kind, rule = S.kind(a, b, F)
        fam = S.families(F)
        return Candidate(t_in=a, t_out=b, f_in=fi, f_out=fo, kind=kind, score=round(S.score(a, b, F), 4),
                         confidence=levels[min(len(fam), len(levels) - 1)], origin=origin, feats=F, families=fam,
                         rule=rule)

    v3 = isinstance(recipe, MomentRecipe3)
    if v3 and length < recipe.min_shot_s:
        return []                                         # sub-second: no moment at all (meaningless microclip)
    if length < recipe.short_shot_s or not len(S.samples):
        chosen = [build(S.t0, S.t1, shot.src_in, shot.src_out, "whole_shot")]
        if v3 and length < recipe.min_len_s:
            c = chosen[0]
            c.confidence = min(c.confidence, recipe.short_shot_confidence)
            c.origin = "short_shot"
    else:
        cands, seen = [], set()
        for a, b, origin in S.raw_candidates(S.segments(bnds)):
            f = S.snap(max(S.t0, a), min(S.t1, b))
            if f is None or f in seen:
                continue
            seen.add(f)
            cands.append(build(S.clock.time_of(f[0]), S.clock.time_of(f[1]), f[0], f[1], origin))
        if not cands:          # nothing valid (e.g. one unbroken speech segment longer than max_len_s)
            cands = [build(S.t0, S.t1, shot.src_in, shot.src_out, "whole_shot_fallback")]
        cov = S.coverage_bins() if isinstance(S, _ShotV2) else None
        chosen = select_candidates(cands, length, recipe, coverage=cov)

    when = created_at or datetime(1970, 1, 1, tzinfo=timezone.utc)
    run = ModelRun(provider="local", model="moments_rules", model_version=recipe.id, params=recipe_params(recipe),
                   input_hashes=[h for h in input_hashes if h], created_at=when)
    ids = {(c.f_in, c.f_out): make_moment_id(shot.asset_id, c.f_in, c.f_out, "rules") for c in chosen}
    out = []
    for c in chosen:
        desc, src = _description(S, c.feats)
        out.append(Moment(moment_id=ids[(c.f_in, c.f_out)], shot_id=shot.shot_id, asset_id=shot.asset_id,
                          src_in=c.f_in, src_out=c.f_out, rate=shot.rate, kind=c.kind, description=desc,
                          salience=round(c.score, 4), evidence=_evidence(S, c, bound_why, ids), source="rules",
                          provenance=run, recipe_version=recipe.id, confidence=round(c.confidence, 4),
                          description_source=src))
    return out


# --- job stage ------------------------------------------------------------------------------------------------------
def _payload(conn, shot_id, kind):
    a = db.get_analysis(conn, shot_id, kind)
    return a if (a is not None and a.status == "ok") else None


def _digest(a) -> Optional[str]:
    return inputs_hash(a.payload.model_dump(mode="json")) if a is not None else None


def _rules_digest(conn, shot_id) -> str:
    """Digest of the shot's stored `rules` moments (ids AND content: another recipe may produce the same spans)."""
    return inputs_hash([[r["moment_id"], r["data"]] for r in conn.execute(
        "SELECT moment_id, data FROM moments WHERE shot_id=? AND moment_id LIKE '%:rules' ORDER BY moment_id",
        (shot_id,))])


BUCKETS = (("<6s", 0, 6), ("6-20s", 6, 20), ("20-60s", 20, 60), (">=60s", 60, math.inf))


def run_moments(root, log=lambda m: None, recipe: MomentRecipe = RECIPE) -> dict:
    """signals (idempotent) then moments for every shot with signals. Job per shot keyed on (signals artifact digest,
    speech/semantic/salience payload digests, shot, recipe). A (re)run replaces that shot's `rules` moments only;
    owner/model moments are never touched. Returns counts + the report the CLI prints."""
    from travelstudio.analysis.signals import artifact_path, load_signals, run_signals
    sig_rep = run_signals(root, log)
    paths = ProjectPaths(Path(root))
    with exclusive_lock(paths.root / "catalog" / ".lock"):
        conn = db.connect(paths.db)
        try:
            runner = JobRunner(conn)
            runner.recover_interrupted()
            shots, missing, dropped, clocks, subsecond = [], 0, 0, {}, 0

            def drop(s, why):
                n = conn.execute("DELETE FROM moments WHERE shot_id=? AND moment_id LIKE '%:rules'",
                                 (s.shot_id,)).rowcount
                if n:
                    db.add_error(conn, STAGE, s.asset_id, None, f"{why} for {s.shot_id}: {n} rules moment(s) removed")
                return n

            for a in db.all_assets(conn):
                if a.status is not AssetStatus.OK or a.kind is not AssetKind.VIDEO:
                    continue
                for s in db.shots_for(conn, a.asset_id):
                    tech = _payload(conn, s.shot_id, "technical")
                    if tech is None:
                        dropped += drop(s, "no technical analysis") > 0
                        continue
                    art = artifact_path(paths, s.shot_id)
                    if not art.exists():
                        missing += 1
                        db.add_error(conn, STAGE, a.asset_id, None, f"no signals for {s.shot_id}")
                        dropped += drop(s, "no signals") > 0
                        continue
                    shots.append(s)
                    sig0 = load_signals(paths, s.shot_id)
                    clocks[s.shot_id] = _Clock(s, sig0)
                    if isinstance(recipe, MomentRecipe3) and clocks[s.shot_id].t1 - clocks[s.shot_id].t0 < recipe.min_shot_s:
                        subsecond += 1
                    sp, sem, sal = (_payload(conn, s.shot_id, k) for k in ("speech", "semantic", "salience"))
                    sig_digest = "signals:" + hashlib.sha256(art.read_bytes()).hexdigest()[:32]
                    hashes = [sig_digest] + [f"{k}:{d}" for k, d in (("speech", _digest(sp)), ("semantic", _digest(sem)),
                                                                   ("salience", _digest(sal))) if d]
                    h = inputs_hash(hashes, s.model_dump(mode="json"), recipe.model_dump(mode="json"))

                    # provenance created_at = input epoch: the latest created_at among the analyses it was derived
                    # from (technical / speech / semantic), so identical inputs give byte-identical rows
                    epoch = max(x.provenance.created_at for x in (tech, sp, sem) if x is not None)

                    def work(s=s, art=art, sp=sp, sem=sem, sal=sal, hashes=hashes, epoch=epoch):
                        sig = load_signals(paths, s.shot_id)
                        ms = detect_moments(s, sig, sp.payload if sp else None, sem.payload if sem else None,
                                            sal.payload if sal else None, recipe, input_hashes=hashes,
                                            created_at=epoch)
                        with db.tx(conn):
                            conn.execute("DELETE FROM moments WHERE shot_id=? AND moment_id LIKE '%:rules'", (s.shot_id,))
                            for m in ms:
                                db.put_moment(conn, m)
                        return {"moment_ids": [m.moment_id for m in ms], "digest": _rules_digest(conn, s.shot_id)}

                    o = runner.run(STAGE, s.shot_id, recipe.id, work, inputs_hash=h)
                    if o.status == "skipped" and (o.outputs or {}).get("digest") != _rules_digest(conn, s.shot_id):
                        conn.execute("DELETE FROM jobs WHERE stage=? AND job_key=? AND recipe_version=?",
                                     (STAGE, s.shot_id, recipe.id))
                        runner.skipped -= 1
                        o = runner.run(STAGE, s.shot_id, recipe.id, work, inputs_hash=h)
                    if o.status == "failed":
                        db.add_error(conn, STAGE, a.asset_id, None, (o.error or "failed").splitlines()[0])
                    log(f"moments {s.shot_id}: {o.status}")
            rep = {"executed": runner.executed, "skipped": runner.skipped, "failed": runner.failed,
                   "shots": len(shots), "missing_signals": missing, "dropped_stale": dropped,
                   "skipped_subsecond": subsecond, "signals": sig_rep}
            rep.update(summarize(conn, shots, clocks))
            return rep
        finally:
            conn.close()


def summarize(conn, shots, clocks: Optional[dict] = None) -> dict:
    """Counts per kind / shot-length bucket, mean moment length, share of >= 20 s shots with >= 2 moments. With
    `clocks` (shot_id -> _Clock) every length is REAL seconds (VFR slo-mo would otherwise read ~4x short)."""
    by_kind, by_len, lengths, long_total, long_multi = {}, {n: {"shots": 0, "moments": 0} for n, _, _ in BUCKETS}, [], 0, 0
    for s in shots:
        ms = [m for m in db.moments_for_shot(conn, s.shot_id) if m.source == "rules"]
        ck = (clocks or {}).get(s.shot_id)
        sec = (ck.t1 - ck.t0) if ck else float(s.seconds())
        name = next(n for n, lo, hi in BUCKETS if lo <= sec < hi)
        by_len[name]["shots"] += 1
        by_len[name]["moments"] += len(ms)
        if sec >= 20:
            long_total += 1
            long_multi += len(ms) >= 2
        for m in ms:
            by_kind[m.kind] = by_kind.get(m.kind, 0) + 1
            lengths.append((ck.time_of(m.src_out) - ck.time_of(m.src_in)) if ck
                           else float(Fraction(m.src_out - m.src_in) / m.rate))
    return {"moments": len(lengths), "by_kind": dict(sorted(by_kind.items())), "by_length": by_len,
            "mean_len_s": round(float(np.mean(lengths)), 2) if lengths else 0.0,
            "long_shots": long_total, "long_multi_pct": round(100.0 * long_multi / long_total, 1) if long_total else None}
