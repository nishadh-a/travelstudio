"""Versioned domain models (spec §4). Future modules must consume/produce these types."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime
from enum import Enum
from fractions import Fraction
from typing import Annotated, Any, Callable, Literal, Optional, Union

from pydantic import (BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, WithJsonSchema,
                      field_validator, model_validator)

from travelstudio.core.rational import fmt_rational, parse_offset_seconds, parse_rate, parse_seconds

SCHEMA_VERSIONS: dict[str, str] = {
    "StreamInfo": "1.0.0",
    "ColorInfo": "1.0.0",
    "TimeInfo": "1.0.0",
    "MediaAsset": "1.0.0",
    "ProxyRecord": "1.0.0",
    "ErrorEvent": "1.0.0",
    "Shot": "1.0.0",
    "ModelRun": "1.0.0",
    "Evidence": "1.0.0",
    "MotionSample": "1.0.0",
    "TechnicalPayload": "1.0.0",
    "FaceFrame": "1.0.0",
    "FacesPayload": "1.0.0",
    "SpeechSegment": "1.0.0",
    "SpeechPayload": "1.1.0",
    "SaliencePayload": "1.0.0",
    "SemanticPayload": "1.1.0",
    "PhotoAnalysis": "1.0.0",
    "PhotoSemanticPayload": "1.0.0",
    "Analysis": "1.3.0",
    "ShotRelationship": "1.0.0",
    "Moment": "1.1.0",
    # M3 T7 editorial contracts
    "FramingRecipe": "1.0.0",
    "CreativeRecipe": "1.0.0",
    "EditOverride": "1.0.0",
    "EditMarker": "1.0.0",
    "EditDecision": "1.0.0",
    "Timeline": "1.0.0",
    "ReviewDecision": "1.0.0",
    "RenderSegment": "1.0.0",
}

# (model name, from_version) -> function returning the row upgraded to the *next* version. Chains are applied in order.
MIGRATIONS: dict[tuple[str, str], Callable[[dict], dict]] = {}


def register_migration(model: str, from_version: str):
    def deco(fn):
        MIGRATIONS[(model, from_version)] = fn
        return fn
    return deco


def _to_rate(value):
    return parse_rate(value)


Rate = Annotated[
    Fraction,
    BeforeValidator(_to_rate),
    PlainSerializer(fmt_rational, return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^[0-9]+/[0-9]+$"}),
]
AssetId = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
# Exact non-negative seconds ("num/den"), e.g. real presentation time. Never a float.
Seconds = Annotated[
    Fraction,
    BeforeValidator(parse_seconds),
    PlainSerializer(fmt_rational, return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^[0-9]+/[0-9]+$"}),
]
# Exact SIGNED seconds ("-num/den" allowed), e.g. a stream offset.
OffsetSeconds = Annotated[
    Fraction,
    BeforeValidator(parse_offset_seconds),
    PlainSerializer(fmt_rational, return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^-?[0-9]+/[0-9]+$"}),
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    @model_validator(mode="before")
    @classmethod
    def _migrate(cls, data):
        if not isinstance(data, dict):
            return data
        name, seen = cls.__name__, set()
        expected = SCHEMA_VERSIONS.get(name)
        version = data.get("schema_version")
        while isinstance(version, str) and version != expected and (name, version) in MIGRATIONS:
            if version in seen:
                raise ValueError(f"{name}: migration loop at {version}")
            seen.add(version)
            data = MIGRATIONS[(name, version)](copy.deepcopy(data))
            if not isinstance(data, dict):
                raise ValueError(f"{name}: migration from {version} returned {type(data).__name__}")
            version = data.get("schema_version")
        return data

    @model_validator(mode="after")
    def _check_schema_version(self):
        # rows are upgraded by _migrate first; anything still mismatched is rejected
        expected = SCHEMA_VERSIONS[type(self).__name__]
        if self.schema_version != expected:
            raise ValueError(f"{type(self).__name__}: schema_version {self.schema_version!r} "
                             f"does not match supported version {expected!r}")
        return self


class Device(str, Enum):
    DJI_POCKET3 = "dji_pocket3"
    IPHONE = "iphone"
    CANON_R7 = "canon_r7"
    META_GLASSES = "meta_glasses"
    UNKNOWN = "unknown"


class AssetKind(str, Enum):
    VIDEO = "video"
    PHOTO = "photo"
    AUDIO = "audio"
    SIDECAR = "sidecar"
    ANIMATION = "animation"
    UNKNOWN = "unknown"


class AssetStatus(str, Enum):
    OK = "ok"
    EXCLUDED = "excluded"
    ERROR = "error"
    OFFLINE = "offline"


class StreamInfo(_Model):
    schema_version: str = SCHEMA_VERSIONS["StreamInfo"]
    index: int
    codec_type: str
    codec_name: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    pix_fmt: Optional[str] = None
    rate: Optional[Rate] = None
    avg_rate: Optional[Rate] = None
    frame_count: Optional[int] = None
    duration: Optional[float] = None  # informational probe value (seconds, float); editorial time uses frame_count + rate (exact)
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    color_primaries: Optional[str] = None
    color_transfer: Optional[str] = None
    color_space: Optional[str] = None
    color_range: Optional[str] = None
    rotation: int = 0
    dv_profile: Optional[int] = None
    attached_pic: bool = False


class ColorInfo(_Model):
    schema_version: str = SCHEMA_VERSIONS["ColorInfo"]
    classification: str
    primaries: Optional[str] = None
    transfer: Optional[str] = None
    matrix: Optional[str] = None
    range: Literal["full", "limited", "unknown"] = "unknown"
    bit_depth: int = 8
    hdr_format: Literal["sdr", "hlg", "pq", "dolby_vision_p8_hlg", "unknown"] = "unknown"
    log_profile: Literal["none", "dlog_m", "clog", "unknown"] = "unknown"
    confidence: float = Field(ge=0.0, le=1.0)
    method: str
    ambiguity_flags: list[str] = Field(default_factory=list)


class TimeInfo(_Model):
    schema_version: str = SCHEMA_VERSIONS["TimeInfo"]
    original_local: Optional[datetime] = None        # as the device recorded it (naive)
    original_tz: Optional[str] = None                # "+05:30" when the metadata states it
    original_source: str = "none"                    # metadata key or "dji_filename"
    raw: dict[str, str] = Field(default_factory=dict)  # every raw date field, verbatim
    sequence: Optional[int] = None
    clock_group: Optional[str] = None
    offset_seconds: Optional[int] = None
    offset_confidence: float = 0.0
    offset_method: Literal["none", "sequence_continuity_lower_bound", "cross_camera_match", "owner"] = "none"
    corrected_utc: Optional[datetime] = None
    applied: bool = False
    needs_owner_confirmation: bool = False
    notes: list[str] = Field(default_factory=list)

    @field_validator("original_local")
    @classmethod
    def _naive_local(cls, v):
        if v is not None and v.tzinfo is not None:
            raise ValueError("original_local must be naive (as recorded by the device)")
        return v

    @field_validator("corrected_utc")
    @classmethod
    def _aware_utc(cls, v):
        if v is not None and v.tzinfo is None:
            raise ValueError("corrected_utc must be timezone-aware")
        return v


class MediaAsset(_Model):
    schema_version: str = SCHEMA_VERSIONS["MediaAsset"]
    asset_id: AssetId
    paths: list[str]
    size: int
    kind: AssetKind
    format: str
    device: Device = Device.UNKNOWN
    streams: list[StreamInfo] = Field(default_factory=list)
    color: Optional[ColorInfo] = None
    rate: Optional[Rate] = None
    vfr: bool = False
    frame_count: Optional[int] = None
    duration: Optional[float] = None  # informational probe value (seconds, float); editorial time uses frame_count + rate (exact)
    width: Optional[int] = None
    height: Optional[int] = None
    display_width: Optional[int] = None
    display_height: Optional[int] = None
    rotation: int = 0
    time: TimeInfo = Field(default_factory=TimeInfo)
    status: AssetStatus = AssetStatus.OK
    status_reason: Optional[str] = None
    flags: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    sidecar_of: Optional[str] = None                 # primary asset_id, for sidecars
    sidecars: list[str] = Field(default_factory=list)  # sidecar asset_ids, for primaries


class ProxyRecord(_Model):
    schema_version: str = SCHEMA_VERSIONS["ProxyRecord"]
    asset_id: AssetId
    method: Literal["lrf_reuse", "generated"]
    source_asset_id: Optional[AssetId] = None        # the LRF sidecar, for lrf_reuse (path resolved at use time)
    path: Optional[str] = None                       # absolute path, for generated
    transform: Optional[str] = None                  # e.g. "hlg2sdr@1"
    checks: dict[str, Union[bool, int, float, str, None]] = Field(default_factory=dict)
    frame_count: Optional[int] = None
    recipe_version: str


class ErrorEvent(_Model):
    schema_version: str = SCHEMA_VERSIONS["ErrorEvent"]
    stage: str
    asset_id: Optional[str] = None
    path: Optional[str] = None
    message: str
    created_at: datetime


def make_shot_id(asset_id: str, src_in: int) -> str:
    return f"shot:{asset_id.split(':', 1)[1][:16]}:{src_in:06d}"


class Shot(_Model):
    schema_version: str = SCHEMA_VERSIONS["Shot"]
    shot_id: str = Field(pattern=r"^shot:[0-9a-f]{16}:[0-9]{6,}$")
    asset_id: AssetId
    index: int = Field(ge=0)
    src_in: int = Field(ge=0)          # first frame, inclusive (source frame index at `rate`; proxies share it)
    src_out: int                       # exclusive
    rate: Rate
    boundary_method: Literal["scdet", "pyscenedetect", "merged", "whole_clip"]
    recipe_version: str

    @model_validator(mode="after")
    def _bounds(self):
        if self.src_out <= self.src_in:
            raise ValueError("src_out must be > src_in")
        if self.shot_id != make_shot_id(self.asset_id, self.src_in):
            raise ValueError("shot_id must equal make_shot_id(asset_id, src_in)")
        return self

    def seconds(self) -> Fraction:
        return Fraction(self.src_out - self.src_in) / self.rate


Scalar = Union[str, int, float, bool, None]


class ModelRun(_Model):
    schema_version: str = SCHEMA_VERSIONS["ModelRun"]
    provider: str
    model: str
    model_version: Optional[str] = None
    prompt_id: Optional[str] = None
    prompt_version: Optional[str] = None
    params: dict[str, Scalar] = Field(default_factory=dict)
    input_hashes: list[str] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cache_hit: bool = False
    created_at: datetime


# NOTE: every `frame` / `*_frames` field in payloads and evidence is an ABSOLUTE source frame index from the asset
# start (proxies share it). Payload `kind` discriminators must never be dropped by exclude_defaults serialisation.
class Evidence(_Model):
    schema_version: str = SCHEMA_VERSIONS["Evidence"]
    frame: int = Field(ge=0)
    t: float = Field(ge=0)             # seconds from the asset start
    ref: Optional[str] = None
    note: Optional[str] = None


class MotionSample(_Model):
    schema_version: str = SCHEMA_VERSIONS["MotionSample"]
    frame: int = Field(ge=0)
    dx: float                          # median flow, px/frame at flow_long_edge
    dy: float
    mag: float                         # mean |flow|


class TechnicalPayload(_Model):
    schema_version: str = SCHEMA_VERSIONS["TechnicalPayload"]
    kind: Literal["technical"] = "technical"
    sample_frames: list[int]
    sharpness: Optional[float] = None
    exposure_mean: Optional[float] = None       # 8-bit luma of the SDR proxy
    clip_low_pct: Optional[float] = None
    clip_high_pct: Optional[float] = None
    noise: Optional[float] = None
    motion: list[MotionSample] = Field(default_factory=list)
    motion_mean: Optional[float] = None
    shake: Optional[float] = None               # 0..1 stabilisation-need score
    has_audio: bool
    loudness_lufs: Optional[float] = None
    rms_db: Optional[float] = None
    silence_pct: Optional[float] = None
    audio_envelope: list[Optional[float]] = Field(default_factory=list)   # dBFS per sample frame


class FaceFrame(_Model):
    schema_version: str = SCHEMA_VERSIONS["FaceFrame"]
    frame: int = Field(ge=0)
    checked: bool
    max_score: float = Field(default=0.0, ge=0, le=1)
    count: int = Field(default=0, ge=0)                              # faces with score >= low
    largest_area_pct: float = Field(default=0.0, ge=0, le=100)
    error: Optional[str] = None


class FacesPayload(_Model):
    schema_version: str = SCHEMA_VERSIONS["FacesPayload"]
    kind: Literal["faces"] = "faces"
    detector: str
    low: float
    high: float
    frames: list[FaceFrame]

    @model_validator(mode="after")
    def _thresholds(self):
        if not self.low < self.high:
            raise ValueError("low must be < high")
        idx = [f.frame for f in self.frames]
        if len(idx) != len(set(idx)):
            raise ValueError("frame indices must be unique")
        return self


class SpeechSegment(_Model):
    schema_version: str = SCHEMA_VERSIONS["SpeechSegment"]
    start: float                                # seconds from asset start
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float


class SpeechPayload(_Model):
    schema_version: str = SCHEMA_VERSIONS["SpeechPayload"]
    kind: Literal["speech"] = "speech"
    model: str
    # speech@2: `language` is the restricted decision (None = no speech; "unknown" = no confident en/hi/mr);
    # `language_prob` is the renormalised probability of that label (None unless a label was chosen).
    # `language_raw*` is the unrestricted whisper top language: evidence only, never a decision.
    language: Optional[Literal["en", "hi", "mr", "unknown"]] = None
    language_prob: Optional[float] = None
    language_raw: Optional[str] = None
    language_raw_prob: Optional[float] = None
    language_method: Optional[str] = None
    # `segments` always keeps the auto-pass timings (salience boosts frames inside them, so changing them would change
    # candidate_frames and every L2 cache key). Text from a language-forced re-transcription lives only here.
    segments: list[SpeechSegment] = Field(default_factory=list)
    forced_segments: list[SpeechSegment] = Field(default_factory=list)
    speech_ratio: float = Field(ge=0, le=1)


@register_migration("SpeechPayload", "1.0.0")
def _speech_1_0_to_1_1(d: dict) -> dict:
    """speech@1 stored only whisper's unrestricted top language, detected once per whole asset (not per shot), and the
    full distribution is gone. Old `language` moves to `language_raw`. The new `language` is a heuristic approximation
    of the restricted rule: kept only if the asset-level top language is in en/hi/mr with prob >= 0.6 (the renormalised
    prob could only be higher) and this shot's segments sum to >= 2.0 s. Anything else becomes "unknown" (never a
    guess). `language_prob` then carries that raw prob (a lower bound). Re-running `analyze` replaces these rows with
    true per-shot speech@2 results."""
    old, prob = d.get("language"), d.get("language_prob")
    voiced = sum(max(0.0, float(g.get("end", 0)) - float(g.get("start", 0))) for g in d.get("segments") or [])
    out = {**d, "schema_version": "1.1.0", "language_raw": old, "language_raw_prob": prob,
           "language_method": "migrated_from_speech@1"}
    if old is None:
        out.update(language=None, language_prob=None)
    elif old in ("en", "hi", "mr") and prob is not None and prob >= 0.6 and voiced >= 2.0:
        out.update(language=old, language_prob=prob)
    else:
        out.update(language="unknown", language_prob=None)
    return out


class SaliencePayload(_Model):
    schema_version: str = SCHEMA_VERSIONS["SaliencePayload"]
    kind: Literal["salience"] = "salience"
    candidate_frames: list[int]
    scores: list[float]
    action_reaction: bool
    l2_eligible: bool
    reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _aligned(self):
        if len(self.scores) != len(self.candidate_frames):
            raise ValueError("scores must align with candidate_frames")
        return self


EmotionalBeat = Literal["calm", "joyful", "excited", "tender", "awe", "curious", "reflective", "tired", "tense",
                        "neutral"]


class SemanticPayload(_Model):
    schema_version: str = SCHEMA_VERSIONS["SemanticPayload"]
    kind: Literal["semantic"] = "semantic"
    description: Optional[str] = None
    location_candidate: Optional[str] = None
    location_evidence: Optional[str] = None
    subjects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    expressions: list[str] = Field(default_factory=list)
    gestures: list[str] = Field(default_factory=list)
    interactions: list[str] = Field(default_factory=list)
    emotional_reactions: list[str] = Field(default_factory=list)
    expression_visibility: Optional[Literal["clear", "partial", "unknown", "no_faces"]] = None
    emotional_beat: Optional[EmotionalBeat] = None
    narrative_relevance: Optional[float] = Field(default=None, ge=0, le=1)
    composition: Optional[str] = None
    evidence_frames: list[int] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


@register_migration("SemanticPayload", "1.0.0")
def _semantic_1_0_to_1_1(d: dict) -> dict:     # semantic@2 fields; old rows simply never recorded them
    d.setdefault("gestures", [])
    d.setdefault("interactions", [])
    d.setdefault("emotional_reactions", [])
    d.setdefault("expression_visibility", None)
    return {**d, "schema_version": "1.1.0"}


def make_photo_pid(asset_id: str) -> str:
    """Photos have no shots. Their Analysis rows are keyed by this deterministic pseudo shot id (M3 T3b), which can
    never collide with a real `shot:` id; audit and ledger rows for photo uploads carry it too."""
    return f"photo:{asset_id.split(':', 1)[1][:16]}"


class PhotoAnalysis(_Model):
    """Local (no cloud) photo analysis, measured on the non-destructive 1024 px sRGB preview (M3 T3b, photo_local@1).
    Faces are presence/count/size only (YuNet), never identity. Composition values are normalised to the preview:
    x/y in 0..1 from the top-left. `horizon_tilt_deg` is the length-weighted median angle of near-horizontal lines
    (image coordinates, positive = the line rises to the right), None when no line was found. Group/cluster/best
    fields are assigned in a second pass over all photos (same-day pHash groups, Hamming <= 6)."""
    schema_version: str = SCHEMA_VERSIONS["PhotoAnalysis"]
    kind: Literal["photo"] = "photo"
    preview_sha256: str
    preview_source: Literal["jpg_from_raw", "preview_image", "sips", "pil"]
    preview_width: int = Field(ge=1)
    preview_height: int = Field(ge=1)
    sharpness: float
    exposure_mean: float
    clip_low_pct: float = Field(ge=0, le=100)
    clip_high_pct: float = Field(ge=0, le=100)
    noise: Optional[float] = None
    face_status: Literal["none", "present", "uncertain"]
    face_count: int = Field(ge=0)
    face_largest_area_pct: float = Field(ge=0, le=100)
    face_max_score: float = Field(ge=0, le=1)
    saliency_x: float = Field(ge=0, le=1)
    saliency_y: float = Field(ge=0, le=1)
    thirds_distance: float = Field(ge=0)
    subject_size: float = Field(ge=0, le=1)          # share of the frame covered by the salient region
    horizon_tilt_deg: Optional[float] = None
    phash: str = Field(pattern=r"^[0-9a-f]{16}$")
    quality: float = Field(ge=0, le=1)
    usable: bool
    unusable_reasons: list[str] = Field(default_factory=list)
    day: Optional[str] = None                        # YYYY-MM-DD at UTC+08:00 (trip local time), None = unplaced
    country: Optional[str] = None
    time_cluster: Optional[str] = None
    dup_group: str
    dup_group_size: int = Field(ge=1)
    best_in_group: bool
    live_photo: bool = False
    burst_count: Optional[int] = None


class PhotoSemanticPayload(_Model):
    """photo_semantic@1 (Gemini on one 512 px metadata-free re-encode of the preview). Same NEVER rules as semantic@2;
    expressions are dropped (and flagged) when the model says faces were not readable."""
    schema_version: str = SCHEMA_VERSIONS["PhotoSemanticPayload"]
    kind: Literal["photo_semantic"] = "photo_semantic"
    description: Optional[str] = None
    subjects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    expressions: list[str] = Field(default_factory=list)
    gestures: list[str] = Field(default_factory=list)
    interactions: list[str] = Field(default_factory=list)
    emotional_reactions: list[str] = Field(default_factory=list)
    expression_visibility: Optional[Literal["clear", "partial", "unknown", "no_faces"]] = None
    location_candidate: Optional[str] = None
    location_evidence: Optional[str] = None
    composition: Optional[str] = None
    quality_notes: Optional[str] = None
    emotional_beat: Optional[EmotionalBeat] = None
    narrative_relevance: Optional[float] = Field(default=None, ge=0, le=1)
    evidence_frames: list[int] = Field(default_factory=list)      # always [0]: the single image sent
    flags: list[str] = Field(default_factory=list)


AnalysisPayload = Annotated[Union[TechnicalPayload, FacesPayload, SpeechPayload, SaliencePayload, SemanticPayload,
                                  PhotoAnalysis, PhotoSemanticPayload],
                            Field(discriminator="kind")]   # not to be confused with inference.types.Payload (uploads)
_LEVEL = {"technical": "L0", "faces": "L1", "speech": "L1", "salience": "L1", "semantic": "L2", "photo": "L1",
          "photo_semantic": "L2"}


class Analysis(_Model):
    schema_version: str = SCHEMA_VERSIONS["Analysis"]
    analysis_id: str
    shot_id: str
    asset_id: AssetId
    level: Literal["L0", "L1", "L2"]
    kind: Literal["technical", "faces", "speech", "salience", "semantic", "photo", "photo_semantic"]
    status: Literal["ok", "blocked_privacy", "blocked_budget", "unavailable", "error"] = "ok"
    payload: Optional[AnalysisPayload] = None
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    provenance: ModelRun
    reason: Optional[str] = None
    recipe_version: str

    @model_validator(mode="after")
    def _consistent(self):
        if _LEVEL[self.kind] != self.level:
            raise ValueError(f"kind {self.kind} belongs to level {_LEVEL[self.kind]}, not {self.level}")
        if self.payload is not None and self.payload.kind != self.kind:
            raise ValueError(f"payload kind {self.payload.kind} != analysis kind {self.kind}")
        if self.status == "ok" and self.payload is None:
            raise ValueError("status ok requires a payload")
        if self.status != "ok" and self.payload is not None:
            raise ValueError("non-ok status must not carry a payload")
        if (self.status.startswith("blocked_") or self.status == "error") and not self.reason:
            raise ValueError(f"status {self.status} requires a reason")
        return self


@register_migration("Analysis", "1.0.0")
def _analysis_1_0_to_1_1(d: dict) -> dict:     # digest changed only via the nested SemanticPayload (own hook)
    return {**d, "schema_version": "1.1.0"}


@register_migration("Analysis", "1.1.0")
def _analysis_1_1_to_1_2(d: dict) -> dict:     # digest changed only via the nested SpeechPayload (own hook)
    return {**d, "schema_version": "1.2.0"}


@register_migration("Analysis", "1.2.0")
def _analysis_1_2_to_1_3(d: dict) -> dict:     # additive: two photo kinds (M3 T3b); existing rows are unchanged
    return {**d, "schema_version": "1.3.0"}


def make_moment_id(asset_id: str, src_in: int, src_out: int, source: str) -> str:
    return f"moment:{asset_id.split(':', 1)[1][:16]}:{src_in:06d}:{src_out:06d}:{source}"


class Moment(_Model):
    """Editorial unit inside (or spanning cuts within) a shot; shots stay the technical unit. Frame indices are
    absolute source frames at `rate`, like Shot."""
    schema_version: str = SCHEMA_VERSIONS["Moment"]
    moment_id: str = Field(pattern=r"^moment:[0-9a-f]{16}:[0-9]{6,}:[0-9]{6,}:(rules|model|owner)$")
    shot_id: str = Field(pattern=r"^shot:[0-9a-f]{16}:[0-9]{6,}$")      # first parent shot
    end_shot_id: Optional[str] = Field(default=None, pattern=r"^shot:[0-9a-f]{16}:[0-9]{6,}$")  # last shot if spans_cut
    asset_id: AssetId
    src_in: int = Field(ge=0)          # inclusive
    src_out: int                       # exclusive; must lie inside the parent shot(s) (checked by the catalog)
    rate: Rate
    kind: Literal["reaction", "gesture", "camera_move", "scenic_reveal", "interaction", "speech", "action",
                  "establishing", "other"]
    description: Optional[str] = Field(default=None, max_length=400)
    salience: float = Field(ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list)
    source: Literal["rules", "model", "owner"]
    provenance: ModelRun
    recipe_version: str
    parent_relation: Literal["within", "spans_cut"] = "within"
    # 1.1.0 (M3 T5, additive): how sure the detector is (agreement of independent signals, 0..1) and where the
    # description comes from. `inherited_from_shot` = the shot-level L2 text, NOT a moment-specific fact.
    confidence: float = Field(default=0.0, ge=0, le=1)
    description_source: Literal["l2_evidence", "inherited_from_shot", "rules"] = "rules"

    @model_validator(mode="after")
    def _bounds(self):
        if self.src_out <= self.src_in:
            raise ValueError("src_out must be > src_in")
        if self.moment_id != make_moment_id(self.asset_id, self.src_in, self.src_out, self.source):
            raise ValueError("moment_id must equal make_moment_id(asset_id, src_in, src_out, source)")
        if self.parent_relation == "spans_cut":
            if self.end_shot_id is None or self.end_shot_id == self.shot_id:
                raise ValueError("spans_cut requires end_shot_id different from shot_id")
        elif self.end_shot_id is not None:
            raise ValueError("within moments must not set end_shot_id")
        return self


@register_migration("Moment", "1.0.0")
def _moment_1_0_to_1_1(d: dict) -> dict:
    """M2 rows recorded no confidence (-> 0.0, i.e. unknown) and no description provenance: a description they carry
    is treated as shot-level (never presented as moment-specific fact), otherwise there is none ("rules")."""
    d.setdefault("confidence", 0.0)
    d.setdefault("description_source", "inherited_from_shot" if d.get("description") else "rules")
    return {**d, "schema_version": "1.1.0"}


class ShotRelationship(_Model):
    schema_version: str = SCHEMA_VERSIONS["ShotRelationship"]
    a: str
    b: str
    kind: Literal["visual_similarity", "motion_compat", "subject_continuity", "chrono_continuity",
                  "emotional_progression", "transition_suitability"]
    score: float = Field(ge=0, le=1)
    directional: bool
    evidence: dict[str, Scalar] = Field(default_factory=dict)
    method: str
    version: str


# ============================================================================================================
# M3 T7 — editorial contracts. SQLite is canonical (spec §9.2): every row below is a pure, deterministic record;
# OTIO / FCPXML / Resolve / FFmpeg renders are functions of these rows plus versioned recipes.
# Edit decisions reference ORIGINAL media by asset_id (hash) only; proxies and file paths never appear in them.
# ============================================================================================================
def canonical_json(model: BaseModel) -> str:
    """Deterministic serialisation for editorial rows (A3): same content => byte-identical text."""
    return json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
                          .encode()).hexdigest()


# A string that looks like a filesystem path or a media/interchange file name. Ratios ("2/3", "30000/1001"),
# "dissolve:12", "profile: x", "tea /coffee" and "7:30 /night" are not paths.
_PATH_RE = re.compile(
    r"(?:^|[\s(\[{\"'=,;:])/[^\s/]+/"                      # absolute path /a/... (also after "see:")
    r"|(?:^|[\s(\[{\"'=,;:])(?:~|\.{1,2})[/\\]"            # ~/  ./  ../
    r"|\b[A-Za-z]:[/\\]|\\\\|\bfile:/"                      # C:\ or C:/  \\server  file:/
    r"|(?:proxies|previews|render_cache|thumbnails)[/\\]"    # project media dirs (either separator)
    r"|(?:projects|TravelStudio)[/\\]"                      # project-relative roots
    r"|\.(?:mp4|mov|m4v|mkv|avi|mts|lrf|insv|jpe?g|png|heic|heif|dng|cr2|cr3|tiff?|gif|wav|m4a|mp3|aac|flac"
    r"|otio|fcpxml|drp|lut|cube)\b",
    re.IGNORECASE)
_ASSET_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def path_like_fields(data, prefix: str = "") -> list[str]:
    """Dotted names of every string value in `data` (a dumped model) that looks like a path or file name."""
    found: list[str] = []
    if isinstance(data, dict):
        for k in sorted(data):
            found += path_like_fields(data[k], f"{prefix}{k}.")
    elif isinstance(data, list):
        for i, v in enumerate(data):
            found += path_like_fields(v, f"{prefix}{i}.")
    elif isinstance(data, str) and _PATH_RE.search(data):
        found.append(prefix.rstrip("."))
    return found


def non_hash_asset_refs(data, prefix: str = "") -> list[str]:
    """Dotted names of `asset_id` / `*_asset_id` / `asset_ids` values that are not sha256 asset ids."""
    found: list[str] = []
    if isinstance(data, dict):
        for k in sorted(data):
            v = data[k]
            if k == "asset_id" or k.endswith("_asset_id"):
                if v is not None and not (isinstance(v, str) and _ASSET_ID_RE.match(v)):
                    found.append(f"{prefix}{k}")
            elif k == "asset_ids" or k.endswith("_asset_ids"):
                if not isinstance(v, list) or any(not (isinstance(x, str) and _ASSET_ID_RE.match(x)) for x in v):
                    found.append(f"{prefix}{k}")
            else:
                found += non_hash_asset_refs(v, f"{prefix}{k}.")
    elif isinstance(data, list):
        for i, v in enumerate(data):
            found += non_hash_asset_refs(v, f"{prefix}{i}.")
    return found


def _reject_paths(model: BaseModel, skip: frozenset[str] = frozenset()) -> None:
    dumped = {k: v for k, v in model.model_dump(mode="json").items() if k not in skip}
    bad = path_like_fields(dumped)
    if bad:
        raise ValueError(f"{type(model).__name__}: path-like value in {bad}; editorial records reference original "
                         f"media by asset_id only (never proxy or file paths)")


# --- framing (moved here from render.framing, T8; field semantics and digests unchanged) ---------------------
FramingRecipeId = Literal["blurred_fill@1", "fill_frame@1", "pillarbox@1", "crop_reframe@1"]
FRAMING_RECIPE_IDS: tuple[str, ...] = ("blurred_fill@1", "fill_frame@1", "pillarbox@1", "crop_reframe@1")


class FramingParams(BaseModel):
    """Params of the framing recipes (nested in FramingRecipe; its golden covers them). Not a `_Model`, so the
    dumped params - and therefore every T8 recipe digest - carry no schema_version of their own."""
    model_config = ConfigDict(extra="forbid")
    bg_scale_div: int = Field(default=4, ge=1, le=16)          # background built at out/div (480x270 for 1080p)
    blur_sigma: float = Field(default=12.0, ge=0, le=64)        # at background resolution (12 at /4 ~ 48 px full res)
    bg_brightness: float = Field(default=-0.10, ge=-1, le=0)    # eq brightness: the background may only be darkened
    bg_saturation: float = Field(default=0.80, ge=0, le=1)      # ... and only desaturated
    bg_tmix_frames: int = Field(default=9, ge=1, le=31)         # temporal smoothing (~0.3 s); 1 = off; odd
    vignette: float = Field(default=0.15, ge=0, le=0.9)         # corner darkening fraction; 0 = off
    fg_max_upscale: float = Field(default=1.0, gt=0, le=4)      # never enlarge the foreground beyond this

    @field_validator("bg_tmix_frames")
    @classmethod
    def _odd(cls, value):
        if value % 2 == 0:
            raise ValueError("bg_tmix_frames must be odd so the temporal window stays centred on the frame")
        return value


class FramingRecipe(_Model):
    """A versioned framing recipe, stored per edit decision (by id + digest). `blurred_fill@1` is the default for
    vertical footage, `fill_frame@1` for landscape near 16:9; `pillarbox@1` and `crop_reframe@1` are never
    auto-chosen."""
    schema_version: str = SCHEMA_VERSIONS["FramingRecipe"]
    recipe_id: FramingRecipeId = "blurred_fill@1"
    params: FramingParams = Field(default_factory=FramingParams)

    @property
    def kind(self) -> str:
        return self.recipe_id.split("@", 1)[0]

    def digest(self) -> str:
        """sha256 of the canonical dump, schema_version included (a schema bump invalidates caches keyed on it)."""
        return _digest(self.model_dump(mode="json"))


# --- creative recipes ---------------------------------------------------------------------------------------
RecipeKind = Literal["story_direction", "conform_policy", "photo_move", "music_bed", "mix", "framing"]


class CreativeRecipe(_Model):
    """A versioned creative recipe. `recipe_id` = `<name>[:<variant>]@<version>`. Identity (`digest`) is the content
    (kind, id, version, params); `source` is provenance only. A `framing` recipe's params are FramingParams and its
    digest is the FramingRecipe digest, so render reports and edit decisions agree."""
    # (Comments, not docstring: the docstring is part of the schema golden.) Digests include `schema_version` on
    # purpose: a schema bump changes every digest and so invalidates every cache / render segment keyed on it.
    # `params` are plain JSON with no paths anywhere (recursive); media inside params are referenced by `asset_id`
    # (sha256) only.
    schema_version: str = SCHEMA_VERSIONS["CreativeRecipe"]
    recipe_id: str = Field(pattern=r"^[a-z][a-z0-9_]*(:[A-Za-z0-9_.-]+)?@[1-9][0-9]*$")
    kind: RecipeKind
    version: int = Field(ge=1)
    params: dict[str, Any] = Field(default_factory=dict)
    source: Literal["default", "planner", "owner"]

    @model_validator(mode="after")
    def _consistent(self):
        if not self.recipe_id.endswith(f"@{self.version}"):
            raise ValueError(f"recipe_id {self.recipe_id!r} must end with @{self.version}")
        try:
            json.dumps(self.params, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"params must be plain JSON: {exc}") from exc
        bad = path_like_fields(self.params)
        if bad:
            raise ValueError(f"CreativeRecipe: path-like value in params {bad}; reference media by asset_id only")
        refs = non_hash_asset_refs(self.params)
        if refs:
            raise ValueError(f"CreativeRecipe: params {refs} must be sha256 asset ids")
        if self.kind == "framing":
            if self.recipe_id not in FRAMING_RECIPE_IDS:
                raise ValueError(f"unknown framing recipe {self.recipe_id!r}")
            self.params = FramingParams(**self.params).model_dump(mode="json")   # defaults explicit
        return self

    def as_framing(self) -> FramingRecipe:
        if self.kind != "framing":
            raise ValueError(f"{self.recipe_id} is a {self.kind} recipe, not framing")
        return FramingRecipe(recipe_id=self.recipe_id, params=FramingParams(**self.params))

    @classmethod
    def from_framing(cls, recipe: FramingRecipe, source: str = "default") -> "CreativeRecipe":
        return cls(recipe_id=recipe.recipe_id, kind="framing", version=int(recipe.recipe_id.rsplit("@", 1)[1]),
                   params=recipe.params.model_dump(mode="json"), source=source)

    def digest(self) -> str:
        if self.kind == "framing":
            return self.as_framing().digest()
        return _digest({"schema_version": self.schema_version, "recipe_id": self.recipe_id, "kind": self.kind,
                        "version": self.version, "params": self.params})


# --- edit decisions -----------------------------------------------------------------------------------------
TimingMode = Literal["realtime", "creative_conform", "slow_motion"]
_SHOT_ID_RE = r"^shot:[0-9a-f]{16}:[0-9]{6,}$"
_MOMENT_ID_RE = r"^moment:[0-9a-f]{16}:[0-9]{6,}:[0-9]{6,}:(rules|model|owner)$"
_TIMELINE_ID_RE = r"^timeline:[A-Za-z0-9_.-]+$"
_TRANSITION_RE = r"^(cut|dissolve:[1-9][0-9]*)$"
_HEX64 = r"^[0-9a-f]{64}$"
DELIVERY_RATE = Fraction(30000, 1001)   # 29.97 delivery; defaults are not validated, so a Fraction


def make_edit_id(timeline_id: str, track: str, seq: int) -> str:
    return f"edit:{timeline_id.split(':', 1)[1]}:{track}:{seq:04d}"


class EditOverride(_Model):
    """An owner's explicit exception to an editorial guard (e.g. the audio-sync guard). The planner never emits one."""
    schema_version: str = SCHEMA_VERSIONS["EditOverride"]
    by: Literal["owner"]
    reason: str = Field(min_length=1, max_length=400)

    @field_validator("reason")
    @classmethod
    def _reason(cls, v):
        if not v.strip():
            raise ValueError("an override needs a reason")
        return v


class EditMarker(_Model):
    """A named point on the timeline (exported to OTIO/FCPXML/Resolve markers)."""
    schema_version: str = SCHEMA_VERSIONS["EditMarker"]
    tl_frame: int = Field(ge=0)
    label: str = Field(min_length=1, max_length=200)
    moment_id: Optional[str] = Field(default=None, pattern=_MOMENT_ID_RE)


class EditDecision(_Model):
    """One event on one track. Source in/out are frame indices at the asset's nominal `src_rate` (exclusive out);
    `src_real_in/out` are the same points in REAL presentation seconds from the video's first frame (equal to
    frames/rate for constant-rate media, from real pts for VFR/slo-mo; see `editorial.conform.source_real_span`);
    timeline in/out are frames at `tl_rate`. `speed` = source seconds per timeline second (1 for realtime;
    recorded for frame-for-frame modes, e.g. 1000/1001 for 30 -> 29.97).

    Clocks: `src_real_*` are on the VIDEO clock. `av_offset_s` = audio stream start - video stream start (probe,
    exact; 0 by default): an audio-clock time t (e.g. a whisper segment) is t + av_offset_s on the video clock.
    Sync links: decisions sharing a `link_group` are one V event plus its A events from the same asset;
    `link_offset` is the A event's explicit signed timeline-frame offset from its V event's start (0 = straight cut,
    < 0 = J-cut audio leads, > 0 = L-cut), and the V event's own offset is 0."""
    schema_version: str = SCHEMA_VERSIONS["EditDecision"]
    edit_id: str = Field(pattern=r"^edit:[A-Za-z0-9_.-]+:[VA][1-9][0-9]*:[0-9]{4,}$")
    timeline_id: str = Field(pattern=_TIMELINE_ID_RE)
    seq: int = Field(ge=0)
    track: str = Field(pattern=r"^[VA][1-9][0-9]*$")
    asset_id: AssetId
    moment_id: Optional[str] = Field(default=None, pattern=_MOMENT_ID_RE)
    shot_id: Optional[str] = Field(default=None, pattern=_SHOT_ID_RE)
    src_rate: Rate
    src_in: int = Field(ge=0)
    src_out: int
    src_real_in: Seconds
    src_real_out: Seconds
    tl_rate: Rate = DELIVERY_RATE
    tl_in: int = Field(ge=0)
    tl_out: int
    timing_mode: TimingMode = "realtime"
    speed: Optional[Rate] = None
    audio_sync_required: bool
    override: Optional[EditOverride] = None
    framing_recipe_id: Optional[FramingRecipeId] = None
    framing_recipe_digest: Optional[str] = Field(default=None, pattern=_HEX64)
    photo_move_recipe_id: Optional[str] = Field(default=None, pattern=r"^photo_move(:[A-Za-z0-9_.-]+)?@[1-9][0-9]*$")
    photo_move_recipe_digest: Optional[str] = Field(default=None, pattern=_HEX64)
    av_offset_s: OffsetSeconds = Fraction(0)
    link_group: Optional[str] = Field(default=None, pattern=r"^link:[A-Za-z0-9_.:-]+$")
    link_offset: int = 0
    markers: list[EditMarker] = Field(default_factory=list)
    audio_role: Literal["location", "dialogue", "music", "muted"]
    gain_db: float = Field(default=0.0, ge=-96, le=24)
    transition_in: str = Field(default="cut", pattern=_TRANSITION_RE)
    transition_out: str = Field(default="cut", pattern=_TRANSITION_RE)
    decision_source: Literal["planner", "owner"]
    rationale: str = Field(default="", max_length=1000)

    @property
    def src_frames(self) -> int:
        return self.src_out - self.src_in

    @property
    def tl_frames(self) -> int:
        return self.tl_out - self.tl_in

    def tl_seconds(self) -> Fraction:
        return Fraction(self.tl_frames) / self.tl_rate

    def real_seconds(self) -> Fraction:
        return self.src_real_out - self.src_real_in

    def expected_speed(self) -> Fraction:
        if self.timing_mode == "realtime":
            return Fraction(1)
        return (Fraction(self.src_frames) / self.src_rate) / self.tl_seconds()

    @model_validator(mode="after")
    def _consistent(self):
        if self.src_out <= self.src_in:
            raise ValueError("src_out must be > src_in")
        if self.tl_out <= self.tl_in:
            raise ValueError("tl_out must be > tl_in")
        if self.src_real_out < self.src_real_in:
            raise ValueError("src_real_out must be >= src_real_in")
        if self.edit_id != make_edit_id(self.timeline_id, self.track, self.seq):
            raise ValueError("edit_id must equal make_edit_id(timeline_id, track, seq)")
        if self.override is not None and self.decision_source != "owner":
            raise ValueError("only an owner decision may carry an override (the planner never emits one)")
        video = self.track.startswith("V")
        if video and (self.framing_recipe_id is None or self.framing_recipe_digest is None):
            raise ValueError("video-track decisions need framing_recipe_id + framing_recipe_digest")
        if not video and (self.framing_recipe_id is not None or self.framing_recipe_digest is not None):
            raise ValueError("audio-track decisions carry no framing recipe")
        if (self.photo_move_recipe_id is None) != (self.photo_move_recipe_digest is None):
            raise ValueError("photo_move_recipe_id and photo_move_recipe_digest go together")
        if self.link_group is None and self.link_offset != 0:
            raise ValueError("link_offset needs a link_group")
        if video and self.link_offset != 0:
            raise ValueError("the V event of a link group has link_offset 0 (offsets are on its A events)")
        for m in self.markers:
            if not self.tl_in <= m.tl_frame < self.tl_out:
                raise ValueError(f"marker at {m.tl_frame} lies outside [{self.tl_in}, {self.tl_out})")
        expected = self.expected_speed()
        if self.speed is None:
            self.speed = expected
        elif self.speed != expected:
            raise ValueError(f"speed {self.speed} != {expected} implied by {self.timing_mode} in/out")
        _reject_paths(self, skip=frozenset({"src_rate", "tl_rate", "speed", "src_real_in", "src_real_out",
                                            "av_offset_s"}))
        return self


class Timeline(_Model):
    """A timeline's header row; its events are the EditDecision rows with this timeline_id."""
    schema_version: str = SCHEMA_VERSIONS["Timeline"]
    timeline_id: str = Field(pattern=_TIMELINE_ID_RE)
    name: str = Field(min_length=1, max_length=200)
    rate: Rate = DELIVERY_RATE
    width: int = Field(default=1920, ge=2)
    height: int = Field(default=1080, ge=2)
    direction_recipe_digest: Optional[str] = Field(default=None, pattern=_HEX64)
    conform_policy_digest: Optional[str] = Field(default=None, pattern=_HEX64)
    decision_source: Literal["planner", "owner"]
    notes: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def _no_paths(self):
        _reject_paths(self, skip=frozenset({"rate"}))
        return self


class ReviewDecision(_Model):
    """An owner decision at a review gate. ONLY these rows change approval state (latest per gate wins)."""
    schema_version: str = SCHEMA_VERSIONS["ReviewDecision"]
    review_id: str = Field(pattern=r"^review:[A-Za-z0-9_.:-]+$")
    gate: Literal["cp4", "cp5"]
    subject_id: str = Field(min_length=1, max_length=200)   # what was reviewed, e.g. a timeline or direction set
    # the decision only; free text goes in `notes`
    choice: str = Field(pattern=r"^(approve|reject|changes|select:[A-Za-z0-9_.:@-]+)$")
    notes: str = Field(default="", max_length=4000)
    by: Literal["owner"] = "owner"
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _aware(cls, v):
        if v.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        return v


def make_segment_key(inputs: dict) -> str:
    """Content address of a rendered segment: sha256 of its canonical inputs (decision, recipes, sources...)."""
    return _digest(inputs)


class RenderSegment(_Model):
    """A content-addressed render-cache row: same inputs => same key => the finished file is reused."""
    schema_version: str = SCHEMA_VERSIONS["RenderSegment"]
    segment_key: str = Field(pattern=_HEX64)
    timeline_id: str = Field(pattern=_TIMELINE_ID_RE)
    edit_id: str
    frames: int = Field(ge=1)
    fps: Rate
    path: str                       # the rendered output (never a source): relative, under render_cache/
    inputs: dict[str, Scalar] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _key(self):
        parts = self.path.replace("\\", "/").split("/")
        if (self.path.startswith(("/", "~")) or ":" in self.path or parts[0] != "render_cache" or len(parts) < 2
                or any(p in ("", ".", "..") for p in parts)):
            raise ValueError(f"render segment path {self.path!r} must be relative and under render_cache/")
        if self.segment_key != make_segment_key(self.inputs):
            raise ValueError("segment_key must equal make_segment_key(inputs)")
        return self
