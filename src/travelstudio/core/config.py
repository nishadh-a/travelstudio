"""project.yaml model. Privacy is fail-closed: only a literal YAML `true` enables a cloud switch (spec §6, R4)."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from travelstudio.core.models import Rate

CONFIG_SCHEMA_VERSION = "1.0.0"
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


class Privacy(BaseModel):
    # Only a literal bool True enables a switch. Note PyYAML (YAML 1.1) parses unquoted `yes`/`on` as boolean
    # true, so those count as true; quoted strings ("true", "yes") and 1 do not.
    model_config = ConfigDict(extra="ignore", validate_assignment=True)
    cloud_vision: bool = False
    cloud_faces: bool = False
    cloud_video_segments: bool = False
    cloud_audio: bool = False

    @field_validator("cloud_vision", "cloud_faces", "cloud_video_segments", "cloud_audio", mode="before")
    @classmethod
    def _only_literal_true(cls, value):
        return value is True


class ExcludeRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name_glob: str
    reason: str


class GroupOffset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seconds: int
    count: Optional[int] = None                       # group size when confirmed; a different size => not applied
    method: Literal["owner", "cross_camera_match"] = "owner"


class ClockConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plausible_min_year: int = 2015
    device_tz: dict[str, str] = Field(default_factory=dict)       # e.g. {"dji_pocket3": "+08:00"}
    group_offsets: dict[str, GroupOffset] = Field(default_factory=dict)   # int form = owner offset, no pinned count

    @field_validator("group_offsets", mode="before")
    @classmethod
    def _ints_are_owner_offsets(cls, v):
        if not isinstance(v, dict):
            return v
        return {k: ({"seconds": x} if isinstance(x, int) and not isinstance(x, bool) else x)
                for k, x in (v or {}).items()}

    @field_validator("device_tz")
    @classmethod
    def _tz_format(cls, v: dict[str, str]) -> dict[str, str]:
        for tz in v.values():
            if not re.match(r"^[+-]\d{2}:\d{2}$", tz):
                raise ValueError(f"device_tz must look like +08:00, got {tz!r}")
        return v


class Delivery(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    fps: Rate = Fraction(30000, 1001)
    width: int = 1920
    height: int = 1080


class Tools(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    exiftool: str = "exiftool"
    sips: str = "sips"
    yunet: str = ""                                   # empty means core.project.YUNET_MODEL
    gcloud: str = ""                                  # empty: PATH, then ~/Downloads/google-cloud-sdk/bin/gcloud


# Vertex image tokens per frame by media resolution (measured with countTokens on gemini-3.8-flash).
VERTEX_IMAGE_TOKENS = {"LOW": 280, "MEDIUM": 560, "HIGH": 1120}


class InferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["null", "local", "gemini_api", "vertex_ai"] = "null"   # no network unless explicitly chosen
    model: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.\-]{1,62}$")   # pinned id; goes in URL
    price_input_per_mtok: Optional[float] = Field(default=None, ge=0)   # USD, from the provider's price page
    price_output_per_mtok: Optional[float] = Field(default=None, ge=0)
    tokens_per_image: int = Field(default=258, ge=1)            # documented per-image cost for <=768 px tiles
    prompt_overhead_tokens: int = Field(default=600, ge=0)
    expected_output_tokens: int = Field(default=350, ge=1)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=6)
    min_interval_s: float = Field(default=1.0, ge=0)
    generation_extra: dict[str, Any] = Field(default_factory=dict)   # e.g. thinking config, pinned
    gcp_project: Optional[str] = Field(default=None, pattern=r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")   # vertex_ai only
    gcp_location: str = Field(default="global", pattern=r"^[a-z0-9-]{2,40}$")   # goes into the hostname: no dots
    media_resolution: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    thinking_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    max_output_tokens: int = Field(default=1600, ge=1)       # vertex_ai: hard output cap and the estimate's bound

    @field_validator("provider", mode="before")
    @classmethod
    def _legacy_gemini(cls, v):
        return "gemini_api" if v == "gemini" else v

    @model_validator(mode="after")
    def _derive_image_tokens(self):
        if self.provider == "vertex_ai":      # derived, never configured: the resolution fixes the token count
            self.tokens_per_image = VERTEX_IMAGE_TOKENS[self.media_resolution]
        return self


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sample_fps: int = Field(default=2, ge=1, le=10)
    face_low: float = Field(default=0.5, gt=0, lt=1)
    face_high: float = Field(default=0.8, gt=0, lt=1)
    face_long_edge: int = Field(default=960, ge=320)
    flow_long_edge: int = Field(default=320, ge=64)
    whisper_model: str = "small"
    whisper_compute: str = "int8"
    min_shot_seconds: float = Field(default=1.0, ge=0.2)
    frames_per_shot_min: int = Field(default=3, ge=1)
    frames_per_shot_max: int = Field(default=5, ge=1, le=8)
    payload_long_edge: int = Field(default=512, ge=128, le=768)   # 768 is still one Gemini image tile (same tokens)
    ml_workers: int = Field(default=1, ge=1, le=2)
    frames_long_min: int = Field(default=6, ge=1)             # long or action-rich shots (T25b)
    frames_long_max: int = Field(default=8, ge=1, le=8)
    long_take_seconds: float = Field(default=20.0, gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.face_low >= self.face_high:
            raise ValueError("face_low must be < face_high")
        if self.frames_per_shot_min > self.frames_per_shot_max:
            raise ValueError("frames_per_shot_min must be <= frames_per_shot_max")
        if self.frames_long_min > self.frames_long_max:
            raise ValueError("frames_long_min must be <= frames_long_max")
        return self


class ColorConfig(BaseModel):
    """Owner overrides for the editorial colour transform (plan T1 / R4). `edit_lut_pins` maps an original's file name
    or asset_id to a LUT id; pinning `hlg2sdr@1` makes that clip's edit proxy its @1 analysis proxy (no code change)."""
    model_config = ConfigDict(extra="forbid")
    edit_lut_pins: dict[str, str] = Field(default_factory=dict)

    @field_validator("edit_lut_pins")
    @classmethod
    def _known_luts(cls, value):
        from travelstudio.color.hlg_lut import TRANSFORMS
        bad = {k: v for k, v in value.items() if v not in TRANSFORMS}
        if bad:
            raise ValueError(f"unknown LUT id(s) {bad}; expected one of {sorted(TRANSFORMS)}")
        return value


class FramingConfig(BaseModel):
    """Owner overrides for the framing recipe params (plan T8, e.g. `framing: {params: {blur_sigma: 14}}`); anything
    unspecified keeps the recipe default. Validated against `render.framing.FramingParams` (names + ranges)."""
    model_config = ConfigDict(extra="forbid")
    params: dict[str, float] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _known_params(cls, value):
        from travelstudio.render.framing import FramingParams
        FramingParams(**value)
        return value


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = CONFIG_SCHEMA_VERSION
    name: str
    slug: str
    inputs: list[str]
    delivery: Delivery = Field(default_factory=Delivery)
    privacy: Privacy = Field(default_factory=Privacy)
    exclude: list[ExcludeRule] = Field(default_factory=list)
    include: list[str] = Field(default_factory=list)   # name globs that override *default* exclusions only
    clock: ClockConfig = Field(default_factory=ClockConfig)
    tools: Tools = Field(default_factory=Tools)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    color: ColorConfig = Field(default_factory=ColorConfig)
    framing: FramingConfig = Field(default_factory=FramingConfig)
    workers: int = Field(default=2, ge=1, le=4)
    budget_usd: float = Field(default=5.0, ge=0)
    scan_settle_seconds: int = Field(default=60, ge=0)   # skip files modified more recently (still being copied)

    @field_validator("slug")
    @classmethod
    def _slug_valid(cls, value):
        if not _SLUG.match(value):
            raise ValueError(f"invalid slug {value!r}")
        return value

    @model_validator(mode="before")
    @classmethod
    def _privacy_section_fail_closed(cls, data):
        if isinstance(data, dict) and not isinstance(data.get("privacy"), (dict, Privacy)):
            data = {**data, "privacy": {}}
        return data
