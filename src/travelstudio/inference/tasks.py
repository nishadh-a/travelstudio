"""L2 semantic task: prompt + structured response schema (typed fields only; no free-form dicts)."""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from travelstudio.core.models import EmotionalBeat
from travelstudio.inference.types import Task


ShortStr = Annotated[str, StringConstraints(max_length=80)]
ExpressionVisibility = Literal["clear", "partial", "unknown", "no_faces"]


class SemanticResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(max_length=600)
    location_candidate: Optional[str] = Field(default=None, max_length=200)
    location_evidence: Optional[str] = Field(default=None, max_length=200)
    subjects: list[ShortStr] = Field(default_factory=list, max_length=10)
    actions: list[ShortStr] = Field(default_factory=list, max_length=10)
    expressions: list[ShortStr] = Field(default_factory=list, max_length=10)
    gestures: list[ShortStr] = Field(default_factory=list, max_length=8)
    interactions: list[ShortStr] = Field(default_factory=list, max_length=8)
    emotional_reactions: list[ShortStr] = Field(default_factory=list, max_length=8)
    expression_visibility: ExpressionVisibility      # required: the model must say whether faces were readable
    emotional_beat: Optional[EmotionalBeat] = None
    narrative_relevance: float = Field(ge=0, le=1)
    composition: Optional[str] = Field(default=None, max_length=200)
    confidence: float = Field(ge=0, le=1)
    evidence_frames: list[int] = Field(max_length=8)
    # No visibility/expressions cross-check here: a paid answer is kept; to_analysis drops and flags the conflict.


PROMPT_V1 = """You are cataloguing footage from a personal trip for a private keepsake film.
You receive several frames from ONE shot; each image is preceded by its source frame number.
Describe only what is visible.
- Never identify, name or guess the identity of any person. Describe people generically ("an adult", "a child", "two people").
- Never write a person's name, even if visible on a badge or caption; use a generic description.
- Do not infer ethnicity, religion, health or other sensitive traits.
- location_candidate only when visible evidence (signage, a recognisable landmark) supports it; put that evidence in
  location_evidence. Otherwise null.
- expressions: visible facial expressions or reactions ("smiling", "laughing"), descriptive only.
- emotional_beat: the overall mood of the shot, one of the allowed values, or null if unclear.
- narrative_relevance: 0-1, how useful this shot is for telling the story of the trip.
- composition: framing in a few words ("wide establishing", "close-up", "vertical selfie").
- evidence_frames: the source frame numbers that support your description (only numbers you were given).
- confidence: 0-1 for the whole answer. If unsure, lower it; never invent details.
Return JSON only, matching the schema."""

# Shared rule blocks (reused verbatim by photo_semantic@1; PROMPT_V2 is byte-identical to its pre-refactor text).
NEVER_RULES = """These rules apply to EVERY field (description, subjects, expressions, gestures, interactions, emotional_reactions):
- NEVER relationship labels (mother, son, wife, husband, sibling, family member or similar).
- NEVER identities or names. Never identify, name or guess the identity of any person. Describe people generically
  ("an adult", "a child", "two people").
- Never write a person's name, even if visible on a badge or caption; use a generic description.
- NEVER hidden or inner emotions: describe only what is outwardly visible.
- Do not infer ethnicity, religion, health or other sensitive traits.
"""

LOCATION_RULE = """- location_candidate only when visible evidence (signage, a recognisable landmark) supports it; put that evidence in
  location_evidence. Otherwise null.
"""

FACE_FIELD_RULES = """- expression_visibility: "clear" (faces visible and readable), "partial" (some faces readable), "unknown" (faces exist
  but are too small, occluded or unclear) or "no_faces". If "unknown" or "no_faces", expressions must be empty: never
  invent an expression.
- expressions: observable facial expressions of visible people, generic subjects only ("child smiling",
  "adult laughing", "person looking surprised"). Describe them whenever the frames show them.
- gestures: observable gestures ("waving", "pointing", "clapping", "hugging", "holding hands", "taking a selfie").
- interactions: observable interactions between people ("two children talking", "adult holding a child's hand").
- emotional_reactions: visible reactions to something in the scene ("cheering at fireworks"), only when evidenced.
  If expression_visibility is "unknown" or "no_faces", they must be body or scene based ("arms raised",
  "cheering crowd"), never facial.
"""

PROMPT_V2 = ("""You are cataloguing footage from a personal trip for a private keepsake film.
You receive several frames from ONE shot; each image is preceded by its source frame number.
Describe only what is visible.
""" + NEVER_RULES + "Fields:\n" + LOCATION_RULE + FACE_FIELD_RULES
             + """- emotional_beat: the overall mood of the shot, one of the allowed values, or null if unclear.
- narrative_relevance: 0-1, how useful this shot is for telling the story of the trip.
- composition: framing in a few words ("wide establishing", "close-up", "vertical selfie").
- evidence_frames: the source frame numbers that support your description (only numbers you were given).
- confidence: 0-1 for the whole answer. If unsure, lower it; never invent details.
Keep every list short (a few words per item). Return JSON only, matching the schema.""")

SEMANTIC_TASK = Task(id="semantic", version="2", prompt=PROMPT_V2, response_model=SemanticResponse)


# ---- photo_semantic@1 (M3 T3b, A4): one 512 px metadata-free image per call ------------------------------------
class PhotoSemanticResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(max_length=600)
    subjects: list[ShortStr] = Field(default_factory=list, max_length=10)
    actions: list[ShortStr] = Field(default_factory=list, max_length=10)
    expressions: list[ShortStr] = Field(default_factory=list, max_length=10)
    gestures: list[ShortStr] = Field(default_factory=list, max_length=8)
    interactions: list[ShortStr] = Field(default_factory=list, max_length=8)
    emotional_reactions: list[ShortStr] = Field(default_factory=list, max_length=8)
    expression_visibility: ExpressionVisibility      # required, as in semantic@2
    location_candidate: Optional[str] = Field(default=None, max_length=200)
    location_evidence: Optional[str] = Field(default=None, max_length=200)
    composition: Optional[str] = Field(default=None, max_length=200)
    quality_notes: Optional[str] = Field(default=None, max_length=200)
    emotional_beat: Optional[EmotionalBeat] = None
    narrative_relevance: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    evidence_frames: list[int] = Field(max_length=1)
    # Lenient like semantic@2: unreadable faces + expressions is schema-valid; photo_to_analysis drops and flags.


# Photo-only: the extra free-text fields fall under the same NEVER rules (PROMPT_V2 is untouched).
PHOTO_NEVER_ADDENDUM = """- The NEVER rules above apply equally to quality_notes, composition and location_evidence.
"""

PHOTO_PROMPT_V1 = ("""You are cataloguing photographs from a personal trip for a private keepsake film.
You receive ONE photograph, preceded by the label "Frame 0:".
Describe only what is visible.
""" + NEVER_RULES + PHOTO_NEVER_ADDENDUM + "Fields:\n" + LOCATION_RULE + FACE_FIELD_RULES
                   + """- composition: framing in a few words ("wide establishing", "close-up portrait", "vertical selfie").
- quality_notes: visible technical issues in a few words ("slightly blurred", "backlit", "tilted horizon"), or null.
- emotional_beat: the overall mood of the photograph, one of the allowed values, or null if unclear.
- narrative_relevance: 0-1, how useful this photograph is for telling the story of the trip.
- evidence_frames: [0] (the only frame you were given).
- confidence: 0-1 for the whole answer. If unsure, lower it; never invent details.
Keep every list short (a few words per item). Return JSON only, matching the schema.""")

PHOTO_SEMANTIC_TASK = Task(id="photo_semantic", version="1", prompt=PHOTO_PROMPT_V1,
                           response_model=PhotoSemanticResponse)
# Inference settings for this task only (A4): MEDIUM media resolution, 1000 output tokens (also the estimate bound).
PHOTO_INFERENCE_OVERRIDES = {"media_resolution": "MEDIUM", "max_output_tokens": 1000, "expected_output_tokens": 500}
