import numpy as np
import pytest

from travelstudio.core.config import InferenceConfig
from travelstudio.core.models import MotionSample, SpeechPayload, TechnicalPayload
from travelstudio.inference.payload import encode_jpeg
from travelstudio.inference.providers.local import LocalHeuristicProvider
from travelstudio.inference.registry import ConfigError, build_provider
from travelstudio.inference.tasks import SEMANTIC_TASK, SemanticResponse
from travelstudio.inference.types import Payload


def pl(face):
    jpg = encode_jpeg(np.zeros((32, 32, 3), np.uint8))
    return Payload(asset_id="sha256:" + "cc" * 32, shot_id="s", kind="frames", mime="image/jpeg",
                   parts=(jpg, jpg), frame_refs=(12, 30), face_status=face)


def test_registry_maps_config_offline_first():
    assert build_provider(InferenceConfig()).kind == "null"
    assert build_provider(InferenceConfig(provider="local")).kind == "local"
    with pytest.raises(ConfigError, match="model"):
        build_provider(InferenceConfig(provider="gemini"))
    with pytest.raises(ConfigError, match="price"):
        build_provider(InferenceConfig(provider="gemini", model="gemini-test"))


def test_local_output_is_schema_valid_and_never_invents():
    ctx = {"technical": TechnicalPayload(sample_frames=[12], has_audio=True, motion_mean=3.0,
                                         motion=[MotionSample(frame=12, dx=3, dy=0, mag=3)]),
           "speech": SpeechPayload(model="m", speech_ratio=0.6), "faces": None}
    out = SemanticResponse.model_validate(LocalHeuristicProvider().run(SEMANTIC_TASK, pl("present"), ctx))
    assert out.emotional_beat is None and out.location_candidate is None
    assert out.subjects == ["person"] and out.actions == ["talking"] and out.evidence_frames == [12]


def test_prompt_rules():
    p = SEMANTIC_TASK.prompt
    assert "Never identify" in p and "evidence_frames" in p and SEMANTIC_TASK.ref == "semantic@2"
    assert "Never write a person's name" in p


def _resp(**kw):
    base = {"description": "d", "narrative_relevance": 0.5, "confidence": 0.5, "evidence_frames": [1],
            "expression_visibility": "clear"}
    return SemanticResponse.model_validate({**base, **kw})


def test_semantic_strings_and_frames_are_bounded():
    with pytest.raises(Exception):
        _resp(subjects=["x" * 81])
    with pytest.raises(Exception):
        _resp(evidence_frames=list(range(9)))
    with pytest.raises(Exception):
        _resp(composition="x" * 201)
    assert _resp(subjects=["x" * 80], evidence_frames=list(range(8)))


def test_registry_rejects_unknown_provider():
    from types import SimpleNamespace
    with pytest.raises(ConfigError, match="unknown provider"):
        build_provider(SimpleNamespace(provider="other"))
