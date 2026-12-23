from pathlib import Path

import pytest
import yaml

from travelstudio.core.config import AnalysisConfig, InferenceConfig, ProjectConfig

BASE = {"name": "t", "slug": "tt", "inputs": ["/x"]}


def test_defaults_are_offline():
    cfg = ProjectConfig(**BASE)
    assert cfg.inference.provider == "null" and cfg.inference.model is None
    assert cfg.inference.price_input_per_mtok is None
    assert cfg.analysis.payload_long_edge == 512 and cfg.analysis.ml_workers == 1


def test_old_yaml_without_sections_loads():
    cfg = ProjectConfig.model_validate(yaml.safe_load("name: t\nslug: tt\ninputs: [/x]\n"))
    assert cfg.inference.provider == "null"


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        InferenceConfig(provider="openai")


def test_face_thresholds_ordered():
    with pytest.raises(ValueError):
        AnalysisConfig(face_low=0.8, face_high=0.5)


def test_payload_edge_capped_at_768():
    with pytest.raises(ValueError):
        AnalysisConfig(payload_long_edge=1024)
    assert AnalysisConfig(payload_long_edge=768).payload_long_edge == 768


def test_real_project_config_loads_read_only():
    from travelstudio.core.project import load_config
    path = Path.home() / "TravelStudio/projects/demo-trip/project.yaml"
    if not path.exists():
        pytest.skip("real project config absent")
    cfg = load_config(path)
    # owner CP2 2025-03-20: Vertex AI on demo-project-01; audio must stay local
    assert cfg.inference.provider in ("null", "local", "vertex_ai")
    if cfg.inference.provider == "vertex_ai":
        assert cfg.inference.gcp_project and cfg.inference.price_input_per_mtok is not None
    assert cfg.privacy.cloud_audio is False
    assert cfg.budget_usd <= 5.0


def test_legacy_gemini_maps_to_gemini_api():
    assert InferenceConfig(provider="gemini").provider == "gemini_api"
    cfg = ProjectConfig.model_validate({**BASE, "inference": {"provider": "gemini"}})
    assert cfg.inference.provider == "gemini_api"
    assert InferenceConfig(provider="vertex_ai").provider == "vertex_ai"


def test_vertex_fields_and_defaults():
    i = InferenceConfig()
    assert (i.gcp_project, i.gcp_location, i.media_resolution, i.thinking_level, i.max_output_tokens) == \
        (None, "global", "MEDIUM", "LOW", 1600)
    with pytest.raises(ValueError):
        InferenceConfig(media_resolution="ULTRA")
    with pytest.raises(ValueError):
        InferenceConfig(thinking_level="NONE")
    with pytest.raises(ValueError):
        InferenceConfig(gcp_location="evil.example/x")      # location goes into the hostname


@pytest.mark.parametrize("res,tok", [("LOW", 280), ("MEDIUM", 560), ("HIGH", 1120)])
def test_tokens_per_image_derived_for_vertex(res, tok):
    assert InferenceConfig(provider="vertex_ai", media_resolution=res, tokens_per_image=7).tokens_per_image == tok
    assert InferenceConfig(provider="gemini_api", media_resolution=res, tokens_per_image=7).tokens_per_image == 7


def test_long_take_analysis_fields():
    a = AnalysisConfig()
    assert (a.frames_long_min, a.frames_long_max, a.long_take_seconds) == (6, 8, 20.0)
    with pytest.raises(ValueError):
        AnalysisConfig(frames_long_max=9)
    with pytest.raises(ValueError):
        AnalysisConfig(frames_long_min=8, frames_long_max=7)


def test_tools_gcloud_default_empty():
    from travelstudio.core.config import Tools
    assert Tools().gcloud == ""


@pytest.mark.parametrize("bad", ["m", "Gemini", "gemini/../x", "gemini 3", "-gemini", "a" * 64, "gemini:x"])
def test_model_pattern_rejects_bad_ids(bad):
    with pytest.raises(ValueError):
        InferenceConfig(model=bad)


def test_model_pattern_accepts_real_ids():
    for ok in ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-test"):
        assert InferenceConfig(model=ok).model == ok
    assert InferenceConfig().model is None
