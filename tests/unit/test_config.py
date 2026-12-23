from fractions import Fraction

import pytest
import yaml
from pydantic import ValidationError

from travelstudio.core.config import Privacy, ProjectConfig


def _cfg(**over):
    base = {"name": "T", "slug": "tt", "inputs": ["/in"]}
    base.update(over)
    return ProjectConfig.model_validate(base)


def test_privacy_defaults_closed():
    p = _cfg().privacy
    assert not (p.cloud_vision or p.cloud_faces or p.cloud_video_segments or p.cloud_audio)


@pytest.mark.parametrize("value", ["yes", "true", 1, None, "True", [True]])
def test_privacy_only_literal_true_enables(value):
    assert Privacy.model_validate({"cloud_vision": value}).cloud_vision is False


def test_privacy_true_enables():
    assert Privacy.model_validate({"cloud_vision": True}).cloud_vision is True


@pytest.mark.parametrize("section", ["on", None, 5, ["cloud_vision"]])
def test_invalid_privacy_section_is_closed(section):
    assert _cfg(privacy=section).privacy == Privacy()


def test_unknown_privacy_key_ignored_and_closed():
    assert _cfg(privacy={"cloud_everything": True}).privacy == Privacy()


def test_delivery_rate_exact():
    assert _cfg().delivery.fps == Fraction(30000, 1001)
    assert _cfg(delivery={"fps": "25"}).delivery.fps == Fraction(25)


def test_privacy_instance_preserved():
    cfg = ProjectConfig(name="T", slug="tt", inputs=["/in"], privacy=Privacy(cloud_vision=True))
    assert cfg.privacy.cloud_vision is True


def test_privacy_assignment_validated():
    p = Privacy()
    p.cloud_vision = "yes"
    assert p.cloud_vision is False


def test_quoted_yaml_true_string_is_closed():
    raw = yaml.safe_load("privacy: {cloud_vision: 'true'}")
    assert Privacy.model_validate(raw["privacy"]).cloud_vision is False


def test_bad_slug_rejected_in_config():
    with pytest.raises(ValidationError):
        _cfg(slug="../evil")


def test_clock_device_tz_validated():
    from travelstudio.core.config import ClockConfig
    with pytest.raises(ValidationError):
        ClockConfig(device_tz={"dji_pocket3": "+8"})
