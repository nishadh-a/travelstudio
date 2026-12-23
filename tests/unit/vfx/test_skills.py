"""The five VFX skills (E1 T17): frontmatter (name, description), a STOP condition, the hard rules, the CLI."""
from pathlib import Path

import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[3] / ".claude" / "skills"
NAMES = ["vfx-preflight", "vfx-prototype", "vfx-compare", "vfx-verify", "vfx-finish"]
STOPS = {"vfx-preflight": "before any render", "vfx-prototype": "no full reel", "vfx-compare": "present to the owner",
         "vfx-verify": "report only", "vfx-finish": "deliver for owner review"}
HARD_RULES = ["read-only", "never two renders at once", "one application/project writer at a time",
              "derived uploads only", "$3 vfx budget", "travelstudio audit-view"]


def _split(text: str) -> tuple[dict, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    fm, body = text[4:].split("\n---\n", 1)
    return yaml.safe_load(fm), body


@pytest.mark.parametrize("name", NAMES)
def test_skill_frontmatter_stop_and_rules(name):
    fm, body = _split((SKILLS / name / "SKILL.md").read_text())
    assert fm["name"] == name
    assert isinstance(fm.get("description"), str) and fm["description"].startswith("Use when")
    assert "## STOP" in body and STOPS[name] in body.lower()
    low = body.lower()
    for rule in HARD_RULES:
        assert rule in low, f"{name}: missing hard rule {rule!r}"
    assert "travelstudio vfx " in body
    assert "## Procedure" in body and "\n1. " in body
    assert "## Lessons that apply" in body
