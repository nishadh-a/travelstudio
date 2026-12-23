import pytest

from travelstudio.core import models
from travelstudio.core.models import ErrorEvent

OLD = {"schema_version": "1.0.0", "stage": "probe", "message": "x", "created_at": "2025-03-20T00:00:00+00:00"}


def test_unmigrated_old_version_is_rejected(monkeypatch):
    monkeypatch.setitem(models.SCHEMA_VERSIONS, "ErrorEvent", "1.1.0")
    with pytest.raises(ValueError, match="does not match"):
        ErrorEvent.model_validate(OLD)


def test_registered_migration_upgrades_old_rows(monkeypatch):
    monkeypatch.setitem(models.SCHEMA_VERSIONS, "ErrorEvent", "1.1.0")
    monkeypatch.setattr(models, "MIGRATIONS", {})

    @models.register_migration("ErrorEvent", "1.0.0")
    def _up(d):
        return {**d, "schema_version": "1.1.0", "message": d["message"] + " (migrated)"}

    ev = ErrorEvent.model_validate(OLD)
    assert ev.schema_version == "1.1.0" and ev.message == "x (migrated)"


def test_migration_loop_is_detected(monkeypatch):
    monkeypatch.setitem(models.SCHEMA_VERSIONS, "ErrorEvent", "9.9.9")
    monkeypatch.setattr(models, "MIGRATIONS", {("ErrorEvent", "1.0.0"): lambda d: dict(d)})
    with pytest.raises(ValueError, match="loop"):
        ErrorEvent.model_validate(OLD)


def test_json_input_is_migrated(monkeypatch):
    import json
    monkeypatch.setitem(models.SCHEMA_VERSIONS, "ErrorEvent", "1.1.0")
    monkeypatch.setattr(models, "MIGRATIONS", {})
    models.register_migration("ErrorEvent", "1.0.0")(lambda d: {**d, "schema_version": "1.1.0"})
    assert ErrorEvent.model_validate_json(json.dumps(OLD)).schema_version == "1.1.0"


def test_migration_does_not_mutate_callers_dict(monkeypatch):
    monkeypatch.setitem(models.SCHEMA_VERSIONS, "ErrorEvent", "1.1.0")
    monkeypatch.setattr(models, "MIGRATIONS", {})

    @models.register_migration("ErrorEvent", "1.0.0")
    def _up(d):
        d["tags"].append("mutated")
        d.pop("tags")
        return {**d, "schema_version": "1.1.0"}

    row = {**OLD, "tags": ["a"]}
    ErrorEvent.model_validate(row)
    assert row["tags"] == ["a"] and row["schema_version"] == "1.0.0"


def test_migration_returning_non_dict_raises(monkeypatch):
    monkeypatch.setitem(models.SCHEMA_VERSIONS, "ErrorEvent", "1.1.0")
    monkeypatch.setattr(models, "MIGRATIONS", {("ErrorEvent", "1.0.0"): lambda d: None})
    with pytest.raises(ValueError, match="returned NoneType"):
        ErrorEvent.model_validate(OLD)


def test_unhashable_version_falls_through(monkeypatch):
    with pytest.raises(ValueError):
        ErrorEvent.model_validate({**OLD, "schema_version": ["1.0.0"]})
