import json

from travelstudio.core import schemas


def test_repo_goldens_match_models():
    assert schemas.check(schemas.REPO_SCHEMAS) == []


def test_change_without_version_bump_is_detected(tmp_path):
    schemas.write(tmp_path)
    versions = json.loads((tmp_path / "_versions.json").read_text())
    versions["MediaAsset"]["digest"] = "0" * 64          # simulate an edited model, same version
    (tmp_path / "_versions.json").write_text(json.dumps(versions))
    problems = schemas.check(tmp_path)
    assert any("MediaAsset" in p and "without version bump" in p for p in problems)


def test_write_refuses_unbumped_change(tmp_path):
    schemas.write(tmp_path)
    versions = json.loads((tmp_path / "_versions.json").read_text())
    versions["TimeInfo"]["digest"] = "0" * 64
    (tmp_path / "_versions.json").write_text(json.dumps(versions))
    try:
        schemas.write(tmp_path)
    except SystemExit as exc:
        assert "TimeInfo" in str(exc)
    else:
        raise AssertionError("write() should refuse")


def test_hand_edited_golden_file_reported(tmp_path):
    schemas.write(tmp_path)
    (tmp_path / "StreamInfo.json").write_text("{}\n")
    assert any("StreamInfo" in p and "golden file differs" in p for p in schemas.check(tmp_path))


def test_version_bump_without_regenerate_reported(tmp_path):
    schemas.write(tmp_path)
    versions = json.loads((tmp_path / "_versions.json").read_text())
    versions["ColorInfo"].update(version="0.9.0", digest="0" * 64)   # recorded older version, stale digest
    (tmp_path / "_versions.json").write_text(json.dumps(versions))
    assert any("ColorInfo" in p and "regenerate goldens" in p for p in schemas.check(tmp_path))
