from datetime import datetime

from travelstudio.core.config import ClockConfig, GroupOffset, ProjectConfig
from travelstudio.core.models import AssetStatus
from travelstudio.core.project import load_config, save_config
from travelstudio.ingest.timeinfo import resolve_times
from tests.unit.test_timeinfo import _dji


def dji(seq, local, status=AssetStatus.OK):
    a = _dji(seq, datetime.fromisoformat(local))
    return a.model_copy(update={"status": status})


def test_excluded_asset_is_never_an_anchor():
    assets = [dji(8, "2024-11-03T17:14:25", status=AssetStatus.EXCLUDED), dji(11, "2000-01-02T04:17:18")]
    _, props = resolve_times(assets, ClockConfig(device_tz={"dji_pocket3": "+05:30"}))
    assert props[0]["anchor_seq"] is None and props[0]["proposed_offset_seconds"] is None


def test_int_offset_still_accepted_and_applied():
    assets = [dji(137, "2025-03-13T11:05:23"), dji(138, "2000-01-02T07:56:06")]
    cfg = ClockConfig(device_tz={"dji_pocket3": "+05:30"}, group_offsets={"dji_pocket3:reset:0138": 847887542})
    out, props = resolve_times(assets, cfg)
    assert props[0]["applied"] and out[1].time.offset_method == "owner"


def test_cross_camera_match_offset_applies_with_its_method():
    assets = [dji(137, "2025-03-13T11:05:23"), dji(138, "2000-01-02T07:56:06")]
    cfg = ClockConfig(device_tz={"dji_pocket3": "+05:30"}, group_offsets={
        "dji_pocket3:reset:0138": GroupOffset(seconds=847887542, count=1, method="cross_camera_match")})
    out, props = resolve_times(assets, cfg)
    assert props[0]["applied"] and out[1].time.offset_method == "cross_camera_match"
    assert out[1].time.offset_confidence == 0.9


def test_group_size_change_blocks_application():
    assets = [dji(137, "2025-03-13T11:05:23"), dji(138, "2000-01-02T07:56:06"), dji(139, "2000-01-02T08:16:02")]
    cfg = ClockConfig(device_tz={"dji_pocket3": "+05:30"},
                      group_offsets={"dji_pocket3:reset:0138": {"seconds": 847887542, "count": 1}})
    out, props = resolve_times(assets, cfg)
    assert not props[0]["applied"] and props[0]["changed_since_confirmation"]
    assert "group_changed_since_confirmation" in out[1].time.notes


def test_int_group_offsets_round_trip_through_config_file(tmp_path):
    cfg = ProjectConfig(name="T", slug="trip-test", inputs=[],
                        clock=ClockConfig(group_offsets={"dji_pocket3:reset:0138": 845012345}))
    p = tmp_path / "project.yaml"
    save_config(p, cfg)
    back = load_config(p)
    go = back.clock.group_offsets["dji_pocket3:reset:0138"]
    assert go == GroupOffset(seconds=845012345, count=None, method="owner")
    save_config(p, back)
    assert load_config(p) == back


def test_excluded_reset_clip_is_not_a_group_member():
    assets = [dji(137, "2025-03-13T11:05:23"), dji(138, "2000-01-02T07:56:06"),
              dji(139, "2000-01-02T08:16:02", status=AssetStatus.EXCLUDED)]
    cfg = ClockConfig(device_tz={"dji_pocket3": "+05:30"},
                      group_offsets={"dji_pocket3:reset:0138": {"seconds": 847887542, "count": 1}})
    out, props = resolve_times(assets, cfg)
    assert props[0]["count"] == 1 and props[0]["applied"] and not props[0]["changed_since_confirmation"]
    assert out[2].time.clock_group is None and out[2].time.offset_method == "none"


def test_non_dict_group_offsets_raises_validation_error():
    import pytest
    with pytest.raises(ValueError):
        ClockConfig(group_offsets=[1])
