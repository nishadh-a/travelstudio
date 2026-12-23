from travelstudio.core.config import ExcludeRule, ProjectConfig
from travelstudio.core.models import AssetKind, AssetStatus, Device, MediaAsset
from travelstudio.ingest.rules import apply_rules


def _a(name, device=Device.DJI_POCKET3, kind=AssetKind.VIDEO, status=AssetStatus.OK):
    return MediaAsset(asset_id="sha256:" + "d" * 64, paths=[f"/in/{name}"], size=1, kind=kind, format="x",
                      device=device, status=status)


def _cfg(**kw):
    return ProjectConfig(name="T", slug="tt", inputs=["/in"], **kw)


def test_owner_exclude_glob():
    cfg = _cfg(exclude=[ExcludeRule(name_glob="DJI_2024*", reason="previous trip footage (owner, 2025-03-19)")])
    out = apply_rules(_a("DJI_20241103171425_0001_D.MP4"), cfg)
    assert out.status is AssetStatus.EXCLUDED and "previous trip" in out.status_reason
    assert apply_rules(_a("DJI_20250313110519_0137_D.MP4"), cfg).status is AssetStatus.OK


def test_ai_generated_excluded_by_default_and_includable():
    name = "_users_x_generated_y_generated_video.mp4"
    out = apply_rules(_a(name, device=Device.UNKNOWN), _cfg())
    assert out.status is AssetStatus.EXCLUDED
    assert {"possible_ai_generated", "needs_owner_review"} <= set(out.flags)
    kept = apply_rules(_a(name, device=Device.UNKNOWN), _cfg(include=["*generated_video.mp4"]))
    assert kept.status is AssetStatus.OK and "possible_ai_generated" in kept.flags


def test_unknown_device_flagged_not_excluded():
    out = apply_rules(_a("9ee13758.mp4", device=Device.UNKNOWN), _cfg())
    assert out.status is AssetStatus.OK and "needs_owner_review" in out.flags


def test_idempotent():
    cfg = _cfg()
    once = apply_rules(_a("x_generated.mp4", device=Device.UNKNOWN), cfg)
    assert apply_rules(once, cfg) == once


def test_rule_exclusion_reevaluable_when_rule_removed():
    cfg = _cfg(exclude=[ExcludeRule(name_glob="DJI_2024*", reason="old")])
    out = apply_rules(_a("DJI_20241103171425_0001_D.MP4"), cfg)
    assert out.status is AssetStatus.EXCLUDED and "excluded_by_rule" in out.flags
    back = apply_rules(out, _cfg())
    assert back.status is AssetStatus.OK and back.status_reason is None and "excluded_by_rule" not in back.flags


def test_default_ai_exclusion_reevaluable_with_include():
    name = "x_generated_video.mp4"
    out = apply_rules(_a(name, device=Device.UNKNOWN), _cfg())
    assert out.status is AssetStatus.EXCLUDED
    kept = apply_rules(out, _cfg(include=["*generated_video.mp4"]))
    assert kept.status is AssetStatus.OK


def test_idempotent_with_rule_exclusion_and_error_untouched():
    cfg = _cfg(exclude=[ExcludeRule(name_glob="DJI_2024*", reason="old")])
    once = apply_rules(_a("DJI_20241103171425_0001_D.MP4"), cfg)
    assert apply_rules(once, cfg) == once
    err = _a("DJI_20250313110519_0137_D.MP4", status=AssetStatus.ERROR)
    assert apply_rules(err, cfg).status is AssetStatus.ERROR
