from datetime import datetime
from fractions import Fraction

import pytest
from pydantic import ValidationError

from travelstudio.core.models import (AssetKind, AssetStatus, ColorInfo, Device, MediaAsset, ProxyRecord,
                                      StreamInfo, TimeInfo)

AID = "sha256:" + "a" * 64


def test_media_asset_roundtrip_keeps_exact_rate():
    a = MediaAsset(asset_id=AID, paths=["/x/a.mp4"], size=10, kind=AssetKind.VIDEO, format="isobmff:isom",
                   rate="30000/1001", streams=[StreamInfo(index=0, codec_type="video", rate="30000/1001")],
                   time=TimeInfo(original_local=datetime(2025, 3, 13, 11, 5, 19), original_source="dji_filename"))
    data = a.model_dump_json()
    assert '"30000/1001"' in data
    b = MediaAsset.model_validate_json(data)
    assert b.rate == Fraction(30000, 1001)
    assert b == a


def test_asset_id_must_be_sha256():
    with pytest.raises(ValidationError):
        MediaAsset(asset_id="abc", paths=[], size=1, kind=AssetKind.VIDEO, format="x")


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        ColorInfo(classification="sdr_bt709", confidence=0.9, method="t", bogus=1)


def test_defaults():
    a = MediaAsset(asset_id=AID, paths=[], size=1, kind=AssetKind.PHOTO, format="jpeg")
    assert a.status is AssetStatus.OK and a.device is Device.UNKNOWN and a.flags == []
    assert a.time.applied is False and a.time.corrected_utc is None


def test_proxy_record():
    p = ProxyRecord(asset_id=AID, method="generated", path="/p.mp4", frame_count=60, recipe_version="proxy@1")
    assert ProxyRecord.model_validate_json(p.model_dump_json()) == p


def test_rate_validated_and_normalised():
    for bad in (Fraction(0), Fraction(-1, 2)):
        with pytest.raises(ValidationError):
            StreamInfo(index=0, codec_type="video", rate=bad)
    assert StreamInfo(index=0, codec_type="video", rate=Fraction(2997, 100)).rate == Fraction(30000, 1001)


def test_schema_version_enforced():
    with pytest.raises(ValidationError, match="ColorInfo"):
        ColorInfo(classification="x", confidence=0.5, method="m", schema_version="9.9.9")


def test_time_tz_invariants():
    from datetime import timezone
    with pytest.raises(ValidationError):
        TimeInfo(original_local=datetime(2026, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(ValidationError):
        TimeInfo(corrected_utc=datetime(2026, 1, 1))
    t = TimeInfo(corrected_utc=datetime(2026, 1, 1, 5, tzinfo=timezone.utc))
    assert TimeInfo.model_validate_json(t.model_dump_json()) == t
