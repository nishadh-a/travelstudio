from datetime import datetime, timezone

from travelstudio.core.config import ClockConfig
from travelstudio.core.models import AssetKind, Device, MediaAsset
from travelstudio.ingest.timeinfo import extract_time, parse_exif_datetime, resolve_times


def test_parse_exif_datetime():
    assert parse_exif_datetime("2025:03:13 07:39:36") == (datetime(2025, 3, 13, 7, 39, 36), None)
    assert parse_exif_datetime("2025:03:09 17:35:56+05:30") == (datetime(2025, 3, 9, 17, 35, 56), "+05:30")
    assert parse_exif_datetime("2025:03:11 03:05:44Z") == (datetime(2025, 3, 11, 3, 5, 44), "+00:00")
    assert parse_exif_datetime("2025:03:12 08:13:19.32+05:30")[1] == "+05:30"
    assert parse_exif_datetime("0000:00:00 00:00:00") == (None, None)


def test_extract_dji_from_filename():
    t = extract_time(Device.DJI_POCKET3, "DJI_20000101180056_0238_D.MP4", {"QuickTime:CreateDate": "2000:01:01 13:00:56"})
    assert t.original_local == datetime(2000, 1, 1, 18, 0, 56) and t.sequence == 238
    assert t.original_source == "dji_filename" and t.raw["QuickTime:CreateDate"] == "2000:01:01 13:00:56"


def test_extract_canon_uses_exif_with_offset():   # Canon was still on +05:30
    t = extract_time(Device.CANON_R7, "081A3008.MP4", {"EXIF:DateTimeOriginal": "2025:03:13 07:39:36",
                                                       "EXIF:OffsetTimeOriginal": "+05:30",
                                                       "QuickTime:CreateDate": "2025:03:13 02:09:36"})
    assert (t.original_local, t.original_tz, t.original_source) == (datetime(2025, 3, 13, 7, 39, 36), "+05:30",
                                                                    "EXIF:DateTimeOriginal")


def test_extract_iphone_creationdate():
    t = extract_time(Device.IPHONE, "IMG_1729.MOV", {"QuickTime:CreationDate": "2025:03:09 17:35:56+05:30"})
    assert t.original_tz == "+05:30"


def _dji(seq, local, dur=10.0, i=0):
    a = MediaAsset(asset_id="sha256:" + f"{seq:064x}", paths=[f"/in/DJI_{local:%Y%m%d%H%M%S}_{seq:04d}_D.MP4"],
                   size=1, kind=AssetKind.VIDEO, format="isobmff:isom", device=Device.DJI_POCKET3, duration=dur)
    return a.model_copy(update={"time": extract_time(Device.DJI_POCKET3, a.paths[0].split("/")[-1], {})})


def test_sidecars_do_not_join_clock_groups():
    good = _dji(137, datetime(2025, 3, 13, 11, 5, 19))
    r1 = _dji(138, datetime(2000, 1, 1, 18, 0, 56))
    lrf = r1.model_copy(update={"asset_id": "sha256:" + "f" * 64, "kind": AssetKind.SIDECAR})
    _, proposals = resolve_times([good, r1, lrf], ClockConfig())
    assert proposals[0]["count"] == 1


def test_reset_group_lower_bound_not_applied():
    good = _dji(137, datetime(2025, 3, 13, 11, 5, 19), dur=20)
    r1 = _dji(138, datetime(2000, 1, 1, 18, 0, 56))
    r2 = _dji(139, datetime(2000, 1, 1, 18, 1, 10))
    out, proposals = resolve_times([good, r1, r2], ClockConfig(device_tz={}))
    by = {a.time.sequence: a.time for a in out}
    expected = int((datetime(2025, 3, 13, 11, 5, 39) - datetime(2000, 1, 1, 18, 0, 56)).total_seconds())
    assert by[138].clock_group == "dji_pocket3:reset:0138" and by[139].clock_group == "dji_pocket3:reset:0138"
    assert by[138].offset_seconds == expected and by[138].offset_method == "sequence_continuity_lower_bound"
    assert by[138].applied is False and by[138].corrected_utc is None and by[138].needs_owner_confirmation
    assert by[137].needs_owner_confirmation and "unknown_timezone" in by[137].notes   # no DJI tz configured yet
    assert proposals == [{"group": "dji_pocket3:reset:0138", "first_seq": 138, "last_seq": 139, "count": 2,
                          "proposed_offset_seconds": expected, "method": "sequence_continuity_lower_bound",
                          "confidence": 0.3, "anchor_seq": 137, "applied": False,
                          "confirmed_count": None, "changed_since_confirmation": False}]


def test_owner_offset_and_tz_apply():
    good = _dji(137, datetime(2025, 3, 13, 11, 5, 19))
    r1 = _dji(138, datetime(2000, 1, 1, 18, 0, 56))
    clock = ClockConfig(device_tz={"dji_pocket3": "+08:00"}, group_offsets={"dji_pocket3:reset:0138": 100})
    out, proposals = resolve_times([good, r1], clock)
    by = {a.time.sequence: a.time for a in out}
    assert by[137].applied and by[137].corrected_utc == datetime(2025, 3, 13, 3, 5, 19, tzinfo=timezone.utc)
    assert by[138].applied and by[138].offset_method == "owner" and by[138].offset_confidence == 1.0
    assert by[138].corrected_utc == datetime(2000, 1, 1, 10, 2, 36, tzinfo=timezone.utc)
    assert proposals[0]["applied"] is True


def test_metadata_tz_applies_without_owner():
    a = MediaAsset(asset_id="sha256:" + "c" * 64, paths=["/in/IMG_1.MOV"], size=1, kind=AssetKind.VIDEO,
                   format="quicktime", device=Device.IPHONE)
    a = a.model_copy(update={"time": extract_time(Device.IPHONE, "IMG_1.MOV",
                                                  {"QuickTime:CreationDate": "2025:03:09 17:35:56+05:30"})})
    (out,), _ = resolve_times([a], ClockConfig())
    assert out.time.applied and out.time.offset_confidence == 0.95
    assert out.time.corrected_utc == datetime(2025, 3, 9, 12, 5, 56, tzinfo=timezone.utc)


def test_invalid_calendar_dates_do_not_raise():
    assert parse_exif_datetime("2026:01:00 00:00:00") == (None, None)
    t = extract_time(Device.DJI_POCKET3, "DJI_20261332250000_0001_D.MP4", {})
    assert t.original_local is None and "bad_dji_filename_date" in t.notes


def test_backward_jump_inside_reset_run_starts_new_group():
    good = _dji(137, datetime(2025, 3, 13, 11, 5, 19), dur=20)
    r1 = _dji(138, datetime(2000, 1, 1, 18, 0, 0))
    r2 = _dji(139, datetime(2000, 1, 2, 9, 0, 0))
    r3 = _dji(140, datetime(2000, 1, 1, 0, 0, 0))
    _, proposals = resolve_times([good, r1, r2, r3], ClockConfig())
    assert [(p["group"], p["count"], p["anchor_seq"]) for p in proposals] == [
        ("dji_pocket3:reset:0138", 2, 137), ("dji_pocket3:reset:0140", 1, None)]
    assert proposals[1]["method"] == "none" and proposals[1]["proposed_offset_seconds"] is None


def test_stale_notes_cleared_when_tz_configured():
    good = _dji(137, datetime(2025, 3, 13, 11, 5, 19))
    first, _ = resolve_times([good], ClockConfig())
    assert "unknown_timezone" in first[0].time.notes
    second, _ = resolve_times(first, ClockConfig(device_tz={"dji_pocket3": "+08:00"}))
    assert second[0].time.applied and "unknown_timezone" not in second[0].time.notes
