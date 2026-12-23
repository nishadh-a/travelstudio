"""Original-vs-corrected time (spec §5.6, amendment 8). Uncertain offsets are proposed, never applied silently."""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

from travelstudio.core.config import ClockConfig
from travelstudio.core.models import AssetKind, AssetStatus, Device, MediaAsset, TimeInfo

_DT = re.compile(r"^(\d{4}):(\d{2}):(\d{2}) (\d{2}):(\d{2}):(\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})?$")
_TZ = re.compile(r"^[+-]\d{2}:\d{2}$")
DJI_NAME = re.compile(r"^DJI_(\d{14})_(\d{4})_D\.", re.I)

# (datetime key, tz key or None). QuickTime:CreateDate (nominally UTC) is deliberately NOT trusted (Phase 0).
_PRIORITY = {
    Device.IPHONE: [("QuickTime:CreationDate", None), ("EXIF:DateTimeOriginal", "EXIF:OffsetTimeOriginal")],
    Device.CANON_R7: [("EXIF:DateTimeOriginal", "EXIF:OffsetTimeOriginal")],
    Device.META_GLASSES: [("QuickTime:CreationDate", None), ("EXIF:DateTimeOriginal", None)],
    Device.DJI_POCKET3: [("EXIF:DateTimeOriginal", None)],
    Device.UNKNOWN: [("EXIF:DateTimeOriginal", "EXIF:OffsetTimeOriginal"), ("QuickTime:CreationDate", None)],
}


def parse_exif_datetime(value) -> tuple[datetime | None, str | None]:
    if not isinstance(value, str):
        return None, None
    m = _DT.match(value.strip())
    if not m:
        return None, None
    y, mo, d, h, mi, s = (int(g) for g in m.groups()[:6])
    if y == 0:
        return None, None
    tz = m.group(8)
    try:
        dt = datetime(y, mo, d, h, mi, s)
    except ValueError:
        return None, None
    return dt, ("+00:00" if tz == "Z" else tz)


def tz_delta(tz: str) -> timedelta:
    sign = -1 if tz.startswith("-") else 1
    hh, mm = tz[1:].split(":")
    return sign * timedelta(hours=int(hh), minutes=int(mm))


def _utc(local: datetime, tz: str) -> datetime:
    return (local - tz_delta(tz)).replace(tzinfo=timezone.utc)


def extract_time(device: Device, name: str, exif: dict) -> TimeInfo:
    """Meta video QuickTime:CreationDate ends in 'Z', so original_local holds UTC clock time with
    original_tz "+00:00" (the conversion to corrected_utc stays correct)."""
    raw = {k: str(v) for k, v in exif.items() if "Date" in k and not k.startswith("File:")}
    notes: list[str] = []
    sequence = None
    if device is Device.DJI_POCKET3:
        m = DJI_NAME.match(name)
        if m:
            sequence = int(m.group(2))
            try:
                return TimeInfo(original_local=datetime.strptime(m.group(1), "%Y%m%d%H%M%S"),
                                original_source="dji_filename", raw=raw, sequence=sequence)
            except ValueError:
                notes.append("bad_dji_filename_date")
    for key, tz_key in _PRIORITY.get(device, _PRIORITY[Device.UNKNOWN]):
        dt, tz = parse_exif_datetime(exif.get(key))
        if dt is None:
            continue
        if tz is None and tz_key:
            tzv = exif.get(tz_key)
            tz = tzv if isinstance(tzv, str) and _TZ.match(tzv) else None
        return TimeInfo(original_local=dt, original_tz=tz, original_source=key, raw=raw, sequence=sequence,
                        notes=notes)
    return TimeInfo(raw=raw, notes=notes + ["no_usable_timestamp"], sequence=sequence)


def _note(t: TimeInfo, note: str) -> list[str]:
    return t.notes if note in t.notes else t.notes + [note]


def resolve_times(assets: list[MediaAsset], clock: ClockConfig) -> tuple[list[MediaAsset], list[dict]]:
    out: dict[str, MediaAsset] = {}
    for a in assets:
        t = a.time.model_copy(update={"notes": [n for n in a.time.notes
                                                if n not in ("unknown_timezone", "implausible_clock",
                                                             "group_changed_since_confirmation")]})
        if t.original_local is None:
            upd = {"needs_owner_confirmation": True, "applied": False, "corrected_utc": None,
                   "clock_group": None, "offset_seconds": None, "offset_method": "none", "offset_confidence": 0.0}
        elif t.original_local.year >= clock.plausible_min_year:
            tz = t.original_tz or clock.device_tz.get(a.device.value)
            if tz:
                upd = {"corrected_utc": _utc(t.original_local, tz), "applied": True, "offset_seconds": 0,
                       "offset_method": "none", "offset_confidence": 0.95 if t.original_tz else 0.9,
                       "needs_owner_confirmation": False, "clock_group": None}
            else:
                upd = {"corrected_utc": None, "applied": False, "needs_owner_confirmation": True,
                       "notes": _note(t, "unknown_timezone")}
        else:
            upd = {"corrected_utc": None, "applied": False, "needs_owner_confirmation": True,
                   "notes": _note(t, "implausible_clock"), "clock_group": None, "offset_seconds": None, "offset_method": "none", "offset_confidence": 0.0}
        out[a.asset_id] = a.model_copy(update={"time": t.model_copy(update=upd)})

    proposals = []
    dji = sorted((a for a in out.values() if a.device is Device.DJI_POCKET3 and a.time.sequence is not None
                  and a.time.original_local is not None and a.status is not AssetStatus.EXCLUDED
                  and a.kind is not AssetKind.SIDECAR),            # LRFs share their clip's sequence number
                 key=lambda a: (a.time.sequence, a.time.original_local, a.asset_id))
    groups, current, anchor = [], [], None
    for a in dji:
        if a.time.original_local.year < clock.plausible_min_year:
            if current and a.time.original_local < current[-1].time.original_local:
                groups.append((anchor, current))      # clock went backwards: a second reset
                current, anchor = [a], None
            else:
                current.append(a)
        else:
            if current:
                groups.append((anchor, current))
                current = []
            anchor = a
    if current:
        groups.append((anchor, current))

    tz = clock.device_tz.get(Device.DJI_POCKET3.value)
    for anchor, members in groups:
        first = members[0]
        gid = f"dji_pocket3:reset:{first.time.sequence:04d}"
        go = clock.group_offsets.get(gid)
        changed = go is not None and go.count is not None and go.count != len(members)
        if go is not None:
            offset, method = go.seconds, go.method
            conf = 0.0 if changed else (1.0 if go.method == "owner" else 0.9)
        elif anchor is not None:
            anchor_end = anchor.time.original_local + timedelta(seconds=anchor.duration or 0)
            offset = math.ceil((anchor_end - first.time.original_local).total_seconds())
            method, conf = "sequence_continuity_lower_bound", 0.3
        else:
            offset, method, conf = None, "none", 0.0
        applied = go is not None and not changed and tz is not None
        for m in members:
            corrected = _utc(m.time.original_local + timedelta(seconds=offset), tz) if applied else None
            notes = m.time.notes + (["group_changed_since_confirmation"]
                                    if changed and "group_changed_since_confirmation" not in m.time.notes else [])
            t = m.time.model_copy(update={"notes": notes, "clock_group": gid, "offset_seconds": offset, "offset_method": method,
                                          "offset_confidence": conf, "applied": applied, "corrected_utc": corrected,
                                          "needs_owner_confirmation": not applied})
            out[m.asset_id] = m.model_copy(update={"time": t})
        proposals.append({"group": gid, "first_seq": first.time.sequence, "last_seq": members[-1].time.sequence,
                          "count": len(members), "proposed_offset_seconds": offset, "method": method,
                          "confidence": conf, "anchor_seq": anchor.time.sequence if anchor else None,
                          "applied": applied,
                          "confirmed_count": go.count if go else None, "changed_since_confirmation": changed})
    return [out[a.asset_id] for a in assets], proposals
