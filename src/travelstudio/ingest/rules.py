"""Exclusions and review flags. Owner `exclude` always wins; `include` only overrides default exclusions."""
from __future__ import annotations

import re
from fnmatch import fnmatch
from pathlib import Path

from travelstudio.core.config import ProjectConfig
from travelstudio.core.models import AssetKind, AssetStatus, Device, MediaAsset

_AI_GENERATED = re.compile(r"generated", re.I)
_MEDIA = {AssetKind.VIDEO, AssetKind.PHOTO, AssetKind.ANIMATION}


def apply_rules(asset: MediaAsset, cfg: ProjectConfig) -> MediaAsset:
    names = [Path(p).name for p in asset.paths]
    flags = list(asset.flags)
    status, reason = asset.status, asset.status_reason
    if status is AssetStatus.EXCLUDED and "excluded_by_rule" in flags:   # re-evaluate from scratch
        status, reason = AssetStatus.OK, None
        flags.remove("excluded_by_rule")

    def flag(f):
        if f not in flags:
            flags.append(f)

    included = any(fnmatch(n, g) for n in names for g in cfg.include)
    if asset.device is Device.UNKNOWN and asset.kind in _MEDIA:
        flag("needs_owner_review")
    if any(_AI_GENERATED.search(n) for n in names):
        flag("possible_ai_generated")
        if not included and status is AssetStatus.OK:
            status, reason = AssetStatus.EXCLUDED, "possible AI-generated (excluded by default; owner may include)"
            flag("excluded_by_rule")
    for rule in cfg.exclude:
        if any(fnmatch(n, rule.name_glob) for n in names):
            status, reason = AssetStatus.EXCLUDED, rule.reason
            flag("excluded_by_rule")
    return asset.model_copy(update={"flags": flags, "status": status, "status_reason": reason})
