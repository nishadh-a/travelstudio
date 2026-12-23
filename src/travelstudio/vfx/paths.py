from __future__ import annotations

import os
from pathlib import Path


def vfx_root() -> Path:
    """Data root for VFX Studio (registry, ledger, experiments). `TS_VFX_ROOT` overrides it (tests)."""
    p = Path(os.environ.get("TS_VFX_ROOT") or (Path.home() / "TravelStudio" / "vfx"))
    p.mkdir(parents=True, exist_ok=True)
    return p
