"""VFX tests never touch the real ~/TravelStudio/vfx: isolate TS_VFX_ROOT for the whole session (module/session
fixtures run before function-scoped monkeypatch). Tests may still override it per test."""
import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolated_vfx_root_session(tmp_path_factory):
    old = os.environ.get("TS_VFX_ROOT")
    os.environ["TS_VFX_ROOT"] = str(tmp_path_factory.getbasetemp() / "vfx_root")
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TS_VFX_ROOT", None)
        else:
            os.environ["TS_VFX_ROOT"] = old


@pytest.fixture(autouse=True)
def _a_protected_resolve_project(monkeypatch, request, tmp_path_factory):
    """These tests need one protected Resolve project; a real registry starts with none."""
    if request.module.__name__.endswith("test_resolve_vfx"):
        from travelstudio.vfx import protect
        monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path_factory.mktemp("vfx_root")))
        monkeypatch.setattr(protect, "DEFAULT_RESOLVE", ["Final_B"])
