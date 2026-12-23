from pathlib import Path

from travelstudio.vfx.paths import vfx_root


def test_vfx_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "v"))
    assert vfx_root() == tmp_path / "v"
    assert (tmp_path / "v").is_dir()


def test_vfx_root_default(tmp_path, monkeypatch):
    # HOME is redirected so the default branch (which mkdirs) never touches the real ~/TravelStudio/vfx.
    monkeypatch.delenv("TS_VFX_ROOT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert Path.home() == tmp_path
    assert vfx_root() == tmp_path / "TravelStudio" / "vfx"
