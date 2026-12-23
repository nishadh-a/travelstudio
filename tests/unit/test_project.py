import pytest
import yaml

from travelstudio.core.project import SUBDIRS, ProjectPaths, create_project, load_config, resolve_project, save_config


def test_create_project_layout(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    root = create_project(name="Demo Trip", slug="demo-trip", inputs=[inp], projects_root=tmp_path / "p")
    for sub in SUBDIRS:
        assert (root / sub).is_dir()
    cfg = load_config(ProjectPaths(root).config)
    assert cfg.slug == "demo-trip" and cfg.inputs == [str(inp.resolve())]
    raw = yaml.safe_load(ProjectPaths(root).config.read_text())
    assert raw["privacy"]["cloud_vision"] is False


def test_refuses_existing(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    create_project(name="A", slug="a1", inputs=[inp], projects_root=tmp_path)
    with pytest.raises(FileExistsError):
        create_project(name="A", slug="a1", inputs=[inp], projects_root=tmp_path)


@pytest.mark.parametrize("slug", ["Bad Slug", "x", "../up", "-lead"])
def test_rejects_bad_slug(tmp_path, slug):
    with pytest.raises(ValueError):
        create_project(name="A", slug=slug, inputs=[tmp_path], projects_root=tmp_path)


def test_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_project(name="A", slug="ab", inputs=[tmp_path / "nope"], projects_root=tmp_path)


def test_save_config_roundtrip(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    root = create_project(name="A", slug="ab", inputs=[inp], projects_root=tmp_path / "p")
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.clock.device_tz["dji_pocket3"] = "+08:00"
    save_config(paths.config, cfg)
    assert load_config(paths.config).clock.device_tz == {"dji_pocket3": "+08:00"}


def test_resolve_project(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    inp.mkdir()
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "p"))
    root = create_project(name="A", slug="ab", inputs=[inp], projects_root=tmp_path / "p")
    assert resolve_project("ab") == root
    assert resolve_project(str(root)) == root
    with pytest.raises(FileNotFoundError):
        resolve_project("../x")
    with pytest.raises(ValueError):
        resolve_project("Bad Slug")


def test_create_project_rejects_input_inside_project(tmp_path):
    root = tmp_path / "p" / "ab"
    (root / "proxies").mkdir(parents=True)
    with pytest.raises(ValueError, match="overlap"):
        create_project(name="A", slug="ab", inputs=[root / "proxies"], projects_root=tmp_path / "p")


def test_create_project_rejects_project_inside_input(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        create_project(name="A", slug="ab", inputs=[tmp_path], projects_root=tmp_path / "p")
