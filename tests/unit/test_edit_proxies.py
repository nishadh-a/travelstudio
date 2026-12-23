"""M3 T1: `role: edit` proxies (hlg2sdr@3 by default) live beside, and never disturb, the M2 analysis proxies."""
import hashlib
import json
import pytest
from typer.testing import CliRunner

from travelstudio.catalog import db
from travelstudio.cli.main import app
from travelstudio.color.hlg_lut import cube_bytes
from travelstudio.core.models import ColorInfo, ProxyRecord
from travelstudio.core.project import ProjectPaths
from travelstudio.ingest.pipeline import (EDIT_PROXY_RECIPE, _proxy_identity, build_edit_proxies, edit_inputs_hash,
                                          edit_proxy_for, ingest, resolve_proxy_path)
from travelstudio.ingest.probe import parse_streams, primary_video, run_ffprobe
from travelstudio.ingest.proxy import wants_edit_transform

from tests.unit.test_pipeline import _project

AID = "sha256:" + "a" * 64


def _color(**kw):
    return ColorInfo(**{"confidence": 0.9, "method": "stream_tags", **kw})


def _rec(**kw):
    base = dict(asset_id=AID, method="generated", path="/p.mp4", frame_count=3, recipe_version="proxy@1")
    return ProxyRecord(**{**base, **kw})


def test_old_proxy_rows_load_as_analysis(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    m1_row = json.dumps({"schema_version": "1.0.0", "asset_id": AID, "method": "generated", "source_asset_id": None,
                         "path": "/p.mp4", "transform": "hlg2sdr@1", "checks": {}, "frame_count": 3,
                         "recipe_version": "proxy@1"})
    conn.execute("INSERT INTO proxies(asset_id, data) VALUES (?,?)", (AID, m1_row))
    assert db.get_proxy(conn, AID).transform == "hlg2sdr@1"
    assert db.get_proxy(conn, AID, role="analysis") == db.get_proxy(conn, AID)
    assert db.get_proxy(conn, AID, role="edit") is None


def test_migration_5_adds_edit_proxies_and_keeps_analysis_rows(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.put_proxy(conn, _rec(transform="hlg2sdr@1"))
    before = [tuple(r) for r in conn.execute("SELECT * FROM proxies")]
    conn.execute("DROP TABLE edit_proxies")
    conn.execute("UPDATE meta SET value='4' WHERE key='db_version'")    # an M2 catalog
    assert db.migrate(conn) == db.DB_VERSION >= 5                         # 5 = edit_proxies; later steps follow
    assert db.migrate(conn) == db.DB_VERSION                             # idempotent
    assert {r[1] for r in conn.execute("PRAGMA table_info(edit_proxies)")} == {"asset_id", "data"}
    assert [tuple(r) for r in conn.execute("SELECT * FROM proxies")] == before


def test_roles_are_stored_separately_and_analysis_row_untouched(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.put_proxy(conn, _rec(transform="hlg2sdr@1"))
    before = conn.execute("SELECT data FROM proxies WHERE asset_id=?", (AID,)).fetchone()["data"]
    db.put_proxy(conn, _rec(path="/edit.mp4", transform="hlg2sdr@2", recipe_version=EDIT_PROXY_RECIPE), role="edit")
    assert conn.execute("SELECT data FROM proxies WHERE asset_id=?", (AID,)).fetchone()["data"] == before
    assert db.get_proxy(conn, AID).transform == "hlg2sdr@1"
    assert db.get_proxy(conn, AID, role="edit").transform == "hlg2sdr@2"
    with pytest.raises(ValueError):
        db.put_proxy(conn, _rec(), role="master")
    with pytest.raises(ValueError):
        db.get_proxy(conn, AID, role="master")


def test_proxy_identity_unchanged_for_m2_hashes():
    """Analysis job hashes (shots, speech, thumbs) include _proxy_identity: it must not change shape in M3."""
    assert _proxy_identity(_rec(transform="hlg2sdr@1")) == {
        "schema_version": "1.0.0", "asset_id": AID, "method": "generated", "source_asset_id": None,
        "transform": "hlg2sdr@1", "checks": {}, "frame_count": 3, "recipe_version": "proxy@1"}


@pytest.mark.parametrize("color, expected", [
    (_color(classification="hlg_bt2020", hdr_format="hlg"), True),
    (_color(classification="hlg_bt2020", hdr_format="dolby_vision_p8_hlg"), True),
    (_color(classification="sdr_bt709", hdr_format="sdr"), False),
    (_color(classification="dji_normal_rec709_10bit", hdr_format="sdr", bit_depth=10,
               ambiguity_flags=["10bit_bt709_possible_log"]), False),
    (_color(classification="unknown"), False),
    (_color(classification="unknown", hdr_format="hlg"), False),   # unclassified: never transformed
    (_color(classification="pq_bt2020", hdr_format="pq"), False),
    (None, False),
])
def test_only_hlg_classified_clips_get_the_edit_transform(color, expected):
    assert wants_edit_transform(color) is expected


def test_edit_inputs_hash_includes_recipe_version_and_cube_digest():
    color = _color(classification="hlg_bt2020", hdr_format="hlg")
    h = edit_inputs_hash(color, 30, "hlg2sdr@2", "d1")
    assert h == edit_inputs_hash(color, 30, "hlg2sdr@2", "d1")
    assert h != edit_inputs_hash(color, 30, "hlg2sdr@3", "d1")
    assert h != edit_inputs_hash(color, 31, "hlg2sdr@2", "d1")
    assert h != edit_inputs_hash(color, 30, "hlg2sdr@2", "d2")      # cube content is part of the inputs


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _snapshot(conn, videos):
    rows = [tuple(r) for r in conn.execute("SELECT asset_id, data FROM proxies ORDER BY asset_id")]
    jobs = [tuple(r) for r in conn.execute("SELECT * FROM jobs WHERE stage='proxy' ORDER BY job_key")]
    files, frame_inputs = {}, {}
    for a in videos:
        rec = db.get_proxy(conn, a.asset_id)
        p = resolve_proxy_path(conn, rec)
        files[a.asset_id] = _sha(p)
        # what M2 frame extraction reads
        frame_inputs[a.asset_id] = (str(p), json.dumps(_proxy_identity(rec), sort_keys=True))
    return rows, jobs, files, frame_inputs


def test_build_edit_proxies_leaves_analysis_untouched(tmp_path, media):
    root, _ = _project(tmp_path, media)
    ingest(root)
    paths = ProjectPaths(root)
    conn = db.connect(paths.db)
    by = {a.paths[0].split("/")[-1]: a for a in db.all_assets(conn)}
    iph, canon, dji = by["IMG_0001.MOV"], by["081A0001.MP4"], by["DJI_20250313110519_0137_D.MP4"]
    unknown = by["DJI_20250313110600_0138_D.MP4"]
    db.upsert_asset(conn, unknown.model_copy(update={"color": _color(classification="unknown")}))
    videos = [iph, canon, dji, unknown]
    before = _snapshot(conn, videos)

    rep = build_edit_proxies(root)
    assert rep.built == 1 and rep.failed == 0
    with_analysis = sum(1 for a in db.all_assets(conn) if a.kind.value == "video" and a.status.value == "ok"
                        and db.get_proxy(conn, a.asset_id) is not None and not wants_edit_transform(a.color))
    assert rep.reused_analysis == with_analysis >= 3

    assert _snapshot(conn, videos) == before                      # rows, files, jobs, frame-extraction inputs
    edit = db.get_proxy(conn, iph.asset_id, role="edit")
    assert edit.transform == "hlg2sdr@3" and edit.method == "generated" and edit.recipe_version == EDIT_PROXY_RECIPE
    assert edit.frame_count == iph.frame_count
    ep = resolve_proxy_path(conn, edit)
    assert ep.parent == paths.proxies / "edit" and ep.exists()
    v = primary_video(parse_streams(run_ffprobe(ep)))
    assert v.frame_count == iph.frame_count and v.color_transfer == "bt709" and v.color_primaries == "bt709"
    assert _sha(ep) != _sha(resolve_proxy_path(conn, db.get_proxy(conn, iph.asset_id)))   # a different look (@3)
    assert sorted(p.name for p in (paths.proxies / "edit").iterdir()) == [ep.name]   # no partials, no SDR copies

    assert edit_proxy_for(conn, iph) == edit
    for a in (canon, dji):
        assert db.get_proxy(conn, a.asset_id, role="edit") is None
        assert edit_proxy_for(conn, a) == db.get_proxy(conn, a.asset_id)            # SDR/DJI reuse analysis proxy
    unknown_now = db.get_asset(conn, unknown.asset_id)
    assert db.get_proxy(conn, unknown.asset_id, role="edit") is None
    assert edit_proxy_for(conn, unknown_now) == db.get_proxy(conn, unknown.asset_id)

    again = build_edit_proxies(root)                               # idempotent: job runner skips
    assert again.built == 0 and again.skipped == 1 and again.failed == 0
    assert _snapshot(conn, videos) == before

    lut = paths.cache / "luts" / "hlg2sdr@3.cube"                   # a stale/corrupt cube on disk is regenerated
    lut.write_text("TITLE \"hlg2sdr@3\"\nLUT_3D_SIZE 2\n")         # ... and its digest re-runs the job
    third = build_edit_proxies(root)
    assert lut.read_bytes() == cube_bytes(lut_id="hlg2sdr@3")
    assert third.built == 0 and third.skipped == 1                 # same bytes as before -> same hash -> skip
    assert (paths.cache / "luts" / "hlg2sdr@1.cube").read_bytes() == cube_bytes()   # @1 cube left alone
    assert _snapshot(conn, videos) == before


def test_reused_analysis_counts_only_videos_with_analysis_proxy(tmp_path, media):
    root, _ = _project(tmp_path, media, name="p2")
    ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    sdr = [a for a in db.all_assets(conn) if a.kind.value == "video" and a.status.value == "ok"
           and not wants_edit_transform(a.color)]
    conn.execute("DELETE FROM proxies WHERE asset_id=?", (sdr[0].asset_id,))
    rep = build_edit_proxies(root)
    assert rep.reused_analysis == len(sdr) - 1


def test_edit_proxy_for_falls_back_on_stale_or_missing_edit_proxy(tmp_path, caplog):
    from travelstudio.core.models import AssetKind, Device, MediaAsset
    conn = db.connect(tmp_path / "c.db")
    a = MediaAsset(asset_id=AID, paths=["/x.mov"], size=1, kind=AssetKind.VIDEO, format="isobmff",
                   device=Device.IPHONE, color=_color(classification="hlg_bt2020", hdr_format="hlg"))
    analysis_file, edit_file = tmp_path / "a.mp4", tmp_path / "e.mp4"
    analysis_file.write_bytes(b"a")
    edit_file.write_bytes(b"e")
    db.put_proxy(conn, _rec(path=str(analysis_file), transform="hlg2sdr@1"))
    good = _rec(path=str(edit_file), transform="hlg2sdr@3", recipe_version=EDIT_PROXY_RECIPE)
    db.put_proxy(conn, good, role="edit")
    assert edit_proxy_for(conn, a) == good
    for stale in ("hlg2sdr@1", "hlg2sdr@2"):                                               # @2 rows predate @3
        db.put_proxy(conn, good.model_copy(update={"transform": stale}), role="edit")
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert edit_proxy_for(conn, a).path == str(analysis_file)
        assert "stale" in caplog.text
    db.put_proxy(conn, good, role="edit")
    edit_file.unlink()                                                                      # file gone
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert edit_proxy_for(conn, a).path == str(analysis_file)
    assert "missing" in caplog.text


def test_edit_proxy_for_without_any_proxy(tmp_path):
    from travelstudio.core.models import AssetKind, Device, MediaAsset
    conn = db.connect(tmp_path / "c.db")
    a = MediaAsset(asset_id=AID, paths=["/x.mov"], size=1, kind=AssetKind.VIDEO, format="isobmff",
                   device=Device.IPHONE, color=_color(classification="hlg_bt2020", hdr_format="hlg"))
    assert edit_proxy_for(conn, a) is None
    db.put_proxy(conn, _rec(transform="hlg2sdr@1"))
    assert edit_proxy_for(conn, a).transform == "hlg2sdr@1"         # HLG not yet re-proxied: falls back to analysis


def test_cli_proxies_role_edit(tmp_path, media, monkeypatch):
    monkeypatch.setenv("TS_PROJECTS_ROOT", str(tmp_path / "projects"))
    root, _ = _project(tmp_path, media, name="cli-edit")
    ingest(root)
    runner = CliRunner()
    r = runner.invoke(app, ["proxies", "--project", "cli-edit", "--role", "edit"])
    assert r.exit_code == 0, r.output
    assert "edit proxies" in r.output and "built 1" in r.output
    for bad in ("analysis", "master"):
        r = runner.invoke(app, ["proxies", "--project", "cli-edit", "--role", bad])
        assert r.exit_code == 1 and "Traceback" not in r.output


# ---- per-clip hlg2sdr@1 pin (plan T1 last bullet / R4) -------------------------------------------------------
def test_config_color_pins_default_validated_and_old_yaml_loads(tmp_path):
    from pydantic import ValidationError

    from travelstudio.core.config import ProjectConfig
    old = ProjectConfig.model_validate({"name": "x", "slug": "xx", "inputs": ["/in"]})     # pre-M3 project.yaml
    assert old.color.edit_lut_pins == {}
    ok = ProjectConfig.model_validate({"name": "x", "slug": "xx", "inputs": ["/in"],
                                       "color": {"edit_lut_pins": {"IMG_1729.MOV": "hlg2sdr@1"}}})
    assert ok.color.edit_lut_pins == {"IMG_1729.MOV": "hlg2sdr@1"}
    for bad in ("dlog2rec709@1", "hlg2sdr@9", ""):
        with pytest.raises(ValidationError):
            ProjectConfig.model_validate({"name": "x", "slug": "xx", "inputs": ["/in"],
                                          "color": {"edit_lut_pins": {"IMG_1729.MOV": bad}}})


def _pin(root, key):
    from travelstudio.core.project import load_config, save_config
    paths = ProjectPaths(root)
    cfg = load_config(paths.config)
    cfg.color.edit_lut_pins = {key: "hlg2sdr@1"}
    save_config(paths.config, cfg)
    assert load_config(paths.config).color.edit_lut_pins == {key: "hlg2sdr@1"}   # round-trips through YAML


@pytest.mark.parametrize("by", ["filename", "asset_id"])
def test_pinned_clip_is_skipped_and_resolves_to_analysis(tmp_path, media, by, caplog):
    from travelstudio.core.project import load_config
    root, _ = _project(tmp_path, media, name=f"pin-{by.replace('_', '-')}")
    ingest(root)
    paths = ProjectPaths(root)
    conn = db.connect(paths.db)
    iph = next(a for a in db.all_assets(conn) if a.paths and a.paths[0].endswith("IMG_0001.MOV"))
    _pin(root, "IMG_0001.MOV" if by == "filename" else iph.asset_id)
    rep = build_edit_proxies(root)
    assert rep.built == 0 and rep.pinned == 1 and rep.failed == 0
    assert db.get_proxy(conn, iph.asset_id, role="edit") is None
    pins = load_config(paths.config).color.edit_lut_pins
    with caplog.at_level("WARNING"):
        assert edit_proxy_for(conn, iph, pins=pins) == db.get_proxy(conn, iph.asset_id)
    assert "stale" not in caplog.text and "missing" not in caplog.text


def test_pin_added_after_build_removes_nothing(tmp_path, media, caplog):
    from travelstudio.core.project import load_config
    root, _ = _project(tmp_path, media, name="pin-late")
    ingest(root)
    paths = ProjectPaths(root)
    conn = db.connect(paths.db)
    iph = next(a for a in db.all_assets(conn) if a.paths and a.paths[0].endswith("IMG_0001.MOV"))
    assert build_edit_proxies(root).built == 1
    edit = db.get_proxy(conn, iph.asset_id, role="edit")
    _pin(root, "IMG_0001.MOV")
    rep = build_edit_proxies(root)
    assert rep.pinned == 1 and rep.built == 0
    assert db.get_proxy(conn, iph.asset_id, role="edit") == edit and resolve_proxy_path(conn, edit).exists()
    pins = load_config(paths.config).color.edit_lut_pins
    with caplog.at_level("WARNING"):
        assert edit_proxy_for(conn, iph, pins=pins) == db.get_proxy(conn, iph.asset_id)   # pin wins, quietly
        assert edit_proxy_for(conn, iph) == edit                                           # unpinned: @2
    assert caplog.text == ""
