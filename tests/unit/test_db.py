from travelstudio.catalog import db
from travelstudio.core.models import AssetKind, AssetStatus, MediaAsset, ProxyRecord

AID = "sha256:" + "b" * 64


def _asset(**kw):
    base = dict(asset_id=AID, paths=["/in/a.mp4"], size=5, kind=AssetKind.VIDEO, format="isobmff:isom")
    base.update(kw)
    return MediaAsset(**base)


def test_upsert_and_get(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.upsert_asset(conn, _asset())
    db.upsert_asset(conn, _asset(status=AssetStatus.EXCLUDED))
    got = db.get_asset(conn, AID)
    assert got.status is AssetStatus.EXCLUDED
    assert [a.asset_id for a in db.all_assets(conn)] == [AID]


def test_paths_and_offline(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.record_path(conn, "/in/a.mp4", AID, 5, 111)
    db.record_path(conn, "/in/b.mp4", AID, 5, 111)
    assert db.path_record(conn, "/in/a.mp4")["mtime_ns"] == 111
    assert db.mark_unseen_offline(conn, {"/in/a.mp4"}) == 1
    assert db.online_paths(conn, AID) == ["/in/a.mp4"]
    db.record_path(conn, "/in/b.mp4", AID, 5, 111)          # seen again -> online
    assert db.online_paths(conn, AID) == ["/in/a.mp4", "/in/b.mp4"]


def test_proxy_thumbs_errors_raw_private(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.put_proxy(conn, ProxyRecord(asset_id=AID, method="generated", path="/p.mp4", frame_count=3,
                                   recipe_version="proxy@1"))
    assert db.get_proxy(conn, AID).frame_count == 3
    db.put_thumbnail(conn, AID, "mid", "/t.jpg")
    assert db.thumbnails_for(conn, AID) == {"mid": "/t.jpg"}
    db.add_error(conn, "probe", AID, "/in/a.mp4", "boom")
    assert db.errors(conn)[0].message == "boom"
    db.put_raw_metadata(conn, AID, "exiftool", "13.64", {"EXIF:Make": "DJI"})
    assert db.get_raw_metadata(conn, AID, "exiftool") == {"EXIF:Make": "DJI"}
    db.put_private_gps(conn, AID, 48.8, 2.3, None)
    assert conn.execute("SELECT gps_lat FROM private_metadata").fetchone()[0] == 48.8


def test_wal_mode(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_raw_metadata_scrubs_location_keys(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.put_raw_metadata(conn, AID, "exiftool", "13", {"EXIF:Make": "Apple", "Composite:GPSLatitude": 1,
                                                      "QuickTime:LocationInformation": "x"})
    assert db.get_raw_metadata(conn, AID, "exiftool") == {"EXIF:Make": "Apple"}
    db.put_raw_metadata(conn, AID, "ffprobe", "8", {
        "format": {"tags": {"com.apple.quicktime.location.ISO6709": "+22+114/", "encoder": "e"}},
        "streams": [{"tags": {"location": "y", "handler_name": "h"}}]})
    assert db.get_raw_metadata(conn, AID, "ffprobe") == {
        "format": {"tags": {"encoder": "e"}}, "streams": [{"tags": {"handler_name": "h"}}]}


def test_tx_rolls_back_on_exception(tmp_path):
    import pytest
    conn = db.connect(tmp_path / "c.db")
    with pytest.raises(RuntimeError):
        with db.tx(conn):
            db.put_thumbnail(conn, AID, "mid", "/t.jpg")
            raise RuntimeError("x")
    assert db.thumbnails_for(conn, AID) == {}


def test_record_path_repoints_asset(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    other = "sha256:" + "c" * 64
    db.record_path(conn, "/in/a.mp4", AID, 5, 1)
    db.record_path(conn, "/in/a.mp4", other, 6, 2)
    assert db.path_record(conn, "/in/a.mp4")["asset_id"] == other
