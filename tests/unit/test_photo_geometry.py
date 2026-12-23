from travelstudio.ingest.photo_geometry import photo_geometry


def test_exif_dims_and_rotation():
    g = photo_geometry({"EXIF:ExifImageWidth": 4032, "EXIF:ExifImageHeight": 3024, "EXIF:Orientation": 6})
    assert (g["width"], g["height"], g["rotation"]) == (4032, 3024, 90)
    assert (g["display_width"], g["display_height"]) == (3024, 4032) and not g["mirrored"]


def test_falls_back_to_largest_image_width_key():
    g = photo_geometry({"File:ImageWidth": 160, "File:ImageHeight": 120,
                        "MakerNotes:ImageWidth": 6960, "MakerNotes:ImageHeight": 4640})
    assert (g["width"], g["height"], g["rotation"]) == (6960, 4640, 0)


def test_mirrored_orientation_flagged():
    g = photo_geometry({"EXIF:ExifImageWidth": 10, "EXIF:ExifImageHeight": 20, "EXIF:Orientation": 5})
    assert g["rotation"] == 90 and g["mirrored"]


def test_missing_dims_returns_empty():
    assert photo_geometry({"EXIF:Orientation": 1}) == {}


def test_pipeline_sets_jpeg_dims(tmp_path, media):
    from tests.unit.test_pipeline import _project
    from travelstudio.catalog import db
    from travelstudio.core.models import AssetKind
    from travelstudio.core.project import ProjectPaths
    from travelstudio.ingest.pipeline import ingest
    root, _ = _project(tmp_path, media)
    ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    jpg = [a for a in db.all_assets(conn) if a.kind is AssetKind.PHOTO and a.paths[0].endswith("IMG_0002.JPG")][0]
    assert (jpg.width, jpg.height) == (64, 48)


def test_unknown_orientation_values():
    for o in (9, "Rotate 90 CW", 0):
        g = photo_geometry({"EXIF:ExifImageWidth": 10, "EXIF:ExifImageHeight": 20, "EXIF:Orientation": o})
        assert g["rotation"] == 0 and g["unknown_orientation"] and not g["mirrored"]
    g = photo_geometry({"EXIF:ExifImageWidth": 10, "EXIF:ExifImageHeight": 20})
    assert g["rotation"] == 0 and not g["unknown_orientation"]


def test_zero_dims_return_empty():
    assert photo_geometry({"EXIF:ExifImageWidth": 0, "EXIF:ExifImageHeight": 0}) == {}
    assert photo_geometry({"EXIF:ExifImageWidth": -5, "EXIF:ExifImageHeight": 10}) == {}


def test_second_ingest_leaves_jpeg_unchanged(tmp_path, media):
    from tests.unit.test_pipeline import _project
    from travelstudio.catalog import db
    from travelstudio.core.project import ProjectPaths
    from travelstudio.ingest.pipeline import ingest
    root, _ = _project(tmp_path, media)
    ingest(root)
    conn = db.connect(ProjectPaths(root).db)
    before = {a.asset_id: a for a in db.all_assets(conn) if a.paths[0].endswith("IMG_0002.JPG")}
    ingest(root)
    after = {a.asset_id: a for a in db.all_assets(db.connect(ProjectPaths(root).db)) if a.paths[0].endswith("IMG_0002.JPG")}
    assert before and before == after
