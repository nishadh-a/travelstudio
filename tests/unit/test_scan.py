import hashlib

from travelstudio.core.models import AssetKind
from travelstudio.ingest.hashing import sha256_file
from travelstudio.ingest.scan import iter_files, pair_sidecars, sniff


def test_iter_files_skips_junk(media):
    names = [e.path.name for e in iter_files([media["_dir"]], settle_seconds=0)]
    assert ".DS_Store" not in names and "IMG_0002.JPG" in names
    assert names == sorted(names)


def test_sniff(media):
    assert sniff(media["dji"])[0] is AssetKind.VIDEO
    assert sniff(media["iphone_hlg"])[0] is AssetKind.VIDEO
    assert sniff(media["jpeg"]) == (AssetKind.PHOTO, "jpeg")
    assert sniff(media["gif"]) == (AssetKind.ANIMATION, "gif")
    assert sniff(media["aae"]) == (AssetKind.SIDECAR, "xml")


def test_sniff_by_content_not_extension(tmp_path, media):
    disguised = tmp_path / "photo.MP4"
    disguised.write_bytes(media["jpeg"].read_bytes())
    assert sniff(disguised) == (AssetKind.PHOTO, "jpeg")


def test_pair_sidecars(media):
    paths = [e.path for e in iter_files([media["_dir"]], settle_seconds=0)]
    pairs = pair_sidecars(paths)
    assert pairs[str(media["dji_lrf"])] == str(media["dji"])
    assert pairs[str(media["aae"])] == str(media["jpeg"])


def test_sha256(media):
    expected = "sha256:" + hashlib.sha256(media["jpeg"].read_bytes()).hexdigest()
    assert sha256_file(media["jpeg"]) == expected


def test_aae_pairs_with_still_not_live_mov(tmp_path):
    for n in ["IMG_O0005.AAE", "IMG_0005.HEIC", "IMG_0005.MOV"]:
        (tmp_path / n).write_bytes(b"")
    pairs = pair_sidecars(sorted(tmp_path.iterdir()))
    assert pairs[str(tmp_path / "IMG_O0005.AAE")] == str(tmp_path / "IMG_0005.HEIC")


def test_aae_lowercase_and_missing_primary(tmp_path):
    for n in ["img_o0006.aae", "IMG_0006.JPG", "IMG_O0007.AAE"]:
        (tmp_path / n).write_bytes(b"")
    pairs = pair_sidecars(sorted(tmp_path.iterdir()))
    assert pairs[str(tmp_path / "img_o0006.aae")] == str(tmp_path / "IMG_0006.JPG")
    assert str(tmp_path / "IMG_O0007.AAE") not in pairs


def test_sniff_headers(tmp_path):
    cases = [
        (b"\0\0\0\x18ftypcrx \0\0\0\0", (AssetKind.PHOTO, "cr3")),
        (b"\0\0\0\x18ftypheic\0\0\0\0", (AssetKind.PHOTO, "heif")),
        (b"\0\0\0\x18ftypavif\0\0\0\0", (AssetKind.PHOTO, "heif")),
        (b"\0\0\0\x18ftypqt  \0\0\0\0", (AssetKind.VIDEO, "isobmff:qt")),
        (b"\0\0\0\x08wide\0\0\0\0\0\0\0\0", (AssetKind.VIDEO, "quicktime")),
    ]
    for i, (head, want) in enumerate(cases):
        f = tmp_path / f"h{i}.bin"
        f.write_bytes(head)
        assert sniff(f) == want


def test_iter_files_dedupes_overlapping_roots(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.jpg").write_bytes(b"x")
    names = [e.path for e in iter_files([tmp_path, tmp_path / "sub"], settle_seconds=0)]
    assert len(names) == len(set(names)) == 1


def test_iter_files_settle_window(tmp_path):
    import os
    import time
    fresh, old = tmp_path / "fresh.MP4", tmp_path / "old.MP4"
    fresh.write_bytes(b"x")
    old.write_bytes(b"x")
    t = time.time() - 3600
    os.utime(old, (t, t))
    assert [e.path.name for e in iter_files([tmp_path], settle_seconds=60)] == ["old.MP4"]
    assert [e.path.name for e in iter_files([tmp_path], settle_seconds=0)] == ["fresh.MP4", "old.MP4"]
    assert [e.path.name for e in iter_files([tmp_path])] == ["old.MP4"]   # default is SETTLE_SECONDS


def test_iter_files_survives_vanishing_file(tmp_path, monkeypatch):
    from pathlib import Path
    (tmp_path / "keep.MP4").write_bytes(b"x")
    (tmp_path / "gone.MP4").write_bytes(b"x")
    real_stat = Path.stat

    def flaky(self, *a, **kw):
        if self.name == "gone.MP4":
            raise FileNotFoundError(self)
        return real_stat(self, *a, **kw)

    monkeypatch.setattr(Path, "stat", flaky)
    assert [e.path.name for e in iter_files([tmp_path], settle_seconds=0)] == ["keep.MP4"]
