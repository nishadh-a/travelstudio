import pytest

from travelstudio.core.models import Device
from travelstudio.ingest.device import detect_device


@pytest.mark.parametrize("exif,expected", [
    ({"QuickTime:Encoder": "DJI OsmoPocket3"}, Device.DJI_POCKET3),                         # DJI MP4 / LRF
    ({"EXIF:Make": "DJI", "EXIF:Model": "PP-101", "EXIF:UniqueCameraModel": "DJI PP-101 OsmoPocket3"},
     Device.DJI_POCKET3),                                                                   # DJI JPG
    ({"QuickTime:Make": "Apple", "QuickTime:Model": "iPhone 13 Pro"}, Device.IPHONE),       # iPhone MOV
    ({"EXIF:Make": "Apple", "EXIF:Model": "iPhone 13 Pro"}, Device.IPHONE),                 # iPhone HEIC
    ({"EXIF:Make": "Canon", "EXIF:Model": "Canon EOS R7"}, Device.CANON_R7),                # CR3 / MP4
    ({"QuickTime:Model": "Ray-Ban Meta Smart Glasses"}, Device.META_GLASSES),               # Meta MOV
    ({"EXIF:Make": "Meta AI", "EXIF:Model": "Ray-Ban Meta Smart Glasses"}, Device.META_GLASSES),
    ({"QuickTime:Encoder": "Lavf62.3.100"}, Device.UNKNOWN),
    ({}, Device.UNKNOWN),
])
def test_detect_device(exif, expected):
    assert detect_device(exif) is expected
