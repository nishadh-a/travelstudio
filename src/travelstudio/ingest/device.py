"""Device detection from per-file metadata only, never from filenames or grouping."""
from travelstudio.core.models import Device


def detect_device(exif: dict) -> Device:
    encoder = str(exif.get("QuickTime:Encoder", ""))
    make = str(exif.get("EXIF:Make") or exif.get("QuickTime:Make") or "")
    model = str(exif.get("EXIF:Model") or exif.get("QuickTime:Model") or "")
    unique = str(exif.get("EXIF:UniqueCameraModel", ""))
    if "OsmoPocket3" in encoder or "OsmoPocket3" in unique or (make == "DJI" and model == "PP-101"):
        return Device.DJI_POCKET3
    if make == "Apple" and model.startswith("iPhone"):
        return Device.IPHONE
    if model == "Canon EOS R7":
        return Device.CANON_R7
    if "Ray-Ban Meta" in model:
        return Device.META_GLASSES
    return Device.UNKNOWN
