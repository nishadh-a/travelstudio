"""Photo pixel geometry from exiftool -n -G metadata (stored pixels + EXIF orientation)."""
from __future__ import annotations

_ROT = {1: (0, False), 2: (0, True), 3: (180, False), 4: (180, True),
        5: (90, True), 6: (90, False), 7: (270, True), 8: (270, False)}


def _int(v):
    try:
        n = int(str(v).split()[0])
        return n if n > 0 else None
    except (TypeError, ValueError, IndexError):
        return None


def photo_geometry(meta: dict) -> dict:
    w, h = _int(meta.get("EXIF:ExifImageWidth")), _int(meta.get("EXIF:ExifImageHeight"))
    if not (w and h):
        best = None
        for k, v in meta.items():
            if k.endswith(":ImageWidth"):
                hk = k[: -len("ImageWidth")] + "ImageHeight"
                cw, ch = _int(v), _int(meta.get(hk))
                if cw and ch and (best is None or cw * ch > best[0] * best[1]):
                    best = (cw, ch)
        if best is None:
            return {}
        w, h = best
    unknown = False
    if "EXIF:Orientation" in meta:
        o = _int(meta["EXIF:Orientation"])
        unknown = o not in _ROT
        rot, mirrored = _ROT.get(o, (0, False))
    else:
        rot, mirrored = 0, False
    dw, dh = (h, w) if rot in (90, 270) else (w, h)
    return {"width": w, "height": h, "rotation": rot, "display_width": dw, "display_height": dh, "mirrored": mirrored,
            "unknown_orientation": unknown}
