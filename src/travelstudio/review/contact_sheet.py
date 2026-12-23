"""Static HTML contact sheet."""
from __future__ import annotations

import html
import os
import urllib.parse
from pathlib import Path

from travelstudio.core.atomic import atomic_output
from travelstudio.core.models import MediaAsset

_CSS = """body{font:13px -apple-system,sans-serif;margin:16px;background:#111;color:#ddd}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px}
.c{background:#1d1d1d;border-radius:6px;padding:6px}.c img{width:100%;height:180px;object-fit:contain;background:#000}
.s-excluded{opacity:.45}.s-error{outline:2px solid #c33}.f{color:#e9a23b}.m{color:#999;font-size:11px}"""


def write_contact_sheet(assets: list[MediaAsset], thumbs: dict[str, dict[str, str]], out: Path, title: str) -> Path:
    out = Path(out)
    cards = []
    for a in sorted(assets, key=lambda x: (x.time.corrected_utc is None, str(x.time.corrected_utc or x.time.original_local), x.paths[0] if x.paths else "")):
        t = thumbs.get(a.asset_id, {})
        img = t.get("mid") or t.get("photo") or t.get("first")
        img_html = f'<img src="{html.escape(urllib.parse.quote(os.path.relpath(img, out.parent).replace(os.sep, "/")), quote=True)}" loading="lazy">' if img else "<div>no preview</div>"
        name = html.escape(Path(a.paths[0]).name if a.paths else a.asset_id)
        meta = [a.device.value, a.kind.value, a.format]  # escaped when joined below
        if a.duration:
            meta.append(f"{a.duration:.1f}s")
        if a.rate:
            meta.append(f"{float(a.rate):.3f}fps" + (" VFR" if a.vfr else ""))
        if a.color:
            meta.append(a.color.classification)
        when = a.time.corrected_utc.isoformat() if a.time.corrected_utc else f"unplaced ({a.time.original_local})"
        flags = a.flags + (a.color.ambiguity_flags if a.color else [])
        flags_html = '<div class="f">' + html.escape(", ".join(flags)) + "</div>" if flags else ""
        cards.append(
            f'<div class="c s-{html.escape(a.status.value)}">{img_html}<div><b>{name}</b></div>'
            f'<div class="m">{html.escape(" · ".join(meta))}</div><div class="m">{html.escape(when)}</div>'
            f'<div class="m">status: {html.escape(a.status.value)}{(" — " + html.escape(a.status_reason)) if a.status_reason else ""}</div>'
            f'{flags_html}</div>')
    doc = (f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>{_CSS}</style>"
           f"<h1>{html.escape(title)} — {len(assets)} assets</h1><div class='grid'>{''.join(cards)}</div>")
    with atomic_output(out) as tmp:
        tmp.write_text(doc, encoding="utf-8")
    return out
