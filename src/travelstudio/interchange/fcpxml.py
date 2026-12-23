"""Our own FCPXML 1.10 writer for the subset TravelStudio uses (plan T12).

Why not the OTIO adapter: otio-fcpx-xml-adapter 1.0.0 writes `frameDuration=""` at 30000/1001 and cannot read back
mixed rates. This writer consumes the same export layout as the OTIO writer
(`otio_export.plan_layout`), so both files describe one edit.

Structure:
- resources: the sequence format (`frameDuration="1001/30000s"`, 1920x1080), one format per source (rate, size) -
  29.97, 30, 25, a VFR clip's nominal rate, 120 - so mixed rates are expressed per asset; still formats carry no
  frameDuration; one asset per ORIGINAL file (`media-rep kind="original-media"`, percent-encoded file:// URL) plus one
  per pre-rendered move clip; the Cross Dissolve effect.
- spine (primary storyline) = export V1 (background-plate layer, `adjust-conform type="fill"`, or gaps).
- connected storylines anchored to the first spine item, one per other layer: lane 1 = V2 (fit / move clip),
  lane 2 = V3 (original photos, enabled=0), lane -n = An (audio, `srcEnable="audio"`, adjust-volume for gain/mute).
  Children of a connected storyline are offset in the PARENT's local time (FCP's convention: the storyline offset =
  the parent's start, the first child's offset = the same value).
- times are exact rational seconds (`n/ds`): offset/duration on the 1001/30000 grid, `start` = src_in / src_rate.
  Rate mismatches carry `conform-rate scaleEnabled="0"` (realtime cadence); non-realtime modes and VFR realtime a
  linear `timeMap` from src_in to src_out over the record duration.
- markers: on the spine item that contains them (local time = start + offset into the item); 1 frame long.

`self_check` re-parses the XML and verifies contiguity, durations against the EDL layout, and that every ref resolves.
`dtd_validate` runs xmllint against a LOCAL FCPXML 1.10 DTD when one exists (never downloads one: `--nonet`).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Optional

from travelstudio.core.atomic import atomic_output
from travelstudio.interchange.capabilities import CapabilityLog
from travelstudio.interchange.otio_export import (ExportError, ExportInputs, Item, Layout, Media, plan_layout,
                                                  url_to_path)

FCPXML_VERSION = "1.10"
WRITER_VERSION = "fcpxml_writer@1"
MD_EDIT_ID = "com.travelstudio.edit_id"
MD_ROLE = "com.travelstudio.role"
MD_ASSET_ID = "com.travelstudio.asset_id"
MD_DECISION = "com.travelstudio.decision"
MD_KIND = "com.travelstudio.media_kind"
DISSOLVE_UID = "FxPlug:4731E73A-8DAC-4113-9A30-AE85B1761265"      # FCP's Cross Dissolve
MUTE_DB = "-96dB"
# A local DTD only; nothing is ever fetched. TRAVELSTUDIO_FCPXML_DTD may name one explicitly.
DTD_CANDIDATES: tuple[str, ...] = (
    "/Applications/Final Cut Pro.app/Contents/Frameworks/Interchange.framework/Versions/A/Resources/"
    "FCPXMLv1_10.dtd",
)
_STORY = ("asset-clip", "gap")


def ftime(x: Fraction) -> str:
    """Exact rational seconds: '0s', '2s', '1001/30000s'."""
    x = Fraction(x)
    if x.denominator == 1:
        return f"{x.numerator}s"
    return f"{x.numerator}/{x.denominator}s"


def ptime(s: str) -> Fraction:
    if not s or not s.endswith("s"):
        raise ValueError(f"bad FCPXML time {s!r}")
    return Fraction(s[:-1])


def _frame_duration(rate: Optional[Fraction]) -> Optional[str]:
    return None if rate is None else ftime(1 / Fraction(rate))


class _Resources:
    def __init__(self, layout: Layout):
        tl = layout.timeline
        self.layout = layout
        self.seq_key = (_frame_duration(tl.rate), tl.width, tl.height)
        media: dict[str, Media] = {}
        for items in layout.tracks.values():
            for it in items:
                if not it.is_gap:
                    media.setdefault(self.media_key(it.media), it.media)
        self.media = dict(sorted(media.items()))
        fkeys = {self.format_key(m) for m in self.media.values()} - {self.seq_key}
        keys = [self.seq_key] + sorted(fkeys, key=lambda k: (k[0] or "", k[1], k[2]))
        self.format_ids = {k: f"r{i + 1}" for i, k in enumerate(keys)}
        n = len(keys)
        self.asset_ids = {k: f"r{n + i + 1}" for i, k in enumerate(self.media)}
        self.effect_id = f"r{n + len(self.media) + 1}" if layout.cuts else None

    @staticmethod
    def media_key(m: Media) -> str:
        return f"0:{m.asset_id}" if m.kind == "original" else f"1:{m.path}"

    @staticmethod
    def format_key(m: Media) -> tuple:
        return (_frame_duration(m.rate), m.width, m.height)

    def asset_ref(self, m: Media) -> str:
        return self.asset_ids[self.media_key(m)]

    def element(self) -> ET.Element:
        res = ET.Element("resources")
        tl = self.layout.timeline
        for key, rid in self.format_ids.items():
            fd, w, h = key
            attrs = {"id": rid}
            if key == self.seq_key and (w, h) == (1920, 1080) and tl.rate == Fraction(30000, 1001):
                attrs["name"] = "FFVideoFormat1080p2997"
            elif fd is None:
                attrs["name"] = "FFVideoFormatRateUndefined"
            if fd is not None:
                attrs["frameDuration"] = fd
            attrs.update({"width": str(w), "height": str(h)})
            if key == self.seq_key:
                attrs["colorSpace"] = "1-1-1 (Rec. 709)"
            ET.SubElement(res, "format", attrs)
        for key, m in self.media.items():
            uid = (m.asset_id.split(":", 1)[1] if m.asset_id else hashlib.sha256(m.path.encode()).hexdigest())
            dur = Fraction(0) if m.still else Fraction(m.available_frames or 0) / m.rate
            attrs = {"id": self.asset_ids[key], "name": Path(m.path).name, "uid": uid.upper(), "start": "0s",
                     "duration": ftime(dur), "hasVideo": "1" if m.has_video else "0",
                     "format": self.format_ids[self.format_key(m)]}
            if m.has_audio:
                attrs.update({"hasAudio": "1", "audioSources": "1"})
                if m.audio_channels:
                    attrs["audioChannels"] = str(m.audio_channels)
                if m.audio_rate:
                    attrs["audioRate"] = str(m.audio_rate)
            el = ET.SubElement(res, "asset", attrs)
            ET.SubElement(el, "media-rep", {"kind": "original-media", "src": m.url})
            md = ET.SubElement(el, "metadata")
            ET.SubElement(md, "md", {"key": MD_KIND, "value": m.kind})
            if m.asset_id:
                ET.SubElement(md, "md", {"key": MD_ASSET_ID, "value": m.asset_id})
        if self.effect_id:
            ET.SubElement(res, "effect", {"id": self.effect_id, "name": "Cross Dissolve", "uid": DISSOLVE_UID})
        return res


_CONFORM = {"plate": "fill", "fill": "fill", "crop": "fill", "fit": "fit", "still": "fit", "move_clip": "fit",
            "photo_original": "fit"}
_AUDIO_ROLE = {"dialogue": "dialogue", "music": "music", "location": "effects", "muted": "effects"}


class _Writer:
    def __init__(self, inp: ExportInputs, layout: Optional[Layout] = None):
        self.inp = inp
        self.layout = layout or plan_layout(inp)
        self.res = _Resources(self.layout)
        self.rate = self.layout.timeline.rate

    def t(self, frames: int) -> Fraction:
        return Fraction(frames) / self.rate

    def story(self, it: Item, base: Fraction) -> ET.Element:
        """One storyline element at `base` + record time (base = the storyline's coordinate origin)."""
        offset = base + self.t(it.tl_in)
        if it.is_gap:
            return ET.Element("gap", {"name": "Gap", "offset": ftime(offset), "start": ftime(offset),
                                      "duration": ftime(self.t(it.frames))})
        audio = it.track.startswith("A")
        start = it.src_start_s          # picture: src_in/src_rate (nominal axis); audio: src_real_in (real time)
        attrs = {"ref": self.res.asset_ref(it.media), "name": Path(it.media.path).name, "offset": ftime(offset),
                 "start": ftime(start), "duration": ftime(self.t(it.frames)), "tcFormat": "NDF"}
        if audio:
            attrs["srcEnable"] = "audio"
            attrs["audioRole"] = _AUDIO_ROLE.get(it.meta["audio"]["role"], "effects")
        else:
            attrs["srcEnable"] = "video"
        if not it.enabled:
            attrs["enabled"] = "0"
        el = ET.Element("asset-clip", attrs)
        if not it.media.still and it.src_rate != self.rate:
            ET.SubElement(el, "conform-rate", {"scaleEnabled": "0"})
        if it.scalar != 1:
            dur = self.t(it.frames)
            tm = ET.SubElement(el, "timeMap")
            ET.SubElement(tm, "timept", {"time": ftime(start), "value": ftime(start), "interp": "linear"})
            ET.SubElement(tm, "timept", {"time": ftime(start + dur), "value": ftime(start + dur * it.scalar),
                                         "interp": "linear"})
        if not audio:
            ET.SubElement(el, "adjust-conform", {"type": _CONFORM[it.role]})
        else:
            a = it.meta["audio"]
            if a["muted"]:
                ET.SubElement(el, "adjust-volume", {"amount": MUTE_DB})
            elif a["gain_db"] != 0:
                ET.SubElement(el, "adjust-volume", {"amount": f"{a['gain_db']:g}dB"})
        return el

    @staticmethod
    def metadata(el: ET.Element, it: Item) -> None:
        md = ET.SubElement(el, "metadata")
        for k, v in ((MD_EDIT_ID, it.edit_id), (MD_ROLE, it.role), (MD_ASSET_ID, it.meta["asset_id"]),
                     (MD_DECISION, json.dumps(it.meta, sort_keys=True, ensure_ascii=False,
                                              separators=(",", ":")))):
            ET.SubElement(md, "md", {"key": k, "value": v})

    def transition(self, cut, base: Fraction) -> ET.Element:
        el = ET.Element("transition", {"name": "Cross Dissolve", "offset": ftime(base + self.t(cut.frame - cut.before)),
                                       "duration": ftime(self.t(cut.frames))})
        ET.SubElement(el, "filter-video", {"ref": self.res.effect_id, "name": "Cross Dissolve"})
        return el

    def storyline(self, parent: ET.Element, track: str, base: Fraction) -> list[tuple[ET.Element, Item]]:
        cuts = {c.frame: c for c in self.layout.cuts if c.track == track}
        out = []
        for it in self.layout.tracks[track]:
            c = cuts.get(it.tl_in)
            if c is not None and out:
                parent.append(self.transition(c, base))
            el = self.story(it, base)
            parent.append(el)
            out.append((el, it))
        return out

    def build(self) -> str:
        tl = self.layout.timeline
        root = ET.Element("fcpxml", {"version": FCPXML_VERSION})
        root.append(self.res.element())
        lib = ET.SubElement(root, "library")
        event = ET.SubElement(lib, "event", {"name": "TravelStudio"})
        project = ET.SubElement(event, "project", {"name": tl.name})
        v1 = self.layout.tracks["V1"]
        total = max(it.tl_out for it in v1)
        seq = ET.SubElement(project, "sequence", {"format": self.res.format_ids[self.res.seq_key],
                                                  "duration": ftime(self.t(total)), "tcStart": "0s",
                                                  "tcFormat": "NDF", "audioLayout": "stereo", "audioRate": "48k"})
        spine = ET.SubElement(seq, "spine")
        main = self.storyline(spine, "V1", Fraction(0))
        first_el, first_it = main[0]
        anchor = ptime(first_el.get("start"))          # parent's local time at timeline frame 0
        lanes = [(n, str(int(n[1:]) - 1)) for n in self.layout.tracks if n.startswith("V") and n != "V1"]
        lanes += [(n, str(-int(n[1:]))) for n in self.layout.tracks if n.startswith("A")]
        connected = []
        for name, lane in lanes:
            sp = ET.Element("spine", {"lane": lane, "offset": ftime(anchor)})
            connected += self.storyline(sp, name, anchor)
            first_el.append(sp)
        # markers on the spine item that contains them (local time = start + offset into the item)
        for m in self.layout.marks:
            host = [(el, it) for el, it in main if it.tl_in <= m.frame < it.tl_out]
            if not host:
                raise ExportError(f"marker {m.name!r} at frame {m.frame} lies outside the picture track")
            el, it = host[0]
            local = ptime(el.get("start")) + self.t(m.frame - it.tl_in)
            attrs = {"start": ftime(local), "duration": ftime(self.t(1)), "value": m.name}
            if m.comment:
                attrs["note"] = m.comment
            ET.SubElement(el, "marker", attrs)
        for el, it in main + connected:
            if not it.is_gap:
                self.metadata(el, it)
        ET.indent(root, space="  ")
        body = ET.tostring(root, encoding="unicode")
        return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + body + "\n"


def build_fcpxml(inp: ExportInputs, layout: Optional[Layout] = None) -> tuple[str, CapabilityLog]:
    w = _Writer(inp, layout)
    text = w.build()
    bad = sorted(set(media_paths(text)) & set(inp.forbidden_paths))
    if bad:
        raise ExportError(f"proxy/sidecar paths used as media references: {bad}")
    return text, w.layout.log


def write_fcpxml(inp: ExportInputs, path: Path) -> CapabilityLog:
    text, log = build_fcpxml(inp)
    problems = self_check(text, inp)
    if problems:
        raise ExportError("FCPXML self-check failed: " + "; ".join(problems))
    with atomic_output(Path(path)) as tmp:
        tmp.write_bytes(text.encode("utf-8"))
    return log


def media_paths(text: str) -> list[str]:
    root = ET.fromstring(text.encode("utf-8"))
    return [url_to_path(m.get("src", "")) for m in root.iter("media-rep")]


# --- structural self-check ------------------------------------------------------------------------------------------
def _frames(x: Fraction, rate: Fraction, what: str, problems: list[str]) -> int:
    f = x * rate
    if f.denominator != 1:
        problems.append(f"{what}: {ftime(x)} is not on the {ftime(1 / rate)} timeline grid")
        return int(f)
    return int(f)


def _md(el: ET.Element, key: str) -> Optional[str]:
    for md in el.findall("./metadata/md"):
        if md.get("key") == key:
            return md.get("value")
    return None


def self_check(text: str, inp: ExportInputs, layout: Optional[Layout] = None) -> list[str]:
    """Problems (empty = pass): XML parses; ids unique and every ref/format resolves; storylines contiguous; every
    element's record range, role and source start match the EDL layout; transitions sit on cuts; the sequence
    duration is the picture track's; media are file URLs that are not proxies."""
    problems: list[str] = []
    try:
        root = ET.fromstring(text.encode("utf-8"))
    except ET.ParseError as exc:
        return [f"XML does not parse: {exc}"]
    layout = layout or plan_layout(inp)
    rate = layout.timeline.rate
    if root.tag != "fcpxml" or root.get("version") != FCPXML_VERSION:
        problems.append(f"root is not fcpxml {FCPXML_VERSION}")
    res = root.find("resources")
    ids = [el.get("id") for el in (res if res is not None else [])]
    if len(ids) != len(set(ids)):
        problems.append("duplicate resource ids")
    known = set(ids)
    for el in root.iter():
        for attr in ("ref", "format"):
            v = el.get(attr)
            if v is not None and v not in known:
                problems.append(f"<{el.tag}> {attr}={v!r} does not resolve to a resource")
    for f in root.iter("format"):
        if f.get("frameDuration") == "":
            problems.append(f"format {f.get('id')} has an empty frameDuration")
    for m in root.iter("media-rep"):
        src = m.get("src", "")
        if not src.startswith("file:///"):
            problems.append(f"media-rep src {src!r} is not an absolute file URL")
        if url_to_path(src) in inp.forbidden_paths:
            problems.append(f"media-rep {src!r} is a proxy/sidecar")
    seq = root.find("./library/event/project/sequence")
    if seq is None or seq.find("spine") is None:
        return problems + ["no sequence/spine"]
    spine = seq.find("spine")

    def walk(container: ET.Element, base: Fraction, track: str) -> None:
        items = [el for el in container if el.tag in _STORY]
        want = layout.tracks.get(track, [])
        if len(items) != len(want):
            problems.append(f"{track}: {len(items)} storyline elements, EDL layout has {len(want)}")
            return
        t = base
        for el, it in zip(items, want):
            try:
                off, dur = ptime(el.get("offset", "")), ptime(el.get("duration", ""))
            except ValueError as exc:
                problems.append(f"{track}: {exc}")
                return
            if off != t:
                problems.append(f"{track}: offsets not contiguous at {ftime(off)} (expected {ftime(t)})")
            f_in = _frames(off - base, rate, f"{track} offset", problems)
            n = _frames(dur, rate, f"{track} duration", problems)
            if (f_in, f_in + n) != (it.tl_in, it.tl_out):
                problems.append(f"{track}: element at {f_in}+{n} != EDL [{it.tl_in}, {it.tl_out})")
            if it.is_gap != (el.tag == "gap"):
                problems.append(f"{track}: {el.tag} where the EDL layout has "
                                f"{'a gap' if it.is_gap else it.edit_id}")
            elif not it.is_gap:
                if _md(el, MD_EDIT_ID) != it.edit_id or _md(el, MD_ROLE) != it.role:
                    problems.append(f"{track}: element identity {_md(el, MD_EDIT_ID)} != {it.edit_id}")
                start = ptime(el.get("start", ""))
                if start != it.src_start_s:
                    problems.append(f"{track}: {it.edit_id} start != the source start ({it.axis})")
                pts = el.findall("./timeMap/timept")
                if it.scalar != 1:
                    want = [(start, start), (start + dur, start + dur * it.scalar)]
                    got = [(ptime(p.get("time", "")), ptime(p.get("value", ""))) for p in pts]
                    if got != want:
                        problems.append(f"{track}: {it.edit_id} timeMap != source span over the record duration")
                elif pts:
                    problems.append(f"{track}: {it.edit_id} has a timeMap but plays at speed 1")
                if (el.get("enabled", "1") == "1") != it.enabled:
                    problems.append(f"{track}: {it.edit_id} enabled state differs from the layout")
                if track.startswith("A"):
                    vol = el.find("adjust-volume")
                    a = it.meta["audio"]
                    want_vol = MUTE_DB if a["muted"] else (f"{a['gain_db']:g}dB" if a["gain_db"] != 0 else None)
                    if (vol.get("amount") if vol is not None else None) != want_vol:
                        problems.append(f"{track}: {it.edit_id} adjust-volume disagrees with role/gain")
            t = off + dur
        for tr in container.findall("transition"):
            off = ptime(tr.get("offset", "0s"))
            cuts = [c for c in layout.cuts if c.track == track
                    and base + Fraction(c.frame - c.before) / rate == off
                    and Fraction(c.frames) / rate == ptime(tr.get("duration", "0s"))]
            if not cuts:
                problems.append(f"{track}: transition at {ftime(off)} does not match an EDL dissolve")
        if len(container.findall("transition")) != sum(1 for c in layout.cuts if c.track == track):
            problems.append(f"{track}: transition count differs from the EDL")

    walk(spine, Fraction(0), "V1")
    v1 = layout.tracks["V1"]
    if ptime(seq.get("duration", "0s")) != Fraction(max(it.tl_out for it in v1)) / rate:
        problems.append("sequence duration != the picture track's EDL duration")
    first = next((el for el in spine if el.tag in _STORY), None)
    lanes = {} if first is None else {sp.get("lane"): sp for sp in first.findall("spine")}
    for name in layout.tracks:
        if name == "V1":
            continue
        lane = str(int(name[1:]) - 1) if name.startswith("V") else str(-int(name[1:]))
        sp = lanes.get(lane)
        if sp is None:
            problems.append(f"{name}: connected storyline lane {lane} missing")
            continue
        base = ptime(sp.get("offset", "0s"))
        if base != ptime(first.get("start", "0s")):
            problems.append(f"{name}: storyline offset != the anchor's local start")
        walk(sp, base, name)
    return problems


def dtd_validate(path: Path) -> str:
    """xmllint against a LOCAL FCPXML 1.10 DTD only (never downloaded: --nonet). Returns a status string."""
    xmllint = shutil.which("xmllint")
    if xmllint is None:
        return "skipped: xmllint not found"
    env = os.environ.get("TRAVELSTUDIO_FCPXML_DTD")
    candidates = ((env,) if env else ()) + tuple(DTD_CANDIDATES)
    dtd = next((c for c in candidates if c and Path(c).is_file()), None)
    if dtd is None:
        return "skipped: no local FCPXML 1.10 DTD"
    r = subprocess.run([xmllint, "--noout", "--nonet", "--dtdvalid", dtd, str(path)], capture_output=True,
                       text=True, timeout=120)
    if r.returncode == 0:
        return f"valid ({Path(dtd).name})"
    return f"invalid ({Path(dtd).name}): " + " | ".join((r.stderr or "").strip().splitlines()[:5])
