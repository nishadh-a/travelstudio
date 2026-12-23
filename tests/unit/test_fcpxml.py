"""M3 T12: our own FCPXML 1.10 writer (the otio-fcpx-xml adapter breaks at 29.97) + its
structural self-check, the capability registry and the export report."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from tests.unit.test_otio_export import ASSETS, NTSC, ROOT, TL, aid, catalog, inputs, synthetic
from travelstudio.core.models import make_edit_id
from travelstudio.interchange import capabilities as caps
from travelstudio.interchange import fcpxml as fx
from travelstudio.interchange import otio_export as ox


def t(s: str) -> Fraction:
    assert s.endswith("s"), s
    return Fraction(s[:-1])


def doc(tmp_path, **kw):
    text, log = fx.build_fcpxml(inputs(tmp_path, **kw))
    return text, ET.fromstring(text.encode("utf-8")), log


def test_header_formats_and_sequence(tmp_path):
    text, root, _ = doc(tmp_path)
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n')
    assert root.tag == "fcpxml" and root.get("version") == "1.10"
    formats = {f.get("id"): f for f in root.iter("format")}
    seq = root.find("./library/event/project/sequence")
    sf = formats[seq.get("format")]
    assert sf.get("frameDuration") == "1001/30000s" and (sf.get("width"), sf.get("height")) == ("1920", "1080")
    durations = sorted({f.get("frameDuration") for f in formats.values() if f.get("frameDuration")})
    # 29.97, 30, 25 and the VFR clip's nominal 600/19, 120 nominal; never an empty frameDuration
    assert durations == sorted({"1001/30000s", "1/30s", "1/25s", "19/600s", "1/120s"})
    assert all(f.get("frameDuration") != "" for f in formats.values())
    _, decisions, _ = synthetic()
    total = max(d.tl_out for d in decisions if d.track == "V1")
    assert t(seq.get("duration")) == Fraction(total) / NTSC


def test_assets_point_at_original_file_urls(tmp_path):
    _, root, _ = doc(tmp_path)
    srcs = sorted(m.get("src") for m in root.iter("media-rep"))
    want = sorted(Path(f"{ROOT}/{s['name']}").as_uri() for s in ASSETS.values())
    assert srcs == want
    assert all(m.get("kind") == "original-media" for m in root.iter("media-rep"))
    assert "file:///orig/Raw%20Footage/Canon%20R7%20%233.MP4" in srcs
    assert not any("proxies" in s for s in srcs)


def _clips(root):
    return {md.get("value"): el for el in root.iter() if el.tag in ("asset-clip", "gap")
            for md in el.findall("./metadata/md") if md.get("key") == fx.MD_EDIT_ID}


def test_spine_is_v1_with_exact_rational_times(tmp_path):
    _, root, _ = doc(tmp_path)
    spine = root.find("./library/event/project/sequence/spine")
    items = [el for el in spine if el.tag in ("asset-clip", "gap")]
    _, decisions, A = synthetic()
    v1 = sorted((d for d in decisions if d.track == "V1"), key=lambda d: d.seq)
    assert len(items) == len(v1)
    for el, d in zip(items, v1):
        assert t(el.get("offset")) == Fraction(d.tl_in) / NTSC
        assert t(el.get("duration")) == Fraction(d.tl_frames) / NTSC
        if A[[c for c in A if aid(c) == d.asset_id][0]].kind.value == "video":
            assert t(el.get("start")) == Fraction(d.src_in) / d.src_rate
    # the 25 fps Canon clip: start 50/25 = 2 s exactly, own format, conform-rate without speed change
    c2 = items[2]
    assert c2.get("start") == "2s"
    assert c2.find("conform-rate").get("scaleEnabled") == "0"
    assert c2.find("adjust-conform").get("type") == "fill"
    assert items[0].find("adjust-conform").get("type") == "fill"    # blurred-fill plate = cover scale


def test_lanes_retime_audio_and_markers(tmp_path):
    _, root, log = doc(tmp_path, renders={make_edit_id(TL, "V1", 5): {"move_clip": "/proj/render_cache/mv.mp4"}})
    spine = root.find("./library/event/project/sequence/spine")
    first = [el for el in spine if el.tag in ("asset-clip", "gap")][0]
    lanes = {s.get("lane"): s for s in first.findall("spine")}
    assert sorted(lanes) == ["-1", "-2", "1", "2"]
    assert all(s.get("offset") == first.get("start") for s in lanes.values())
    v2 = [el for el in lanes["1"] if el.tag == "asset-clip"]
    assert all(el.find("adjust-conform").get("type") == "fit" for el in v2[:4])
    v3 = [el for el in lanes["2"] if el.tag == "asset-clip"]
    assert len(v3) == 1 and v3[0].get("enabled") == "0"
    clips = _clips(root)
    # VFR realtime + slow motion: linear timeMap from src_in..src_out
    for seq, src_in, src_out, rate in ((3, 40, 240, Fraction(600, 19)), (4, 100, 340, Fraction(120))):
        el = [c for c in v2 if c.find("./metadata/md[@value='%s']" % make_edit_id(TL, "V1", seq)) is not None][0]
        pts = el.findall("./timeMap/timept")
        assert [t(p.get("value")) for p in pts] == [Fraction(src_in) / rate, Fraction(src_out) / rate]
        assert t(pts[0].get("time")) == t(el.get("start"))
        assert t(pts[1].get("time")) - t(pts[0].get("time")) == t(el.get("duration"))
    audio = [el for el in lanes["-1"] if el.tag == "asset-clip"]
    assert all(el.get("srcEnable") == "audio" for el in audio)
    assert [el.find("adjust-volume").get("amount") if el.find("adjust-volume") is not None else None
            for el in audio] == ["-3dB", None, "-96dB"]
    assert [el.tag for el in lanes["-1"]] == ["asset-clip", "asset-clip", "gap", "asset-clip"]
    marks = [m for m in root.iter("marker")]
    assert any(m.get("value") == "tram doors open" for m in marks)
    assert any(m.get("note") == "the warm hug ending (N4)" for m in marks)
    move = [el for el in v2 if el.get("ref") and el is v2[-1]][0]
    reps = {a.get("id"): a.find("media-rep").get("src") for a in root.iter("asset")}
    assert reps[move.get("ref")] == Path("/proj/render_cache/mv.mp4").as_uri()


def test_dissolve_transitions(tmp_path):
    _, root, _ = doc(tmp_path)
    spine = root.find("./library/event/project/sequence/spine")
    (tr,) = spine.findall("transition")
    _, decisions, _ = synthetic()
    cut = [d for d in decisions if d.edit_id == make_edit_id(TL, "V1", 2)][0].tl_in
    assert t(tr.get("offset")) == Fraction(cut - 5) / NTSC and t(tr.get("duration")) == Fraction(10) / NTSC
    effect_ids = {e.get("id") for e in root.iter("effect")}
    assert tr.find("filter-video").get("ref") in effect_ids


def test_self_check_passes_and_catches_breakage(tmp_path):
    inp = inputs(tmp_path)
    text, _ = fx.build_fcpxml(inp)
    assert fx.self_check(text, inp) == []
    import re
    broken = re.sub(r' ref="r[0-9]+"', ' ref="r999"', text, count=1)
    assert any("ref" in p for p in fx.self_check(broken, inp))
    root = ET.fromstring(text.encode())
    spine = root.find("./library/event/project/sequence/spine")
    second = [el for el in spine if el.tag in ("asset-clip", "gap")][1]
    second.set("offset", "1/1s")
    bad = ET.tostring(root, encoding="unicode")
    assert any("contiguous" in p or "offset" in p for p in fx.self_check(bad, inp))


def test_byte_identical_and_dtd_never_downloaded(tmp_path, monkeypatch):
    p1, p2 = tmp_path / "a.fcpxml", tmp_path / "b.fcpxml"
    fx.write_fcpxml(inputs(tmp_path / "1"), p1)
    fx.write_fcpxml(inputs(tmp_path / "2"), p2)
    assert p1.read_bytes() == p2.read_bytes()
    monkeypatch.setattr(fx, "DTD_CANDIDATES", ())
    assert fx.dtd_validate(p1).startswith("skipped")


def test_dtd_validate_uses_a_local_dtd_only(tmp_path, monkeypatch):
    calls = []
    dtd = tmp_path / "FCPXMLv1_10.dtd"
    dtd.write_text("<!ELEMENT fcpxml ANY>")
    monkeypatch.setattr(fx, "DTD_CANDIDATES", (str(dtd),))
    monkeypatch.setattr(fx.shutil, "which", lambda name: "/usr/bin/xmllint")

    class R:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return R()
    monkeypatch.setattr(fx.subprocess, "run", fake_run)
    f = tmp_path / "x.fcpxml"
    f.write_text("<fcpxml/>")
    assert fx.dtd_validate(f) == f"valid ({dtd.name})"
    assert "--nonet" in calls[0] and str(dtd) in calls[0]


# --- capability registry + report --------------------------------------------------------------------------
def test_registry_refuses_unknown_constructs():
    log = caps.CapabilityLog()
    with pytest.raises(KeyError):
        log.use("framing.hologram", ["otio"], "e")
    with pytest.raises(ValueError):
        log.use("marker", ["edl"], "e")


def test_export_report_lists_every_fallback(tmp_path):
    conn, *_ = catalog(tmp_path / "c")
    out = tmp_path / "out"
    res = ox.export_timeline(conn, TL, out, pins={}, speech={aid("a"): [(Fraction(2), Fraction(4))]})
    rep = json.loads(res.report_path.read_text())
    assert rep["schema"] == "interchange_report@1" and rep["dropped"] == []
    fallbacks = {(f["construct"], f["format"]) for f in rep["fallbacks"]}
    for construct in ("framing.blurred_fill", "photo.move_unrendered", "timing.vfr_realtime",
                      "timing.slow_motion", "audio.speech_mute", "audio.av_link", "media.proxy"):
        assert (construct, "otio") in fallbacks, construct
    for construct in ("framing.blurred_fill", "audio.speech_mute", "timing.vfr_realtime"):
        assert (construct, "fcpxml") in fallbacks, construct
    # every non-native construct used is a fallback; nothing native is reported as one
    for row in rep["constructs"]:
        assert row["native"] == caps.REGISTRY[row["construct"]].native[row["format"]]
        assert (row["construct"], row["format"]) in fallbacks or row["native"]
    assert rep["checks"]["fcpxml_self_check"] == []
    if not rep["checks"]["fcpxml_dtd"].startswith("valid"):
        assert rep["acceptance_gaps"] and "unverified" in rep["acceptance_gaps"][0]
    assert ("fcpxml.lanes_anchored", "fcpxml") in fallbacks and ("timing.vfr_source", "fcpxml") in fallbacks
    assert rep["checks"]["no_proxy_media_references"] is True
    assert rep["outputs"]["otio"]["sha256"] == __import__("hashlib").sha256(res.otio_path.read_bytes()).hexdigest()
    # re-run: byte-identical outputs and report
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    ox.export_timeline(conn, TL, out, pins={}, speech={aid("a"): [(Fraction(2), Fraction(4))]})
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
