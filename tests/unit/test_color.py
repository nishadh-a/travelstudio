from travelstudio.core.models import Device, StreamInfo
from travelstudio.ingest.color import apply_flatness_check, bit_depth, classify_color, classify_photo_color, signalstats


def _v(**kw):
    return StreamInfo(index=0, codec_type="video", **kw)


def test_bit_depth():
    assert bit_depth("yuv420p10le") == 10 and bit_depth("yuv420p") == 8 and bit_depth(None) == 8


def test_iphone_hlg_dv():
    c = classify_color(_v(pix_fmt="yuv420p10le", color_transfer="arib-std-b67", color_primaries="bt2020",
                          dv_profile=8), Device.IPHONE)
    assert (c.classification, c.hdr_format, c.log_profile) == ("hlg_bt2020", "dolby_vision_p8_hlg", "none")


def test_dji_10bit_is_inferred_normal_with_flag():
    c = classify_color(_v(pix_fmt="yuv420p10le", color_transfer="bt709", color_primaries="bt709"), Device.DJI_POCKET3)
    assert c.classification == "dji_normal_rec709_10bit" and c.confidence == 0.9
    assert c.hdr_format == "sdr" and c.log_profile == "none"
    assert "10bit_bt709_possible_log" in c.ambiguity_flags


def test_sdr_and_full_range():
    c = classify_color(_v(pix_fmt="yuvj420p", color_transfer="bt709"), Device.CANON_R7)
    assert c.classification == "sdr_bt709" and c.range == "full"


def test_missing_tags_flagged_never_guessed():
    c = classify_color(_v(pix_fmt="yuv420p"), Device.UNKNOWN)
    assert c.classification == "unknown" and "missing_color_tags" in c.ambiguity_flags and c.confidence <= 0.3


def test_unrecognised_transfer():
    c = classify_color(_v(color_transfer="smpte428"), Device.UNKNOWN)
    assert c.classification == "unknown" and "unrecognised_transfer:smpte428" in c.ambiguity_flags


def test_flatness_check_flags_dlogm_lookalike():
    base = classify_color(_v(pix_fmt="yuv420p10le", color_transfer="bt709"), Device.DJI_POCKET3)
    flat = apply_flatness_check(base, {"YMIN": 140, "YLOW": 300, "YHIGH": 600})
    assert "looks_flat_possible_dlogm" in flat.ambiguity_flags and flat.confidence == 0.5
    normal = apply_flatness_check(base, {"YMIN": 64, "YLOW": 135, "YHIGH": 744})   # measured Phase 0 values
    assert normal == base


def test_signalstats_reads_10bit(media):
    stats = signalstats(media["dji"], 0.5)
    assert set(stats) >= {"YMIN", "YLOW", "YHIGH", "YMAX"} and stats["YMAX"] > 255   # 10-bit scale


def test_photo_color():
    assert classify_photo_color({"ICC_Profile:ProfileDescription": "Display P3"}).classification == "photo:Display P3"
    assert classify_photo_color({}).classification == "photo:unknown"


def test_bit_depth_p010():
    assert bit_depth("p010le") == 10


def test_hlg_without_bt2020_flagged():
    c = classify_color(_v(pix_fmt="yuv420p10le", color_transfer="arib-std-b67", color_primaries="bt709"), Device.IPHONE)
    assert "hlg_without_bt2020_primaries" in c.ambiguity_flags


def test_pq():
    c = classify_color(_v(pix_fmt="yuv420p10le", color_transfer="smpte2084", color_primaries="bt2020"), Device.UNKNOWN)
    assert (c.classification, c.hdr_format) == ("pq_bt2020", "pq")


def _dji():
    return classify_color(_v(pix_fmt="yuv420p10le", color_transfer="bt709"), Device.DJI_POCKET3)


def test_flatness_unavailable_on_empty_and_partial():
    for stats in ({}, {"YMIN": 140}):
        c = apply_flatness_check(_dji(), stats)
        assert "flatness_check_unavailable" in c.ambiguity_flags and c.confidence <= 0.7
        assert "looks_flat_possible_dlogm" not in c.ambiguity_flags


def test_flags_idempotent():
    for stats in ({}, {"YMIN": 140, "YLOW": 300, "YHIGH": 600}):
        c = apply_flatness_check(apply_flatness_check(_dji(), stats), stats)
        assert len(c.ambiguity_flags) == len(set(c.ambiguity_flags))
        assert c.ambiguity_flags.count("10bit_bt709_possible_log") == 1


def test_non_dji_10bit_bt709_flagged():
    c = classify_color(_v(pix_fmt="yuv420p10le", color_transfer="bt709"), Device.CANON_R7)
    assert c.classification == "sdr_bt709" and c.confidence == 0.6 and "10bit_bt709_possible_log" in c.ambiguity_flags


def test_unknown_device_sdr_capped():
    c = classify_color(_v(pix_fmt="yuv420p", color_transfer="bt709"), Device.UNKNOWN)
    assert c.confidence <= 0.7


def test_signalstats_missing_file_returns_empty(tmp_path):
    assert signalstats(tmp_path / "nope.mp4", 0.5) == {}
