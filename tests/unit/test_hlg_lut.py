import hashlib

import numpy as np
import pytest

from travelstudio.color import hlg_lut
from travelstudio.color.hlg_lut import LUT_ID, hlg_inverse_oetf, hlg_to_sdr, write_cube


def test_inverse_oetf_known_points():
    assert hlg_inverse_oetf(np.array(0.0)) == 0.0
    assert np.isclose(hlg_inverse_oetf(np.array(0.5)), 1 / 12)
    assert np.isclose(hlg_inverse_oetf(np.array(1.0)), 1.0, atol=1e-6)


def test_reference_white_and_black():
    white = hlg_to_sdr(np.array([[0.75, 0.75, 0.75]]))[0]
    assert np.all((white > 0.9) & (white < 1.0)) and np.allclose(white, white[0])   # neutral stays neutral
    assert np.allclose(hlg_to_sdr(np.array([[0.0, 0.0, 0.0]])), 0.0)


def test_monotonic_and_bounded():
    ramp = np.linspace(0, 1, 101)
    out = hlg_to_sdr(np.stack([ramp] * 3, -1))[:, 0]
    assert np.all(np.diff(out) >= 0) and out.min() >= 0 and out.max() <= 1


def test_write_cube(tmp_path):
    p = write_cube(tmp_path / "x.cube", size=5)
    lines = p.read_text().splitlines()
    assert lines[0] == f'TITLE "{LUT_ID}"' and lines[1] == "LUT_3D_SIZE 5" and len(lines) == 2 + 125
    first, second = (np.array(l.split(), float) for l in lines[2:4])
    assert np.allclose(first, 0) and second[0] > 0 and second[1] == 0 and second[2] == 0  # red varies fastest


def test_gamut_matrix_rows_sum_to_one():
    from travelstudio.color.hlg_lut import _M2020_TO_709
    assert np.allclose(_M2020_TO_709.sum(axis=1), 1.0, atol=1e-12, rtol=0)


# ---- hlg2sdr@2: editorial transform (M3 T1) -------------------------------------------------------------------
_HLG_A, _HLG_B, _HLG_C = 0.17883277, 0.28466892, 0.55991073


def _hlg_oetf(scene):
    scene = np.asarray(scene, float)
    log_part = _HLG_A * np.log(np.maximum(12 * scene - _HLG_B, 1e-12)) + _HLG_C
    return np.where(scene <= 1 / 12, np.sqrt(3 * scene), log_part)


@pytest.fixture(params=["hlg2sdr@2", "hlg2sdr@3"])
def tm(request):
    """The editorial transforms share the highlight / gamut / hue contract."""
    return hlg_lut.TRANSFORMS[request.param]


def _ramp(tm, n=4001):
    r = np.linspace(0, 1, n)
    return r, tm(np.stack([r] * 3, -1))


def test_v2_registry_has_only_hlg2sdr_entries():
    assert hlg_lut.LUT_ID_V2 == "hlg2sdr@2" and hlg_lut.LUT_ID_V3 == "hlg2sdr@3"
    assert set(hlg_lut.TRANSFORMS) == {"hlg2sdr@1", "hlg2sdr@2", "hlg2sdr@3"}
    assert all(k.startswith("hlg2sdr@") and "log" not in k.lower() for k in hlg_lut.TRANSFORMS)
    assert hlg_lut.TRANSFORMS["hlg2sdr@1"] is hlg_to_sdr          # @1 kept intact


def test_v2_reference_white_lands_near_80_percent(tm):
    white = tm(np.array([[0.75, 0.75, 0.75]]))[0]
    assert np.all((white >= 0.78) & (white <= 0.82)), white
    assert np.allclose(tm(np.zeros((1, 3))), 0.0)


def test_v2_monotonic_bounded_no_hard_clip(tm):
    r, out = _ramp(tm)
    y = out[:, 0]
    assert np.all(np.diff(y) > 0)                                  # strictly increasing: no plateau anywhere
    assert y.min() >= 0 and y.max() < 1.0


def test_v2_shoulder_is_continuous(tm):
    r, out = _ramp(tm)
    d = np.gradient(out[:, 0], r)
    assert np.abs(np.diff(d)).max() < 0.05                        # no derivative jump along the whole curve
    v = np.linspace(0.70, 0.80, 2001)                              # around the shoulder start (SDR 0.75)
    s = hlg_lut._shoulder(v)
    assert np.allclose(s[v <= 0.75], v[v <= 0.75])                 # identity below the knee
    ds = np.gradient(s, v)
    assert np.abs(np.diff(ds)).max() < 1e-3
    assert hlg_lut._shoulder(np.array([2.0]))[0] < 1.0             # beyond the reachable max (~1.74): still < 1.0


def test_v2_neutral_stays_neutral(tm):
    _, out = _ramp(tm, 257)
    assert np.abs(out[:, 0] - out[:, 1]).max() < 1e-4 and np.abs(out[:, 1] - out[:, 2]).max() < 1e-4


def test_v2_out_of_gamut_primaries_soft_compressed(tm):
    for p in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]):
        o = tm(np.array([p], float))[0]
        assert np.all(o >= 0) and np.all(o <= 1), (p, o)
    # saturating towards each BT.2020 primary: every output channel keeps moving (no clipped plateau at 0 or 1)
    t = np.linspace(0, 1, 200)[:, None]
    for p in np.eye(3):
        o = tm(0.6 * (1 - t) + 0.6 * t * p)
        for c in range(3):
            assert np.all(np.abs(np.diff(o[:, c])) > 1e-7), (p, c)
        assert np.all(o > 0) and np.all(o < 1)


def _lab_hue(lin709):
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin709 @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.degrees(np.arctan2(200 * (f[..., 1] - f[..., 2]), 500 * (f[..., 0] - f[..., 1])))


@pytest.mark.parametrize("level", [0.05, 0.1, 0.2, 0.3])
def test_v2_skin_tone_hue_within_5_degrees(tm, level):
    skin709 = np.array([0.62, 0.36, 0.25])                         # linear BT.709 skin tone
    skin2020 = skin709 @ np.linalg.inv(hlg_lut._M2020_TO_709).T
    scene = skin2020 * level / (skin2020 @ hlg_lut._LUMA_2020)
    out = tm(_hlg_oetf(scene)[None])[0]
    ref = _lab_hue(skin709)
    for decoded in (hlg_lut.bt709_inverse_oetf(out), np.power(out, 2.4)):   # encoding-referred and BT.1886 display
        dh = (_lab_hue(decoded) - ref + 180) % 360 - 180
        assert abs(dh) <= 5.0, (level, dh)


def test_v2_bt709_oetf_round_trip_and_continuous():
    L = np.linspace(0, 1, 10001)
    assert np.allclose(hlg_lut.bt709_inverse_oetf(hlg_lut.bt709_oetf(L)), L, atol=1e-9)
    assert np.abs(np.diff(hlg_lut.bt709_oetf(L))).max() < 5e-4    # no step at the linear/power junction


def test_v2_cube_deterministic_and_titled(tmp_path):
    a = write_cube(tmp_path / "a.cube", size=9, lut_id="hlg2sdr@2")
    b = write_cube(tmp_path / "b.cube", size=9, lut_id="hlg2sdr@2")
    assert a.read_bytes() == b.read_bytes()
    lines = a.read_text().splitlines()
    assert lines[0] == 'TITLE "hlg2sdr@2"' and lines[1] == "LUT_3D_SIZE 9" and len(lines) == 2 + 729
    v1 = write_cube(tmp_path / "v1.cube", size=9)
    assert v1.read_text().splitlines()[0] == 'TITLE "hlg2sdr@1"' and v1.read_bytes() != a.read_bytes()
    with pytest.raises(KeyError):
        write_cube(tmp_path / "x.cube", size=5, lut_id="dlog2rec709@1")


def test_v1_cube_bytes_unchanged(tmp_path):
    """@1 outputs must stay byte-identical (M2 analysis proxies and cache keys depend on them). Digest pinned at M2."""
    assert hashlib.sha256(write_cube(tmp_path / "v1.cube").read_bytes()).hexdigest() == \
        "ae6e1ce2727b175c4591164af04468a8f9c2e6d073abecb4da044a9155a3d35b"


def test_v2_cube_bytes_pinned(tmp_path):
    """Any change to an hlg2sdr@2 parameter changes these bytes: bump the LUT id (hlg2sdr@3), never edit @2 silently."""
    assert hashlib.sha256(write_cube(tmp_path / "v2.cube", lut_id="hlg2sdr@2").read_bytes()).hexdigest() == \
        "6cea4ee951dd6444aa914a74cceca11b86b9c34e931b2215e02f74d6c769da7d"
    assert hlg_lut.cube_bytes(lut_id="hlg2sdr@2") == (tmp_path / "v2.cube").read_bytes()


# ---- hlg2sdr@3: @2 highlights + shadow-preserving toe (night scenes) ------------------------------------------
_GRAY = np.array([0.299, 0.587, 0.114])                            # what OpenCV RGB2GRAY measures (8-bit full range)


def _gray8(code):
    return np.round(255 * np.clip(code, 0, 1) @ _GRAY)


def _night_scene(seed=0, n=20000):
    """Synthetic night distribution: a dark warm-lit crowd (log-normal, median 0.4% of HLG reference white scene
    light) with 2% bright lights near peak."""
    rng = np.random.default_rng(seed)
    y = np.exp(rng.normal(np.log(0.004), 1.2, n))
    y[: n // 50] = rng.uniform(0.3, 1.0, n // 50)
    tint = np.array([1.0, 0.85, 0.7])
    scene = np.clip(y[:, None] * tint / (tint @ hlg_lut._LUMA_2020), 0, 1)
    return _hlg_oetf(scene)


def test_v3_toe_black_stays_black_and_no_lift_above_04():
    v = np.linspace(0, 1, 10001)
    t = hlg_lut._toe(v)
    assert t[0] == 0.0
    assert np.allclose(t[v >= 0.4], v[v >= 0.4], atol=0, rtol=0)     # untouched above ~0.4 (knee at 0.35)
    assert np.all(t[(v > 0) & (v < 0.35)] > v[(v > 0) & (v < 0.35)])  # lifts deep shadows only
    assert np.all(np.diff(t) > 0)                                     # monotonic
    d = np.gradient(t, v)
    assert np.abs(np.diff(d)).max() < 0.02                            # C1 join at the knee: no derivative jump


def test_v3_highlights_handled_like_v2():
    for e in (0.9, 0.95, 1.0):
        o = hlg_lut.hlg_to_sdr_v3(np.full((1, 3), e))[0, 0]
        assert 0.85 < o < 1.0
    assert hlg_lut.hlg_to_sdr_v3(np.ones((1, 3)))[0, 0] < 0.95          # peak stays below the "clipped" gray 235


def test_v3_dark_ramp_is_lifted_versus_v2():
    r = np.linspace(0.02, 0.5, 200)                                    # HLG shadow signals
    v2 = hlg_lut.hlg_to_sdr_v2(np.stack([r] * 3, -1))[:, 0]
    v3 = hlg_lut.hlg_to_sdr_v3(np.stack([r] * 3, -1))[:, 0]
    assert np.all(v3 > v2)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v3_night_scene_keeps_shadows_without_milky_blacks(seed):
    e = _night_scene(seed)
    g1, g2, g3 = (_gray8(f(e)) for f in (hlg_to_sdr, hlg_lut.hlg_to_sdr_v2, hlg_lut.hlg_to_sdr_v3))
    p1, p50 = np.percentile(g1, 50), np.percentile(g3, 50)
    assert p50 < 60 and p50 >= 0.6 * p1                                # @1 is the reference for shadow detail
    assert np.percentile(g3, 1) <= 4                                    # black floor stays black
    assert np.percentile(g3, 50) > 3 * np.percentile(g2, 50)            # the @2 crush is gone
    assert np.mean(g3 >= 235) * 100 <= 3                                # lights not clipped


def test_v3_cube_bytes_pinned(tmp_path):
    assert hashlib.sha256(write_cube(tmp_path / "v3.cube", lut_id="hlg2sdr@3").read_bytes()).hexdigest() == \
        "aa00fc58b241b510864c582ac943edc5afb6ab26a9b66ebb11ea05296f261ddc"
