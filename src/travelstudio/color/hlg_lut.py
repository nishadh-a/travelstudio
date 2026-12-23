"""HLG (BT.2100) -> SDR BT.709 for proxies only (spec §7): @1 for analysis proxies, @2 for edit proxies (M3).
This FFmpeg has no zscale/libplacebo,
so the transform is baked into a versioned 3D LUT and applied with lut3d. Never used for masters."""
from __future__ import annotations

from pathlib import Path

import numpy as np

LUT_ID = "hlg2sdr@1"
_A, _B, _C = 0.17883277, 0.28466892, 0.55991073
_LUMA_2020 = np.array([0.2627, 0.6780, 0.0593])
_M2020_TO_709 = np.array([[1.660491, -0.587641, -0.072850],
                          [-0.124550, 1.132900, -0.008349],
                          [-0.018151, -0.100579, 1.118730]])   # BT.2087
# Rounded coefficients leave rows summing to != 1; normalise so neutral stays exactly neutral.
_M2020_TO_709 = _M2020_TO_709 / _M2020_TO_709.sum(axis=1, keepdims=True)


def hlg_inverse_oetf(e: np.ndarray) -> np.ndarray:
    e = np.clip(np.asarray(e, dtype=float), 0.0, 1.0)
    return np.where(e <= 0.5, e * e / 3.0, (np.exp((e - _C) / _A) + _B) / 12.0)


def hlg_to_sdr(rgb: np.ndarray, *, system_gamma: float = 1.2, ref_white: float = 0.203,
               knee: float = 0.8) -> np.ndarray:
    scene = hlg_inverse_oetf(rgb)                                         # scene linear, BT.2020
    y = scene @ _LUMA_2020
    display = scene * np.power(np.maximum(y, 1e-12), system_gamma - 1.0)[..., None]   # HLG OOTF (1000-nit norm.)
    sdr = np.maximum((display / ref_white) @ _M2020_TO_709.T, 0.0)        # 203-nit reference white -> 1.0, BT.709
    sdr = np.where(sdr > knee, knee + (1 - knee) * (1 - np.exp(-(sdr - knee) / (1 - knee))), sdr)  # soft shoulder
    return np.power(np.clip(sdr, 0.0, 1.0), 1 / 2.4)                      # BT.1886 inverse EOTF


# ---- hlg2sdr@2: editorial proxies (M3 T1). @1 above stays byte-identical: M2 analysis proxies depend on it. ----
LUT_ID_V2 = "hlg2sdr@2"
_LW = 1000.0                   # BT.2100 OOTF display reference (nits)
_REF_NITS = 203.0              # BT.2408 HDR reference white (HLG 75% signal)
_REF_CODE = 0.80               # ... lands at ~80% SDR code value
_SHOULDER = 0.75               # filmic shoulder start (SDR code value)
_SHOULDER_P = 0.75             # roll-off hardness (1.0 = Reinhard); tuned on pilot HLG clips: 1000 nit lands ~0.94
_GAMUT_T = 0.8                 # soft gamut compression threshold (distance from achromatic)
_709_ALPHA, _709_BETA = 1.09929682680944, 0.018053968510807   # exact-continuity BT.709/BT.2020 OETF constants


def bt709_oetf(lin: np.ndarray) -> np.ndarray:
    lin = np.maximum(np.asarray(lin, dtype=float), 0.0)
    return np.where(lin < _709_BETA, 4.5 * lin, _709_ALPHA * np.power(lin, 0.45) - (_709_ALPHA - 1))


def bt709_inverse_oetf(v: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(v, dtype=float), 0.0)
    return np.where(v < 4.5 * _709_BETA, v / 4.5, np.power((v + _709_ALPHA - 1) / _709_ALPHA, 1 / 0.45))


def _shoulder(v: np.ndarray) -> np.ndarray:
    """Identity up to _SHOULDER, then f(x) = 1 - (1 + x/p)^-p of the normalised excess: slope 1 at the knee (no
    derivative jump), monotonic, approaches 1.0 asymptotically (never reaches it: no hard clip)."""
    s, p = _SHOULDER, _SHOULDER_P
    x = (np.maximum(v, s) - s) / (1 - s)
    return np.where(v <= s, v, s + (1 - s) * (1 - np.power(1 + x / p, -p)))


def _shoulder_inverse(y: float) -> float:
    s, p = _SHOULDER, _SHOULDER_P
    return y if y <= s else s + (1 - s) * p * ((1 - (y - s) / (1 - s)) ** (-1 / p) - 1)


def _soft_gamut(rgb: np.ndarray) -> np.ndarray:
    """Compress each channel's distance from the achromatic axis (max channel) beyond _GAMUT_T smoothly into [0, 1):
    negative (out-of-BT.709) components come back inside without a hard clip; colours with distance <= t are untouched.
    Side effect: saturated colours that are already inside BT.709 (distance from the max channel > t) are also gently
    desaturated. Acceptable for editorial proxies (never used for masters)."""
    ach = rgb.max(axis=-1, keepdims=True)
    safe = np.where(ach > 1e-12, ach, 1.0)
    d = (ach - rgb) / safe
    t = _GAMUT_T
    dc = np.where(d <= t, d, t + (1 - t) * np.tanh((np.maximum(d, t) - t) / (1 - t)))
    return np.where(ach > 1e-12, ach * (1 - dc), 0.0)


# linear SDR level of reference white before the shoulder, chosen so neutral 203 nit ends at exactly _REF_CODE
_REF_LIN = float(bt709_inverse_oetf(_shoulder_inverse(_REF_CODE)))


def hlg_to_sdr_v2(rgb: np.ndarray, *, system_gamma: float = 1.2) -> np.ndarray:
    """HLG BT.2100 signal -> BT.709 SDR code values: inverse OETF, OOTF at 1000 nit, BT.2408 reference-white mapping,
    BT.2020->709 with soft gamut compression, max-RGB filmic shoulder (hue-preserving), BT.709 OETF."""
    scene = hlg_inverse_oetf(rgb)                                                  # scene linear, BT.2020
    y = scene @ _LUMA_2020
    nits = _LW * scene * np.power(np.maximum(y, 1e-12), system_gamma - 1.0)[..., None]   # BT.2100 OOTF
    lin = _soft_gamut((nits / _REF_NITS * _REF_LIN) @ _M2020_TO_709.T)             # 203 nit -> _REF_LIN, BT.709
    m = lin.max(axis=-1, keepdims=True)
    safe = np.where(m > 1e-12, m, 1.0)
    m_out = bt709_inverse_oetf(_shoulder(bt709_oetf(m)))                          # tone-map the max channel only,
    lin = np.where(m > 1e-12, lin * (m_out / safe), 0.0)                           # scale RGB together: hue kept
    return bt709_oetf(lin)


# ---- hlg2sdr@3: @2's highlights + shadow preservation for night scenes (M3 T1 follow-up). @2 stays byte-identical.
# @2 rendered dark crowds near-black: its 1.2 OOTF plus the BT.709 OETF (a camera curve, which itself implies a ~1.2
# end-to-end gamma on a BT.1886 display) darkened shadows twice. @3 converts in scene light (BT.2408 scene-referred
# path, system gamma 1.0) and adds a gentle code-space toe below 0.35. Tuned numerically on decoded pilot/night frames.
LUT_ID_V3 = "hlg2sdr@3"
_V3_GAMMA = 1.0
_TOE_T = 0.35                  # toe knee (SDR code value): no change at or above it
_TOE_A = 2.25                  # toe strength: slope at black = 1 + a; monotonic for a < 3


def _toe(v: np.ndarray) -> np.ndarray:
    """v + a·v·(1 - v/T)² below T: 0 -> 0 (black stays black), slope 1 and value T at the knee (C1),
    identity above."""
    v = np.asarray(v, dtype=float)
    u = np.clip(v / _TOE_T, 0.0, 1.0)
    return np.where(v < _TOE_T, v + _TOE_A * v * (1 - u) ** 2, v)


def hlg_to_sdr_v3(rgb: np.ndarray) -> np.ndarray:
    """HLG -> BT.709 SDR code values: inverse OETF, scene-light conversion (system gamma 1.0) with HLG reference white
    (75%) -> _REF_CODE, BT.2020->709 with soft gamut compression, max-RGB shoulder (as @2) and toe, BT.709 OETF."""
    scene = hlg_inverse_oetf(rgb)
    y = scene @ _LUMA_2020
    disp = scene * np.power(np.maximum(y, 1e-12), _V3_GAMMA - 1.0)[..., None]
    ref = float(hlg_inverse_oetf(np.array(0.75))) ** _V3_GAMMA                    # reference white, same units
    lin = _soft_gamut((disp / ref * _REF_LIN) @ _M2020_TO_709.T)
    m = lin.max(axis=-1, keepdims=True)
    safe = np.where(m > 1e-12, m, 1.0)
    m_out = bt709_inverse_oetf(_toe(_shoulder(bt709_oetf(m))))                    # toe < 0.35 < 0.75 < shoulder
    lin = np.where(m > 1e-12, lin * (m_out / safe), 0.0)
    return bt709_oetf(lin)


# the only transforms that exist: no log LUTs, ever
TRANSFORMS = {LUT_ID: hlg_to_sdr, LUT_ID_V2: hlg_to_sdr_v2, LUT_ID_V3: hlg_to_sdr_v3}


def cube_bytes(size: int = 33, lut_id: str = LUT_ID) -> bytes:
    """The exact .cube file content for a LUT id (deterministic; pinned by tests)."""
    fn = TRANSFORMS[lut_id]
    v = np.linspace(0.0, 1.0, size)
    bb, gg, rr = np.meshgrid(v, v, v, indexing="ij")                      # flatten -> red fastest (.cube order)
    out = fn(np.stack([rr, gg, bb], -1).reshape(-1, 3))
    lines = [f'TITLE "{lut_id}"', f"LUT_3D_SIZE {size}"] + [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in out]
    return ("\n".join(lines) + "\n").encode()


def write_cube(path: Path, size: int = 33, lut_id: str = LUT_ID) -> Path:
    data = cube_bytes(size, lut_id)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return Path(path)
