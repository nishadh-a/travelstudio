"""moments@3 (review of @1/@2): long-dialogue voiced share, short-shot policy, frame-exact speech rule, NaN-safe
z-scores, real-time summary. @1/@2 stay reproducible."""
from datetime import datetime, timezone

import numpy as np

from tests.unit.test_moments_detect import AID, WHEN, _detect, _secs, _shot, _sig, _speech
from travelstudio.analysis import moments as M
from travelstudio.catalog import db
from travelstudio.core.models import ModelRun, Moment, Shot, make_moment_id, make_shot_id

V2, V3 = M.RECIPE_V2, M.RECIPE_V3


def test_v3_is_default_and_older_recipes_kept():
    assert M.RECIPE is V3 and V3.id == "moments@3"
    assert {"moments@1", "moments@2", "moments@3"} <= set(M.RECIPES)
    assert set(M.recipe_params(V2)) <= set(M.recipe_params(V3))


def test_long_trusted_monologue_with_faces_is_speech_in_v3():
    """Reviewer repro: 60 s shot, faces present, one dense 40 s segment -> @1 speech, @2 0 (bug kept for
    reproducibility), @3 speech."""
    shot = _shot(60)
    segs = [(10.0, 50.0)]
    sig = _sig(shot, segs=segs, faces=lambda t: 1)
    sp = _speech(segs)                                   # ~12 chars/s: trusted, longer than max_len_s -> `long`
    run = lambda r: M.detect_moments(shot, sig, sp, None, None, r, input_hashes=["h"], created_at=WHEN)
    assert not any(m.kind == "speech" for m in run(V2))
    v3 = [m for m in run(V3) if m.kind == "speech"]
    assert len(v3) >= 2
    assert all(10.0 <= _secs(m, shot)[0] and _secs(m, shot)[1] <= 50.0 for m in v3)


def test_long_monologue_loudness_check_counts_long_segments():
    shot = _shot(60)
    segs = [(10.0, 35.0)]                                # 25 s trusted monologue (long), voice louder than median
    sig = _sig(shot, segs=segs, loud=lambda t: -10.0 if 10 <= t <= 35 else -30.0)   # no faces
    ms = M.detect_moments(shot, sig, _speech(segs), None, None, V3, input_hashes=["h"], created_at=WHEN)
    assert any(m.kind == "speech" for m in ms)


def test_short_shot_policy():
    assert M.detect_moments(_shot(0.5), _sig(_shot(0.5)), None, None, None, V3, created_at=WHEN) == []
    s = _shot(1.5)
    ms = M.detect_moments(s, _sig(s, faces=lambda t: 1, onset=lambda t: 0.9), None, None, None, V3, created_at=WHEN)
    assert len(ms) == 1 and (ms[0].src_in, ms[0].src_out) == (s.src_in, s.src_out)
    assert ms[0].confidence <= 0.3 and any(e.ref == "short_shot" for e in ms[0].evidence)
    s = _shot(2.6)
    ms = M.detect_moments(s, _sig(s), None, None, None, V3, created_at=WHEN)
    assert len(ms) == 1 and not any(e.ref == "short_shot" for e in ms[0].evidence)
    assert len(M.detect_moments(_shot(0.5), _sig(_shot(0.5)), None, None, None, V2, created_at=WHEN)) == 1   # @2 kept


def test_abutting_off_grid_segments_never_intruded_frame_exact():
    """In-points pushed to a segment end round UP, out-points pushed to a segment start round DOWN: no edge may
    sit even a fraction of a frame inside trusted speech."""
    shot = _shot(90, rate=30)
    segs, t = [], 3.013
    while t < 85:
        segs.append((round(t, 3), round(t + 2.317, 3)))
        t += 2.317 + (0.0 if len(segs) % 3 else 1.711)
    sig = _sig(shot, segs=segs, faces=lambda t: 1, onset=lambda t: 0.9 if int(t) % 9 == 0 else 0.03)
    for r in (V3,):
        ms = M.detect_moments(shot, sig, _speech(segs), None, None, r, input_hashes=["h"], created_at=WHEN)
        assert ms
        for m in ms:
            a, b = _secs(m, shot)
            for x, edge in ((a, m.src_in == shot.src_in), (b, m.src_out == shot.src_out)):
                assert edge or not any(s + 1e-6 < x < e - 1e-6 for s, e in segs), (x, m.moment_id)


def test_robust_z_is_nan_safe():
    z = M._robust_z([0.1, float("nan"), 0.3, float("inf"), 0.2], 0.01, 6.0)
    assert np.all(np.isfinite(z)) and z.max() <= 6.0


def test_summarize_uses_real_time_for_vfr(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    shot = Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=1896, rate="120",
                boundary_method="whole_clip", recipe_version="shots@1")       # nominal 15.8 s, real 66.25 s
    db.replace_shots(conn, AID, [shot])
    run = ModelRun(provider="local", model="moments_rules", created_at=datetime(2025, 3, 20, tzinfo=timezone.utc))
    db.put_moment(conn, Moment(moment_id=make_moment_id(AID, 0, 172, "rules"), shot_id=shot.shot_id, asset_id=AID,
                               src_in=0, src_out=172, rate="120", kind="other", salience=0.5, source="rules",
                               provenance=run, recipe_version="moments@3"))
    sig = _sig(shot, step=60, real=lambda f: f / 1896 * 66.25, vfr=True)
    rep = M.summarize(conn, [shot], {shot.shot_id: M._Clock(shot, sig)})
    assert rep["by_length"][">=60s"]["shots"] == 1 and rep["long_shots"] == 1
    assert abs(rep["mean_len_s"] - 172 / 1896 * 66.25) < 0.05
    nominal = M.summarize(conn, [shot])
    assert nominal["by_length"]["6-20s"]["shots"] == 1                     # without clocks: nominal (old behaviour)
