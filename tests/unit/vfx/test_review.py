"""VFX review (E1 T12): separate ledger, $3 cap checked before the send, audit before the send, no token on disk.
Fake transports only: adc_token is never called (it is monkeypatched to fail loudly)."""
import json

import pytest

from travelstudio.catalog import db
from travelstudio.vfx import review as R

CFG = R.ReviewConfig(model="gemini-3.8-flash", gcp_project="test-project-01", gcp_location="global",
                     price_in=0.75, price_out=3.75)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))

    def no_token(*a, **k):
        raise AssertionError("adc_token must never be called in unit tests")
    monkeypatch.setattr(R, "adc_token", no_token)
    return tmp_path


def _part(tmp_path, name="sbs.mp4", data=b"fake-video-bytes"):
    p = tmp_path / name
    p.write_bytes(data)
    return ("video/mp4", p, "Side-by-side")


def ok_transport(calls=None):
    def t(url, body, timeout):
        if calls is not None:
            calls.append((url, body, timeout))
        return {"candidates": [{"content": {"parts": [{"text": "fine. WINNER: LEFT, MARGIN: CLEAR"}]}}],
                "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 100}}
    return t


def _seed_spent(amount):
    conn = R.ledger()
    with db.tx(conn):
        db.add_cost(conn, "vertex_ai", "m", "vfx2:earlier", None, 0, 0, amount)


def test_estimate_and_prefix(root):
    assert R.estimate(CFG) == pytest.approx((12000 * 0.75 + 9000 * 3.75) / 1e6 * 1.5)
    assert R.ledger_path() == root / "vfx" / "ledger.sqlite"


def test_cap_blocks_before_send_and_before_audit(root, tmp_path):
    _seed_spent(2.995)
    calls = []
    with pytest.raises(R.BudgetExceeded):
        R.call([_part(tmp_path)], "p", "compare", tmp_path / "out", config=CFG, transport=ok_transport(calls),
               privacy_check=lambda p, m: None)
    assert calls == []
    assert db.audits(R.ledger()) == []
    assert R.spent() == pytest.approx(2.995)


def test_other_ledger_rows_do_not_count(root, tmp_path):
    conn = R.ledger()
    with db.tx(conn):
        db.add_cost(conn, "vertex_ai", "m", "reel03:x", None, 0, 0, 50.0)   # not vfx2: -> not this budget
    assert R.spent() == 0.0
    assert R.remaining() == pytest.approx(R.VFX_BUDGET_USD)


def test_audit_row_per_part_before_send(root, tmp_path):
    parts = [_part(tmp_path, "sbs.mp4", b"aaaa"), ("image/jpeg", _part(tmp_path, "sheet.jpg", b"bb")[1], "Sheet")]
    seen = {}

    def t(url, body, timeout):
        seen["audits"] = db.audits(R.ledger())
        return ok_transport()(url, body, timeout)
    res = R.call(parts, "prompt", "compare", tmp_path / "out", config=CFG, transport=t, privacy_check=lambda p, m: None)
    assert len(seen["audits"]) == 2                             # written BEFORE the transport ran
    assert {a["n_bytes"] for a in seen["audits"]} == {4, 2}
    assert all(a["payload_hash"].startswith("sha256:") and a["provider"] == "vertex_ai" for a in seen["audits"])
    rows = R.ledger().execute("SELECT task, cost_usd FROM cost_ledger").fetchall()
    assert [r["task"] for r in rows] == ["vfx2:compare"]
    assert res["cost_usd"] == pytest.approx((1000 * 0.75 + 300 * 3.75) / 1e6)
    assert "WINNER: LEFT" in res["text"]
    assert (tmp_path / "out" / "response.md").read_text() == res["text"]
    assert (tmp_path / "out" / "prompt.txt").read_text() == "prompt"


def test_transport_error_ledgers_estimate_unconfirmed_and_reraises(root, tmp_path):
    def boom(url, body, timeout):
        raise OSError("connection reset")
    with pytest.raises(OSError):
        R.call([_part(tmp_path)], "p", "vfx2:compare", tmp_path / "out", config=CFG, transport=boom,
               privacy_check=lambda p, m: None)
    rows = R.ledger().execute("SELECT task, cost_usd FROM cost_ledger").fetchall()
    assert [r["task"] for r in rows] == ["vfx2:compare:unconfirmed"]
    assert rows[0]["cost_usd"] == pytest.approx(R.estimate(CFG))
    log = json.loads((tmp_path / "out" / "upload_log.json").read_text())
    assert log["status"] == "unconfirmed"


def test_upload_log_has_no_token(root, tmp_path, monkeypatch):
    secret = "ya29.SECRET-TOKEN-VALUE"
    captured = {}

    def t(url, body, timeout):
        captured["body"] = json.dumps(body)
        return ok_transport()(url, body, timeout)
    R.call([_part(tmp_path)], "p", "compare", tmp_path / "out", config=CFG, transport=t,
           privacy_check=lambda p, m: None)
    out = tmp_path / "out"
    for f in out.iterdir():
        text = f.read_text()
        assert "Bearer" not in text and secret not in text
    log = json.loads((out / "upload_log.json").read_text())
    assert log["model"] == "gemini-3.8-flash" and log["uploads"][0]["sha256"]
    assert log["uploads"][0]["name"] == "sbs.mp4"
    assert "Bearer" not in captured["body"]                     # the token goes in a header, never in the body


def test_default_transport_puts_token_in_header_only(monkeypatch):
    sent = {}

    class Resp:
        def read(self):
            return b'{"candidates": []}'

    def fake_urlopen(req, timeout):
        sent["headers"] = dict(req.header_items())
        sent["data"] = req.data
        return Resp()
    monkeypatch.setattr(R, "adc_token", lambda: "tok123")
    monkeypatch.setattr(R.urllib.request, "urlopen", fake_urlopen)
    assert R.vertex_transport("https://x/y", {"a": 1}, 5) == {"candidates": []}
    assert sent["headers"]["Authorization"] == "Bearer tok123"
    assert b"tok123" not in sent["data"]


def test_refuses_existing_response(root, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "response.md").write_text("old")
    calls = []
    with pytest.raises(FileExistsError):
        R.call([_part(tmp_path)], "p", "compare", out, config=CFG, transport=ok_transport(calls),
               privacy_check=lambda p, m: None)
    assert calls == [] and R.spent() == 0.0


def test_privacy_check_refuses_protected(root, tmp_path):
    from travelstudio.vfx import protect
    orig = tmp_path / "raw"
    orig.mkdir()
    (orig / "IMG_1.MOV").write_bytes(b"x")
    protect.add_path(orig, "originals")
    with pytest.raises(PermissionError):
        R.default_privacy_check(orig / "IMG_1.MOV", "video/mp4")


def test_privacy_check_refuses_location_tags(root, tmp_path, monkeypatch):
    p = tmp_path / "c.mp4"
    p.write_bytes(b"x")
    monkeypatch.setattr(R.mediaqa, "probe", lambda path: {"tags": {"format": {"location": "+22.3+114.1/"},
                                                                    "streams": []}})
    with pytest.raises(PermissionError):
        R.default_privacy_check(p, "video/mp4")
    monkeypatch.setattr(R.mediaqa, "probe", lambda path: {"tags": {"format": {}, "streams": [{}]}})
    R.default_privacy_check(p, "video/mp4")


def test_derive_clip_args(tmp_path):
    got = {}

    def run(args, **kw):
        got["args"] = args

        class P:
            returncode = 0
            stderr = b""
        return P()
    src = tmp_path / "a.mov"
    src.write_bytes(b"x")
    dst = R.derive_clip(src, tmp_path / "d.mp4", window=(1.0, 2.5), slow=2, run=run)
    a = got["args"]
    assert dst == tmp_path / "d.mp4"
    i = a.index("-map_metadata")
    assert a[i + 1] == "-1" and "-map_chapters" in a
    vf = a[a.index("-vf") + 1]
    assert "trim=start=1.0:end=2.5" in vf and "setpts=2*(PTS-STARTPTS)" in vf and "scale=-2:960" in vf
    assert "-an" in a                                            # slowed clips carry no (pitch-shifted) audio


def test_derive_clip_real(tmp_path):
    from tests.conftest import make_clip
    from travelstudio.vfx import mediaqa
    src = make_clip(tmp_path / "s.mp4", size="64x96", seconds=2)
    out = R.derive_clip(src, tmp_path / "d.mp4", height=48)
    p = mediaqa.probe(out)
    assert p["height"] == 48 and p["audio_s"] is not None and not mediaqa.location_tags(p)
    with pytest.raises(FileExistsError):
        R.derive_clip(src, tmp_path / "d.mp4", height=48)
