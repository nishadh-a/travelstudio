"""Compare (E1 T13): normalisation, blind LEFT/RIGHT pair with a local key, objective report, verdict parsing.
Synthetic media only (tests.conftest.make_clip); no network (urlopen and review.call fail loudly)."""
import json
import random
from pathlib import Path

import pytest

from tests.conftest import make_clip
from travelstudio.vfx import compare as C
from travelstudio.vfx import mediaqa
from travelstudio.vfx import review as R

H = 48
SIZE = "64x96"


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("cmp")
    return {"a": make_clip(d / "proto_v2_newer.mp4", size=SIZE, seconds=2),
            "b": make_clip(d / "v001_proto_older.mp4", size=SIZE, seconds=3),
            "short": make_clip(d / "short.mp4", size=SIZE, seconds=1)}


@pytest.fixture
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call attempted")
    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setattr(R, "call", boom)
    monkeypatch.setattr(R, "adc_token", boom)


def test_normalise_trims_to_shorter_and_matches(clips, tmp_path):
    a_n, b_n = C.normalise(clips["a"], clips["b"], tmp_path / "n", height=H)
    pa, pb = mediaqa.probe(a_n), mediaqa.probe(b_n)
    assert pa["frames"] == pb["frames"] == 60                    # 2 s at 29.97 (the shorter clip)
    assert (pa["width"], pa["height"]) == (pb["width"], pb["height"]) == (32, 48)
    assert pa["fps"] == pb["fps"] == "30000/1001"
    assert not mediaqa.location_tags(pa)


def test_normalise_interval(clips, tmp_path):
    a_n, b_n = C.normalise(clips["a"], clips["b"], tmp_path / "n", height=H, interval=(0.5, 1.5))
    assert mediaqa.probe(a_n)["frames"] == mediaqa.probe(b_n)["frames"] == 30


def test_normalise_refuses_length_mismatch(clips, tmp_path):
    with pytest.raises(ValueError, match="frame counts differ"):
        C.normalise(clips["a"], clips["short"], tmp_path / "n", height=H, interval=(0.0, 2.0))


def test_blind_pair_seeded_and_key_local(clips, tmp_path):
    a_n, b_n = C.normalise(clips["a"], clips["b"], tmp_path / "n", height=H)
    r1 = C.blind_pair(a_n, b_n, tmp_path / "p1", rng=random.Random(7), dense=(0.5, 1.0))
    r2 = C.blind_pair(a_n, b_n, tmp_path / "p2", rng=random.Random(7), dense=(0.5, 1.0))
    k1 = json.loads((tmp_path / "p1" / "KEY.json").read_text())
    k2 = json.loads((tmp_path / "p2" / "KEY.json").read_text())
    assert k1["LEFT"]["candidate"] == k2["LEFT"]["candidate"]
    assert {k1["LEFT"]["candidate"], k1["RIGHT"]["candidate"]} == {"A", "B"}
    assert r1["labels"] == ["LEFT", "RIGHT"]
    for p in r1["uploads"]:
        name = Path(p).name.lower()                              # the upload names carry no version info
        assert "key" not in name and "v2" not in name and "proto" not in name and "v0" not in name
    assert all(str(tmp_path / "p1" / "upload") in p for p in r1["uploads"])
    sbs = mediaqa.probe(r1["sbs"])
    assert sbs["width"] == 64 and sbs["height"] == H
    assert sbs["frames"] >= 60 + 2 * 15 - 2                      # normal pass + the 0.5 s window slowed 2x
    assert not mediaqa.location_tags(sbs)


def test_blind_pair_both_orders_occur(clips, tmp_path):
    a_n, b_n = C.normalise(clips["a"], clips["b"], tmp_path / "n", height=H)
    seen = set()
    for s in range(12):
        seen.add(C._order(random.Random(s)))
    assert seen == {("A", "B"), ("B", "A")}


@pytest.mark.parametrize("text,want", [
    ("blah\nWINNER: LEFT, MARGIN: CLEAR", {"winner": "LEFT", "margin": "CLEAR"}),
    ("WINNER: RIGHT, MARGIN: MARGINAL\n", {"winner": "RIGHT", "margin": "MARGINAL"}),
    ("**WINNER: NEITHER, MARGIN: MARGINAL**", {"winner": "NEITHER", "margin": "MARGINAL"}),
    ("winner: left, margin: clear", {"winner": "LEFT", "margin": "CLEAR"}),
])
def test_parse_verdict_exact(text, want):
    assert C.parse_verdict(text) == want


@pytest.mark.parametrize("text", ["", "I think LEFT is better", "WINNER: LEFT", "WINNER: MAYBE, MARGIN: CLEAR",
                                  "WINNER: LEFT, MARGIN: CLEAR ... WINNER: RIGHT, MARGIN: CLEAR", None])
def test_parse_verdict_none_on_garbage_or_conflict(text):
    assert C.parse_verdict(text) is None


def test_diff_report_identical_and_different(clips, tmp_path):
    a_n, b_n = C.normalise(clips["a"], clips["b"], tmp_path / "n", height=H)
    same = C.diff_report(a_n, a_n)
    assert same["identical"] is True and same["psnr_min"] == 99.0
    d = C.diff_report(a_n, b_n)
    assert d["frames"] == [60, 60] and "black" in d["a"] and "frozen" in d["b"]


def test_run_compare_without_review_makes_no_call(clips, tmp_path, no_network):
    res = C.run_compare(clips["a"], clips["b"], tmp_path / "cmp", window=(0.5, 1.0), criteria="1. Seams.",
                        review=False, rng=random.Random(1), height=H)
    out = tmp_path / "cmp"
    assert res["review"] is None
    data = json.loads((out / "compare.json").read_text())
    assert data["objective"]["frames"] == [60, 60]
    md = (out / "COMPARE.md").read_text()
    assert "Objective checks" in md and "not run" in md
    assert not (out / "review").exists()
    with pytest.raises(FileExistsError):                          # never overwrite a compare
        C.run_compare(clips["a"], clips["b"], out, window=(0.5, 1.0), criteria="x", review=False, height=H)


def test_run_compare_with_fake_review_maps_winner_through_key(clips, tmp_path):
    got = {}

    def fake_review(parts, prompt, task, out_dir, **kw):
        got.update(parts=parts, prompt=prompt, task=task)
        return {"text": "LEFT has seams.\nWINNER: LEFT, MARGIN: MARGINAL", "cost_usd": 0.004}
    res = C.run_compare(clips["a"], clips["b"], tmp_path / "cmp", window=(0.5, 1.0), criteria="1. Seams.",
                        review=True, rng=random.Random(3), height=H, reviewer=fake_review)
    key = json.loads((tmp_path / "cmp" / "KEY.json").read_text())
    assert res["review"]["verdict"] == {"winner": "LEFT", "margin": "MARGINAL"}
    assert res["review"]["winner_candidate"] == key["LEFT"]["candidate"]
    assert got["task"].startswith("vfx2:")
    assert "WINNER: <LEFT|RIGHT|NEITHER>, MARGIN: <CLEAR|MARGINAL>" in got["prompt"]
    for word in ("newer", "older", "v001", "v002", "proto", "version"):
        assert word not in got["prompt"].lower()
    assert [m for m, _, _ in got["parts"]] == ["video/mp4", "image/jpeg"]
    assert all("upload" in str(p) for _, p, _ in got["parts"])


def test_run_compare_unparsed_verdict_is_none(clips, tmp_path):
    res = C.run_compare(clips["a"], clips["b"], tmp_path / "cmp", window=(0.5, 1.0), criteria="x", review=True,
                        height=H, reviewer=lambda *a, **k: {"text": "both fine", "cost_usd": 0.0})
    assert res["review"]["verdict"] is None and res["review"]["winner_candidate"] is None


def test_synced_ab_and_step_sheet(clips, tmp_path):
    out = C.synced_ab(clips["a"], clips["b"], tmp_path / "ab.mp4", ("v001", "v002"), height=H)
    p = mediaqa.probe(out)
    assert p["height"] == H and p["width"] == 64
    sheet = C.step_sheet(clips["a"], clips["b"], [0, 10, 20], tmp_path / "steps.png")
    from PIL import Image
    im = Image.open(sheet)
    assert im.size == (64 * 2, 96 * 3)
