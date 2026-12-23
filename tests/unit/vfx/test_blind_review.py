"""Two-pass creative review (blind Pass 1, intent Pass 2): leakage, naming, ordering, immutability, identity, sampling,
audio, schema, failure and promotion controls. Fake transports only: no network, no token."""
import json
import os
import stat
import subprocess

import pytest

from travelstudio.vfx import blind_review as B
from travelstudio.vfx import mediaqa
from travelstudio.vfx import review as R
from travelstudio.vfx import workspace as WSP
from travelstudio.vfx.manifest import Approval, FileRef

CFG = R.ReviewConfig(model="gemini-3.8-flash", gcp_project="test-project-01", gcp_location="global", price_in=0.75, price_out=3.75)
BRIEF = B.Brief(title="Incense to Starlight", logline="A wish made in a temple becomes the last firework.",
                central_effect="real incense smoke physically transforms into starlight",
                beats=["incense smoke", "smoke becomes points of light", "the same points carried into the harbour sky",
                       "the points become part of the real fireworks"],
                acceptance=["the transformation reads at phone size"],
                forbidden_terms=["incense", "smoke", "starlight", "stars", "firework", "fireworks", "harbour", "temple"])

P1 = {"chronology": [{"t_start": 0, "t_end": 1, "event": "a grey haze drifts", "basis": "observed", "confidence": "high"}],
      "visual_changes": {"appear_disappear_transform": [{"t": "0.5", "description": "small lights appear", "confidence": "medium"}],
                         "motion_and_transitions": [], "lighting_perspective_scale": [], "physical_interactions": [],
                         "connections_across_cuts": []},
      "artifacts": [], "memorable": {"t": "0.5", "description": "lights", "why": "contrast"}, "unclear": ["why lights appear"],
      "viewer_reaction": "Calm.", "limits": "no sound"}


def p2(audio="NOT_EVALUATED", n=4, rec="TARGETED_REVISION", perc="PARTIALLY_PERCEIVED", refs=("V1",), reading="CONFUSING_OR_UNCONVINCING",
       evaluation="COMPLETE", sev="major", aud=False):
    bc = {"beat": "x", "pass1_refs": list(refs), "perception": perc, "evaluation": evaluation, "explanation": "generic"}
    return {"findings": ["V1: small lights appear"], "central_effect": bc, "effect_reading": reading, "beats": [bc] * n,
            "visual_causality": "weak", "physical_plausibility": {"motion": "ok"}, "cinematic_impact": {"clarity": "low"},
            "concerns": [{"concern": "dots appear beside, not from, the haze", "kind": "creative", "severity": sev,
                          "evidence": ["V1", "own:0.5"], "audio_dependent": aud}],
            "recommended_action": rec, "action_rationale": "the haze itself never becomes the lights", "audio": audio}


def transport(texts, calls):
    it = iter(texts)

    def t(url, body, timeout):
        calls.append(body)
        x = next(it)
        if isinstance(x, BaseException):
            raise x
        return {"candidates": [{"content": {"parts": [{"text": x}]}}],
                "usageMetadata": {"promptTokenCount": 5000, "candidatesTokenCount": 800}}
    return t


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TS_VFX_ROOT", str(tmp_path / "vfx"))
    monkeypatch.setattr(R, "adc_token", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no token in tests")))
    src = tmp_path / "Incense_to_Starlight_r1_review.mp4"          # a revealing name + revealing metadata + audio
    subprocess.run([mediaqa.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=108x192:rate=30000/1001:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-metadata", "title=Incense to Starlight",
                    "-metadata", "comment=smoke becomes stars", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(src)], check=True)
    return tmp_path, src


def text_parts(body):
    return [p["text"] for p in body["contents"][0]["parts"] if "text" in p]


def run_p1(tmp, src, calls, replies=None, fps=8.0):
    prep = B.prepare(src, tmp / "run", height=192)
    out = B.pass1(prep, tmp / "run", BRIEF, fps=fps, transport=transport(replies or [json.dumps(P1)], calls), config=CFG)
    return prep, out


def test_prepare_is_opaque_silent_and_stripped(env):
    tmp, src = env
    prep = B.prepare(src, tmp / "run", height=192)
    up = tmp / "run" / "upload" / (prep["clip_id"] + ".mp4")
    assert B.OPAQUE.match(up.name) and "incense" not in up.name.lower()
    assert not prep["upload_streams"]["has_audio"]
    tags = B._container_tags(up)
    assert not {"title", "comment"} & {k.lower() for k in tags}
    assert json.loads((tmp / "run" / "key" / "KEY.json").read_text())["source"] == str(src)   # key stays local


def test_pass1_sends_no_brief(env):
    tmp, src = env
    calls = []
    prep, out = run_p1(tmp, src, calls)
    body = calls[0]
    sent = " ".join(text_parts(body)).lower()
    for w in BRIEF.leak_terms() + [BRIEF.logline.lower(), BRIEF.central_effect.lower()]:   # ("transforming" is in the generic question B for every clip)
        assert w.lower() not in sent, w
    vid = [p for p in body["contents"][0]["parts"] if "inlineData" in p]
    assert len(vid) == 1 and vid[0]["videoMetadata"] == {"fps": 8.0}       # one silent clip, dense sampling
    fr = out["frozen"]
    assert fr["brief_sent"] is False and fr["audio_sent"] is False and fr["temporal_continuity_evaluated"] is True
    assert fr["upload_sha256"] == prep["upload_sha256"] and fr["model"] == "gemini-3.8-flash"


def test_leak_guard_refuses_before_any_send(env, monkeypatch):
    tmp, src = env
    calls = []
    monkeypatch.setattr(B, "PASS1_PROMPT", B.PASS1_PROMPT + " Look for the starlight.")
    prep = B.prepare(src, tmp / "run", height=192)
    with pytest.raises(B.ReviewError, match="leakage"):
        B.pass1(prep, tmp / "run", BRIEF, transport=transport([json.dumps(P1)], calls), config=CFG)
    assert calls == []


def test_non_opaque_upload_refused(env):
    tmp, src = env
    prep = B.prepare(src, tmp / "run", height=192)
    bad = dict(prep, upload=str(src), clip_id="Incense_to_Starlight_r1_review")
    with pytest.raises(B.ReviewError, match="opaque"):
        B.pass1(bad, tmp / "run", BRIEF, transport=transport([json.dumps(P1)], []), config=CFG)


def test_pass2_before_pass1_refused(env):
    tmp, src = env
    calls = []
    prep = B.prepare(src, tmp / "run", height=192)
    with pytest.raises(B.ReviewError, match="not been run"):
        B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2())], calls), config=CFG)
    assert calls == []


def test_pass1_frozen_readonly_and_tamper_detected(env):
    tmp, src = env
    calls = []
    prep, _ = run_p1(tmp, src, calls)
    rp = tmp / "run" / "pass1" / "report.json"
    assert not (os.stat(rp).st_mode & stat.S_IWUSR)
    with pytest.raises(B.ReviewError, match="already frozen"):
        B.pass1(prep, tmp / "run", BRIEF, transport=transport([json.dumps(P1)], calls), config=CFG)
    os.chmod(rp, 0o644); rp.write_text(rp.read_text().replace("Calm.", "Magical transformation."))
    with pytest.raises(B.ReviewError, match="changed after it was frozen"):
        B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2())], calls), config=CFG)
    assert len(calls) == 1


def test_pass2_same_video_and_gets_brief_and_frozen_report(env):
    tmp, src = env
    calls = []
    prep, out = run_p1(tmp, src, calls)
    r2 = B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2(audio="EXCELLENT"))], calls), config=CFG)
    body = calls[1]
    sent = " ".join(text_parts(body))
    assert BRIEF.central_effect in sent and out["frozen"]["report_sha256"] in sent
    rep1 = B.Pass1Report.model_validate_json((tmp / "run" / "pass1" / "report.json").read_text())
    assert B.pass1_index(rep1)[0] in sent                                         # the frozen report, numbered
    assert body["contents"][0]["parts"][0]["inlineData"]["data"] == calls[0]["contents"][0]["parts"][0]["inlineData"]["data"]
    assert r2["report"].audio == "NOT_EVALUATED"                                  # a fabricated audio verdict is discarded
    assert r2["meta"]["pass1_report_sha256"] == out["frozen"]["report_sha256"]


def test_pass2_refuses_different_video(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    up = tmp / "run" / "upload" / (prep["clip_id"] + ".mp4")
    up.write_bytes(up.read_bytes() + b"x")
    with pytest.raises(B.ReviewError, match="same video"):
        B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2())], []), config=CFG)


def test_sparse_sampling_marked_and_propagated(env):
    tmp, src = env
    calls = []
    prep, out = run_p1(tmp, src, calls, fps=1.0)
    assert out["frozen"]["temporal_continuity_evaluated"] is False
    B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2())], calls), config=CFG)
    assert B.MOTION_LOW in " ".join(text_parts(calls[1]))
    g = B.decide("hero_proof", "PASS", "VERIFY.md", tmp / "run")
    assert any("temporal continuity not evaluated" in b for b in g.advisory_signals)


def test_invalid_report_fails_closed(env):
    tmp, src = env
    prep = B.prepare(src, tmp / "run", height=192)
    with pytest.raises(B.ReviewError, match="nothing frozen"):
        B.pass1(prep, tmp / "run", BRIEF, transport=transport(['{"chronology": []}'], []), config=CFG)
    assert not (tmp / "run" / "pass1" / "FROZEN.json").exists()
    with pytest.raises(B.ReviewError):
        B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2())], []), config=CFG)


def test_transport_failure_fails_closed(env):
    tmp, src = env
    prep = B.prepare(src, tmp / "run", height=192)
    with pytest.raises(TimeoutError):
        B.pass1(prep, tmp / "run", BRIEF, transport=transport([TimeoutError("vertex")], []), config=CFG)
    assert not (tmp / "run" / "pass1" / "report.json").exists()
    assert any(r[0].endswith(":unconfirmed") for r in R.ledger().execute("select task from cost_ledger"))


def test_pass2_beat_count_validated(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    with pytest.raises(B.ReviewError, match="beats"):
        B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2(n=2))], []), config=CFG)


def test_gate_is_advisory_only_technical_fail_blocks(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2(rec="ACCEPT", perc="CLEARLY_PERCEIVED", reading="UNDERSTANDABLE", sev="minor"))], []), config=CFG)
    ok = B.decide("full_reel", "PASS", "VERIFY.md", tmp / "run")
    assert ok.advisory_signals == [] and not ok.technical_blocks and ok.stop_for_owner and ok.audio == "NOT_EVALUATED"
    assert ok.promotable_by_ai is False and ok.discardable_by_ai is False
    bad = B.decide("full_reel", "FAIL", "VERIFY.md", tmp / "run")
    assert bad.technical_blocks                                   # a positive creative review cannot override it
    for k in ("promotable_by_ai", "discardable_by_ai"):
        with pytest.raises(Exception):
            B.GateReport(**{**ok.model_dump(), k: True})


def test_technically_perfect_but_unperceived_is_flagged_not_blocked(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2(rec="CREATIVE_REDESIGN", perc="NOT_PERCEIVED"))], []), config=CFG)
    g = B.decide("full_reel", "PASS", "VERIFY.md", tmp / "run")
    assert not g.technical_blocks and g.recommended_action == "CREATIVE_REDESIGN"
    assert any("NOT_PERCEIVED" in x and "owner" in x for x in g.advisory_signals)
    assert g.major_concerns == ["dots appear beside, not from, the haze"]


def test_pass2_must_cite_existing_pass1_items(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    with pytest.raises(B.ReviewError, match="do not exist"):
        B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2(refs=("E9",)))], []), config=CFG)


def test_audio_dependent_judgements_marked_incomplete(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    B.pass2(prep, tmp / "run", BRIEF.model_copy(update={"sound_role": "a heartbeat is heard"}),
            transport=transport([json.dumps(p2(evaluation="INCOMPLETE_AUDIO_DEPENDENT", aud=True, reading="SOUND_DEPENDENT"))], []), config=CFG)
    g = B.decide("full_reel", "PASS", "VERIFY.md", tmp / "run")
    assert g.effect_reading == "SOUND_DEPENDENT" and g.audio_dependent_incomplete
    assert any("audio-dependent" in x for x in g.advisory_signals)


def test_fresh_run_dir_required(env):
    tmp, src = env
    B.prepare(src, tmp / "run", height=192)
    with pytest.raises(FileExistsError):
        B.prepare(src, tmp / "run", height=192)


def test_promote_refuses_non_owner_approval(env):
    tmp, src = env
    ap = Approval(decision="approve_final", by="ai:gemini blind_review", assets=[FileRef.of(src)])
    with pytest.raises(WSP.PromotionError, match="only the owner"):
        WSP.promote(tmp / "nowhere" / "v001", ap)


def test_codex_request_is_neutral_and_separates_sources(env):
    tmp, src = env
    prep, _ = run_p1(tmp, src, [])
    B.pass2(prep, tmp / "run", BRIEF, transport=transport([json.dumps(p2())], []), config=CFG)
    md = B.codex_request([src], [tmp / "run"], BRIEF, ["the points ride the measured smoke flow"])
    for h in B.CODEX_SECTIONS:
        assert h in md
    assert md.index("inspect the media yourself") < md.index("production brief") < md.index("implementation claims")
    assert md.index("inspect the media yourself") < md.index("frozen two-pass")
    assert "?" not in md                                       # no leading questions
    assert json.loads((tmp / "run" / "pass1" / "FROZEN.json").read_text())["report_sha256"][:16] in md
    assert "never present it as your own" in md.lower()


def test_guard_hook_treats_two_pass_review_as_paid():
    import importlib.util
    from pathlib import Path as _P
    spec = importlib.util.spec_from_file_location("g", _P(__file__).resolve().parents[3] / ".claude" / "hooks" / "vfx_guard.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    for cmd in ("travelstudio vfx review blind x.mp4 --brief b.json --out o --gate hero_proof --technical PASS",
                "travelstudio vfx review blind-pass2 run --brief b.json --gate hero_proof --technical PASS",
                "python -c 'from travelstudio.vfx import blind_review as B; B.pass1()'",
                "python -m travelstudio.vfx.blind_review"):
        assert g.PAID.search(cmd), cmd
    assert not g.PAID.search("travelstudio vfx review spent")
