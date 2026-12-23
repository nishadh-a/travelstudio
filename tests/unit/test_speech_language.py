"""speech@2: language restricted to en/hi/mr with an `unknown` fallback (owner-approved)."""
from types import SimpleNamespace

import numpy as np
import pytest

from travelstudio.analysis import pipeline as pipeline_mod
from travelstudio.analysis.speech import (RECIPE, SPEECH_RECIPE, analyze_speech, restrict_language,
                                          top_language)
from travelstudio.core import models
from travelstudio.core.config import AnalysisConfig
from travelstudio.core.models import AssetKind, MediaAsset, Shot, SpeechPayload, make_shot_id

AID = "sha256:" + "56" * 32


# ---------- pure decision ----------

def test_recipe_constants_are_versioned():
    assert SPEECH_RECIPE == RECIPE.id == "speech@2"
    assert (RECIPE.labels, RECIPE.min_renorm, RECIPE.min_raw, RECIPE.min_voiced_s) == (("en", "hi", "mr"), 0.6, 0.15, 2.0)
    assert RECIPE.method == "whisper_restricted@1"


def test_clear_english():
    assert restrict_language({"en": 0.9, "hi": 0.05, "ko": 0.05}, 5.0, RECIPE) == ("en", pytest.approx(0.9 / 0.95))


def test_ko_dominant_with_hi_mass_is_hi():
    # restricted mass 0.3; hi renormalised 0.667 >= 0.6 and raw 0.2 >= 0.15
    label, prob = restrict_language({"ko": 0.7, "hi": 0.2, "en": 0.05, "mr": 0.05}, 5.0, RECIPE)
    assert label == "hi" and prob == pytest.approx(0.2 / 0.3)


def test_ko_dominant_with_little_hi_mass_is_unknown():
    assert restrict_language({"ko": 0.85, "hi": 0.1, "en": 0.03, "mr": 0.02}, 5.0, RECIPE) == ("unknown", None)


def test_ko_dominant_with_split_restricted_mass_is_unknown():
    # raw hi 0.2 ok, but renormalised 0.2/0.5 = 0.4 < 0.6
    assert restrict_language({"ko": 0.5, "hi": 0.2, "en": 0.2, "mr": 0.1}, 5.0, RECIPE)[0] == "unknown"


def test_zh_bystander_chatter_is_unknown_and_raw_is_zh():
    probs = {"zh": 0.9, "hi": 0.05, "en": 0.02, "mr": 0.01, "ko": 0.02}
    assert restrict_language(probs, 6.0, RECIPE) == ("unknown", None)
    assert top_language(probs) == ("zh", 0.9)


def test_short_voiced_is_unknown():
    assert restrict_language({"en": 0.99}, 1.99, RECIPE) == ("unknown", None)
    assert restrict_language({"en": 0.99}, 2.0, RECIPE)[0] == "en"


def test_empty_is_none():
    assert restrict_language({}, 5.0, RECIPE) == (None, None)
    assert top_language({}) == (None, None)


def test_zero_restricted_mass_is_unknown():
    assert restrict_language({"ko": 1.0, "hi": 0.0}, 5.0, RECIPE) == ("unknown", None)


def test_ties_are_deterministic():
    a = restrict_language({"hi": 0.3, "en": 0.3, "mr": 0.0, "ko": 0.4}, 5.0, RECIPE)
    b = restrict_language({"mr": 0.0, "ko": 0.4, "en": 0.3, "hi": 0.3}, 5.0, RECIPE)
    assert a == b == ("unknown", None)       # renormalised 0.5 < 0.6; order of the dict never matters
    assert top_language({"hi": 0.5, "en": 0.5}) == ("en", 0.5)        # ties break by language code
    assert restrict_language({"hi": 0.5, "en": 0.5}, 5.0, RECIPE)[0] == "unknown"


def test_labels_outside_set_never_chosen():
    for lang in ("ne", "nn", "jw", "ml", "vi", "ko", "zh"):
        assert restrict_language({lang: 0.97, "hi": 0.01}, 9.0, RECIPE)[0] == "unknown"


# ---------- payload + migration ----------

def test_schema_versions_bumped():
    assert models.SCHEMA_VERSIONS["SpeechPayload"] == "1.1.0" and models.SCHEMA_VERSIONS["Analysis"] == "1.3.0"


def _old(language, prob, segs=()):
    return {"schema_version": "1.0.0", "kind": "speech", "model": "faster-whisper-small", "language": language,
            "language_prob": prob, "segments": list(segs), "speech_ratio": 0.5}


def _seg(a, b):
    return {"schema_version": "1.0.0", "start": a, "end": b, "text": "x", "avg_logprob": -0.1, "no_speech_prob": 0.1}


def test_migration_keeps_confident_in_set_language():
    p = SpeechPayload.model_validate(_old("hi", 0.9, [_seg(0, 3)]))
    assert (p.schema_version, p.language, p.language_prob, p.language_raw, p.language_raw_prob) == \
        ("1.1.0", "hi", 0.9, "hi", 0.9)
    assert p.language_method == "migrated_from_speech@1"


@pytest.mark.parametrize("lang,prob,segs", [("ko", 0.9, [_seg(0, 3)]), ("zh", 0.99, [_seg(0, 3)]),
                                            ("en", 0.5, [_seg(0, 3)]), ("en", 0.95, [_seg(0, 1.0)])])
def test_migration_unknown_when_rule_not_satisfied(lang, prob, segs):
    p = SpeechPayload.model_validate(_old(lang, prob, segs))
    assert p.language == "unknown" and p.language_prob is None
    assert p.language_raw == lang and p.language_raw_prob == prob


def test_migration_no_speech_stays_none():
    p = SpeechPayload.model_validate(_old(None, None))
    assert p.language is None and p.language_raw is None and p.language_prob is None


def test_new_payload_rejects_out_of_set_language():
    with pytest.raises(ValueError):
        SpeechPayload(model="m", language="ko", speech_ratio=0.1)


def test_old_analysis_row_loads_through_nested_migration():
    from travelstudio.core.models import Analysis, ModelRun
    from datetime import datetime, timezone
    run = ModelRun(provider="local", model="m", created_at=datetime.now(timezone.utc))
    row = Analysis(analysis_id="x|speech", shot_id="shot:" + "a" * 16 + ":000000", asset_id=AID, level="L1",
                   kind="speech", payload=SpeechPayload(model="m", speech_ratio=0.0), confidence=1.0,
                   provenance=run, recipe_version="speech@1").model_dump(mode="json")
    row["schema_version"] = "1.1.0"
    row["payload"] = _old("hi", 0.9, [_seg(0, 3)])
    a = Analysis.model_validate(row)
    assert a.schema_version == "1.3.0" and a.payload.language == "hi" and a.payload.schema_version == "1.1.0"


# ---------- jobs ----------

def _proxy_and_shots():
    from fractions import Fraction
    from travelstudio.core.models import ProxyRecord
    p = ProxyRecord(asset_id=AID, method="generated", path="/x/p.mp4", frame_count=90, recipe_version="r@1")
    s = [Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=90, rate=Fraction(30),
              boundary_method="whole_clip", recipe_version="shots@1")]
    return p, s


def test_speech_job_hash_includes_recipe_and_nothing_else_changes(monkeypatch):
    p, s = _proxy_and_shots()
    acfg = AnalysisConfig()
    before_speech = pipeline_mod._speech_hash(s, p, acfg)
    before_shots = pipeline_mod._shots_hash(p, acfg)
    monkeypatch.setattr(pipeline_mod, "SPEECH_RECIPE", "speech@1")
    assert pipeline_mod._speech_hash(s, p, acfg) != before_speech        # recipe is an input of the speech job
    assert pipeline_mod._shots_hash(p, acfg) == before_shots              # shots/visual hashes are untouched
    import inspect
    src = inspect.getsource(pipeline_mod)
    uses = [l for l in src.splitlines() if "SPEECH_RECIPE" in l]
    assert not any("yunet" in l or "vis_cfg" in l or "visual" in l for l in uses)      # visual job inputs untouched
    assert len(uses) == 3          # import, _speech_hash, the speech stage's recipe arg


def test_pipeline_runs_speech_under_new_recipe():
    assert pipeline_mod.SPEECH_RECIPE == "speech@2"


def test_semantic_cache_key_ignores_speech_context(tmp_path):
    from tests.unit.test_semantic_v2 import _T, _gw, pl, vprov
    from travelstudio.inference.tasks import SEMANTIC_TASK
    t = _T()
    g = _gw(tmp_path, vprov(), t)
    hi = SpeechPayload(model="m", language="hi", language_prob=0.9, speech_ratio=0.5)
    en = SpeechPayload(model="m", language="en", language_prob=0.8, language_raw="ko", speech_ratio=0.9)
    a = g.infer(SEMANTIC_TASK, pl("none"), context={"speech": hi})
    b = g.infer(SEMANTIC_TASK, pl("none"), context={"speech": en})
    assert a.run.params["cache_key"] == b.run.params["cache_key"] and b.run.cache_hit and len(t.requests) == 1


# ---------- analyze_speech flow ----------

def asset(clip):
    return MediaAsset(asset_id=AID, paths=[str(clip)], size=1, kind=AssetKind.VIDEO, format="mp4", rate="25",
                      frame_count=200, duration=8.0)


def shots():
    return [Shot(shot_id=make_shot_id(AID, a), asset_id=AID, index=i, src_in=a, src_out=b, rate="25",
                 boundary_method="scdet", recipe_version="shots@1") for i, (a, b) in enumerate([(0, 100), (100, 200)])]


class Model:
    """Auto-picks `auto`; detection says `probs`; records forced-language transcriptions."""
    def __init__(self, auto, probs):
        self.auto, self.probs, self.forced = auto, probs, []

    def transcribe(self, audio, **kw):
        lang = kw.get("language")
        if lang:
            self.forced.append((lang, len(audio)))
            segs = [SimpleNamespace(start=0.0, end=1.5, text=f" forced {lang} ", avg_logprob=-0.2, no_speech_prob=0.1)]
            return iter(segs), SimpleNamespace(language=lang, language_probability=1.0)
        segs = [SimpleNamespace(start=0.2, end=2.9, text=" a ", avg_logprob=-0.2, no_speech_prob=0.1),
                SimpleNamespace(start=4.2, end=7.5, text=" b ", avg_logprob=-0.2, no_speech_prob=0.1)]
        return iter(segs), SimpleNamespace(language=self.auto, language_probability=0.9)

    def detect_language(self, audio=None, **kw):
        ranked = sorted(self.probs.items(), key=lambda kv: -kv[1])
        if not ranked:
            return None, 0.0, []
        return ranked[0][0], ranked[0][1], ranked


@pytest.fixture
def audio4s(monkeypatch):
    monkeypatch.setattr("travelstudio.analysis.speech.read_audio", lambda *a, **k: np.zeros(16000 * 8, np.float32))


def _run(model, tmp_path):
    return analyze_speech(asset(tmp_path / "x.mp4"), tmp_path / "x.mp4", shots(), AnalysisConfig(),
                          model_loader=lambda n, c: model)


def test_retranscribes_only_when_label_differs_from_auto(audio4s, tmp_path):
    m = Model("en", {"en": 0.9, "hi": 0.05, "ko": 0.05})
    out = _run(m, tmp_path)
    assert m.forced == []                                          # label == whisper's own pick: nothing redone
    p = out[0]["payload"]
    assert (p["language"], p["language_raw"], p["language_method"]) == ("en", "en", "whisper_restricted@1")
    assert p["language_prob"] == pytest.approx(0.9 / 0.95) and p["language_raw_prob"] == 0.9


def test_retranscribes_in_set_label_that_differs(audio4s, tmp_path):
    m = Model("ko", {"ko": 0.7, "hi": 0.2, "en": 0.05, "mr": 0.05})
    out = _run(m, tmp_path)
    assert {l for l, _ in m.forced} == {"hi"} and len(m.forced) == 2        # one per speech-bearing shot
    p = out[0]["payload"]
    assert p["language"] == "hi" and p["language_raw"] == "ko"
    assert p["segments"][0]["text"] == "a" and p["segments"][0]["start"] == 0.2      # auto timings/text untouched
    assert p["forced_segments"][0]["text"] == "forced hi"


def test_unknown_is_not_retranscribed_and_raw_is_kept(audio4s, tmp_path):
    m = Model("zh", {"zh": 0.9, "hi": 0.05, "en": 0.05})
    out = _run(m, tmp_path)
    assert m.forced == []
    p = out[0]["payload"]
    assert p["language"] == "unknown" and p["language_prob"] is None
    assert p["language_raw"] == "zh" and p["language_raw_prob"] == 0.9


def test_shot_without_speech_has_no_language(audio4s, tmp_path):
    class OneSeg(Model):
        def transcribe(self, audio, **kw):
            segs = [SimpleNamespace(start=0.1, end=2.4, text="a", avg_logprob=-0.2, no_speech_prob=0.1)]
            return iter(segs), SimpleNamespace(language="en", language_probability=0.9)
    out = _run(OneSeg("en", {"en": 1.0}), tmp_path)
    assert out[1]["payload"]["language"] is None and out[1]["payload"]["language_method"] is None
    assert out[0]["payload"]["language"] == "en"


def test_short_voiced_shot_is_unknown(audio4s, tmp_path):
    class Short(Model):
        def transcribe(self, audio, **kw):
            segs = [SimpleNamespace(start=0.1, end=1.0, text="a", avg_logprob=-0.2, no_speech_prob=0.1)]
            return iter(segs), SimpleNamespace(language="en", language_probability=0.9)
    out = _run(Short("en", {"en": 1.0}), tmp_path)
    assert out[0]["payload"]["language"] == "unknown" and out[0]["payload"]["language_raw"] == "en"


def test_forced_pass_never_changes_segments_so_salience_and_cache_key_are_stable(audio4s, tmp_path):
    from fractions import Fraction
    from travelstudio.analysis.salience import select_frames
    from travelstudio.core.models import FaceFrame, FacesPayload, TechnicalPayload
    fr = list(range(0, 200, 5))
    tech = TechnicalPayload(sample_frames=fr, has_audio=True, sharpness=100.0, exposure_mean=100.0,
                            audio_envelope=[-30.0 + (i % 7) for i in range(len(fr))])
    faces = FacesPayload(detector="d", low=0.5, high=0.8,
                         frames=[FaceFrame(frame=i, checked=True, count=1, largest_area_pct=5.0) for i in fr])
    outs = {}
    for name, model in (("no_retranscribe", Model("hi", {"hi": 0.9, "en": 0.05, "ko": 0.05})),
                        ("retranscribe", Model("ko", {"ko": 0.7, "hi": 0.2, "en": 0.05, "mr": 0.05}))):
        outs[name] = _run(model, tmp_path)
        assert bool(model.forced) == (name == "retranscribe")
    for k in (0, 1):
        a, b = outs["no_retranscribe"][k]["payload"], outs["retranscribe"][k]["payload"]
        assert a["segments"] == b["segments"] and a["speech_ratio"] == b["speech_ratio"]
        sa, sb = SpeechPayload.model_validate(a), SpeechPayload.model_validate(b)
        shot = shots()[k]
        pa = select_frames(shot, tech, faces, sa, Fraction(25), AnalysisConfig())
        pb = select_frames(shot, tech, faces, sb, Fraction(25), AnalysisConfig())
        assert pa.candidate_frames == pb.candidate_frames       # => frame_refs, payload_hash, cache_key unchanged


def test_empty_forced_pass_keeps_auto_segments_and_label(audio4s, tmp_path):
    class EmptyForced(Model):
        def transcribe(self, audio, **kw):
            if kw.get("language"):
                return iter([]), SimpleNamespace(language=kw["language"], language_probability=1.0)
            return super().transcribe(audio, **kw)
    out = _run(EmptyForced("ko", {"ko": 0.7, "hi": 0.2, "en": 0.05, "mr": 0.05}), tmp_path)
    p = out[0]["payload"]
    assert p["language"] == "hi" and len(p["segments"]) == 1 and p["forced_segments"] == []


def test_speech_with_empty_distribution_is_unknown_not_none(audio4s, tmp_path):
    out = _run(Model("en", {}), tmp_path)
    p = out[0]["payload"]
    assert p["segments"] and p["language"] == "unknown" and p["language_prob"] is None
    assert out[0]["confidence"] != 1.0


def test_unknown_confidence_is_not_one(audio4s, tmp_path):
    out = _run(Model("zh", {"zh": 0.9, "hi": 0.05, "en": 0.05}), tmp_path)
    assert out[0]["payload"]["language"] == "unknown" and out[0]["confidence"] == 0.0
