from pathlib import Path
from types import SimpleNamespace

import pytest

from travelstudio.analysis.speech import analyze_speech, speech_by_shot
from travelstudio.core.config import AnalysisConfig
from travelstudio.core.models import AssetKind, MediaAsset, Shot, SpeechSegment, make_shot_id

AID = "sha256:" + "56" * 32


def asset(clip):
    return MediaAsset(asset_id=AID, paths=[str(clip)], size=1, kind=AssetKind.VIDEO, format="mp4", rate="25",
                      frame_count=25, duration=1.0)


def shots():
    return [Shot(shot_id=make_shot_id(AID, a), asset_id=AID, index=i, src_in=a, src_out=b, rate="25",
                 boundary_method="scdet", recipe_version="shots@1") for i, (a, b) in enumerate([(0, 10), (10, 25)])]


def test_speech_by_shot_overlap_and_ratio():
    seg = SpeechSegment(start=0.2, end=0.6, text="hello", avg_logprob=-0.2, no_speech_prob=0.05)
    out = speech_by_shot(asset("x"), shots(), [seg], "small")
    first, second = (a.payload for a in out)
    assert first.segments == [seg] and abs(first.speech_ratio - 0.5) < 1e-6     # 0.2..0.4 of a 0.4 s shot
    assert second.segments == [seg] and abs(second.speech_ratio - 0.2 / 0.6) < 1e-6
    assert all(a.kind == "speech" and a.level == "L1" for a in out)


class FakeModel:
    def transcribe(self, audio, **kw):
        assert kw["vad_filter"] is True
        segs = [SimpleNamespace(start=0.1, end=0.3, text=" hi ", avg_logprob=-0.3, no_speech_prob=0.1)]
        return iter(segs), SimpleNamespace(language="en", language_probability=0.8)

    def detect_language(self, audio=None, **kw):
        return "en", 0.8, [("en", 0.8), ("hi", 0.1)]


def test_analyze_speech_with_injected_model(media):
    out = analyze_speech(asset(media["canon25"]), media["canon25"], shots(), AnalysisConfig(),
                         model_loader=lambda name, compute: FakeModel())
    assert out[0]["payload"]["segments"][0]["text"] == "hi" and out[0]["payload"]["language"] == "unknown"


def test_long_enough_voiced_span_gets_restricted_label(media):
    class Longer(FakeModel):
        def transcribe(self, audio, **kw):
            segs = [SimpleNamespace(start=0.0, end=2.5, text=" hi ", avg_logprob=-0.3, no_speech_prob=0.1)]
            return iter(segs), SimpleNamespace(language="en", language_probability=0.8)
    long_shots = [Shot(shot_id=make_shot_id(AID, 0), asset_id=AID, index=0, src_in=0, src_out=100, rate="25",
                       boundary_method="scdet", recipe_version="shots@1")]
    a = asset(media["canon25"]).model_copy(update={"frame_count": 100, "duration": 4.0})
    out = analyze_speech(a, media["canon25"], long_shots, AnalysisConfig(), model_loader=lambda name, compute: Longer())
    assert out[0]["payload"]["language"] == "en" and out[0]["payload"]["language_raw"] == "en"


def test_no_audio_means_no_speech(tmp_path, media):
    from tests.unit.test_frames import ramp_clip
    clip = ramp_clip(tmp_path / "silent.mp4")
    out = analyze_speech(asset(clip), clip, shots(), AnalysisConfig(), model_loader=lambda *a: pytest.fail("loaded"))
    assert all(a["payload"]["speech_ratio"] == 0 and a["payload"]["language"] is None for a in out)


@pytest.mark.slow
def test_real_whisper_loads_offline(media):
    if not (Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base").exists():
        pytest.skip("whisper base not cached")
    out = analyze_speech(asset(media["canon25"]), media["canon25"], shots(), AnalysisConfig(whisper_model="base"))
    assert len(out) == 2
