from datetime import datetime, timezone
from fractions import Fraction

import pytest

from travelstudio.core.models import (Analysis, FaceFrame, FacesPayload, ModelRun, MotionSample, SaliencePayload,
                                      SemanticPayload, Shot, ShotRelationship, TechnicalPayload, make_shot_id)

AID = "sha256:" + "ab" * 32
RUN = ModelRun(provider="local", model="opencv", created_at=datetime(2025, 3, 20, tzinfo=timezone.utc))


def test_shot_ids_and_bounds():
    s = Shot(shot_id=make_shot_id(AID, 30), asset_id=AID, index=1, src_in=30, src_out=90, rate="30000/1001",
             boundary_method="merged", recipe_version="shots@1")
    assert s.shot_id == "shot:abababababababab:000030"
    assert s.seconds() == Fraction(60 * 1001, 30000)
    with pytest.raises(ValueError):
        Shot(shot_id=make_shot_id(AID, 5), asset_id=AID, index=0, src_in=5, src_out=5, rate="30",
             boundary_method="whole_clip", recipe_version="shots@1")


def test_analysis_level_kind_pairing_and_payload_type():
    tp = TechnicalPayload(sample_frames=[0], has_audio=False)
    Analysis(analysis_id="x|technical", shot_id="x", asset_id=AID, level="L0", kind="technical", payload=tp,
             confidence=1.0, provenance=RUN, recipe_version="visual@1")
    with pytest.raises(ValueError):
        Analysis(analysis_id="x|technical", shot_id="x", asset_id=AID, level="L2", kind="technical", payload=tp,
                 confidence=1.0, provenance=RUN, recipe_version="visual@1")
    with pytest.raises(ValueError):   # payload kind must match analysis kind
        Analysis(analysis_id="x|faces", shot_id="x", asset_id=AID, level="L1", kind="faces", payload=tp,
                 confidence=1.0, provenance=RUN, recipe_version="visual@1")


def test_ok_needs_payload_blocked_does_not():
    with pytest.raises(ValueError):
        Analysis(analysis_id="x|semantic", shot_id="x", asset_id=AID, level="L2", kind="semantic", status="ok",
                 confidence=0, provenance=RUN, recipe_version="semantic@1")
    Analysis(analysis_id="x|semantic", shot_id="x", asset_id=AID, level="L2", kind="semantic",
             status="blocked_privacy", reason="faces present", confidence=0, provenance=RUN, recipe_version="semantic@1")


def test_payload_roundtrip_json_keeps_type():
    fp = FacesPayload(detector="yunet_2023mar", low=0.5, high=0.8, frames=[FaceFrame(frame=0, checked=True)])
    a = Analysis(analysis_id="x|faces", shot_id="x", asset_id=AID, level="L1", kind="faces", payload=fp,
                 confidence=1.0, provenance=RUN, recipe_version="visual@1")
    b = Analysis.model_validate_json(a.model_dump_json())
    assert isinstance(b.payload, FacesPayload) and b == a


def test_semantic_beat_enum_and_relationship_bounds():
    with pytest.raises(ValueError):
        SemanticPayload(emotional_beat="ecstatic")
    with pytest.raises(ValueError):
        ShotRelationship(a="x", b="y", kind="visual_similarity", score=1.2, directional=False,
                         method="hist_phash", version="1")


def test_schema_goldens_current():
    from travelstudio.core.schemas import REPO_SCHEMAS, check
    assert check(REPO_SCHEMAS) == []


def test_shot_id_must_match_asset_and_src_in():
    with pytest.raises(ValueError):
        Shot(shot_id=make_shot_id(AID, 5), asset_id=AID, index=0, src_in=6, src_out=9, rate="30",
             boundary_method="merged", recipe_version="shots@1")
    big = Shot(shot_id=make_shot_id(AID, 1234567), asset_id=AID, index=0, src_in=1234567, src_out=1234600,
               rate="30", boundary_method="merged", recipe_version="shots@1")
    assert big.shot_id.endswith(":1234567")


def test_non_ok_status_rules():
    tp = TechnicalPayload(sample_frames=[0], has_audio=False)
    kw = dict(analysis_id="x|technical", shot_id="x", asset_id=AID, level="L0", kind="technical",
              confidence=0, provenance=RUN, recipe_version="v@1")
    with pytest.raises(ValueError):   # non-ok must not carry a payload
        Analysis(status="unavailable", payload=tp, reason="r", **kw)
    for st in ("blocked_privacy", "blocked_budget", "error"):
        with pytest.raises(ValueError):   # reason required
            Analysis(status=st, **kw)
        with pytest.raises(ValueError):
            Analysis(status=st, reason="", **kw)
    Analysis(status="unavailable", **kw)


def test_payload_invariants():
    with pytest.raises(ValueError):
        FacesPayload(detector="d", low=0.8, high=0.8, frames=[])
    with pytest.raises(ValueError):
        SaliencePayload(candidate_frames=[1, 2], scores=[0.5], action_reaction=False, l2_eligible=False)
    with pytest.raises(ValueError):
        FaceFrame(frame=-1, checked=True)
    with pytest.raises(ValueError):
        FaceFrame(frame=0, checked=True, count=-1)
    with pytest.raises(ValueError):
        MotionSample(frame=-1, dx=0, dy=0, mag=0)
