"""M3 T7: editorial data contracts (models, digests, path rejection, determinism)."""
import json
from datetime import datetime, timezone
from fractions import Fraction

import pytest
from pydantic import ValidationError

from travelstudio.core import models, schemas
from travelstudio.core.models import (CreativeRecipe, EditDecision, EditOverride, FramingParams, FramingRecipe,
                                      RenderSegment, ReviewDecision, Timeline, canonical_json, make_edit_id,
                                      make_segment_key)

AID = "sha256:" + "ab" * 32
TL = "timeline:cp4-a"
NTSC = Fraction(30000, 1001)
FR = FramingRecipe()


def _dec(**kw):
    base = dict(edit_id=make_edit_id(TL, "V1", 0), timeline_id=TL, seq=0, track="V1", asset_id=AID,
                src_rate="30000/1001", src_in=0, src_out=300, src_real_in="0", src_real_out="10010/1000",
                tl_in=0, tl_out=300, audio_sync_required=False, framing_recipe_id=FR.recipe_id,
                framing_recipe_digest=FR.digest(), audio_role="location", decision_source="planner",
                rationale="opening wide")
    base.update(kw)
    return EditDecision(**base)


# --- registration + goldens ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["FramingRecipe", "CreativeRecipe", "EditOverride", "EditMarker", "EditDecision",
                                  "Timeline", "ReviewDecision", "RenderSegment"])
def test_editorial_models_registered_with_goldens(name):
    assert name in models.SCHEMA_VERSIONS
    assert (schemas.REPO_SCHEMAS / f"{name}.json").read_text() == schemas.schema_json(name)


# --- framing recipe moved into core: same semantics, same digests as T8 --------------------------------------
@pytest.mark.parametrize("rid", ["blurred_fill@1", "fill_frame@1", "pillarbox@1", "crop_reframe@1"])
def test_framing_digests_match_render_framing(rid):
    from travelstudio.render import framing as rf
    core = FramingRecipe(recipe_id=rid, params=FramingParams(blur_sigma=14))
    t8 = rf.FramingRecipe(recipe_id=rid, params=rf.FramingParams(blur_sigma=14))
    assert core.digest() == t8.digest()
    assert core.model_dump(mode="json") == t8.model_dump(mode="json")
    assert core.kind == rid.split("@")[0]
    assert FramingRecipe().digest() == rf.FramingRecipe().digest()


# literal digests of the T8 (bf565d5) default recipes: any change to the framing models or their dump breaks these
T8_DIGESTS = {
    "blurred_fill@1": "1f8a14c518e3182b1e586cf74a07490317b0407113fa2424c71dea78476a6f4b",
    "fill_frame@1": "3b6ad2862ff1340a5d7ed4b33b2d24954179bb62020126ca14421442f1c6a33f",
    "pillarbox@1": "2855fdb17343585ed0de365eb7044a21b830f4b06134ea04d7fd46e4a412066a",
    "crop_reframe@1": "6536b14c9adaf44484fd933b5a79561684b970786ef442b1397444a0716889e7",
}


@pytest.mark.parametrize("rid", sorted(T8_DIGESTS))
def test_framing_digests_pinned(rid):
    assert FramingRecipe(recipe_id=rid).digest() == T8_DIGESTS[rid]
    assert CreativeRecipe.from_framing(FramingRecipe(recipe_id=rid)).digest() == T8_DIGESTS[rid]


def test_framing_params_ranges_kept():
    with pytest.raises(ValidationError):
        FramingParams(bg_brightness=0.2)          # may only darken
    with pytest.raises(ValidationError):
        FramingParams(bogus=1)
    with pytest.raises(ValidationError):
        FramingRecipe(recipe_id="ken_burns@1")


# --- CreativeRecipe ------------------------------------------------------------------------------------------
def test_creative_recipe_kinds_and_digest():
    r = CreativeRecipe(recipe_id="conform_policy@1", kind="conform_policy", version=1, params={"a": 1},
                       source="default")
    same = CreativeRecipe(recipe_id="conform_policy@1", kind="conform_policy", version=1, params={"a": 1},
                          source="owner")
    assert r.digest() == same.digest()           # source is provenance, not identity
    assert r.digest() != CreativeRecipe(recipe_id="conform_policy@1", kind="conform_policy", version=1,
                                        params={"a": 2}, source="default").digest()
    with pytest.raises(ValidationError):
        CreativeRecipe(recipe_id="x@1", kind="colour_grade", version=1, params={}, source="default")
    with pytest.raises(ValidationError):         # id must carry the version
        CreativeRecipe(recipe_id="conform_policy@2", kind="conform_policy", version=1, params={}, source="default")


def test_framing_creative_recipe_keeps_t8_digest():
    fr = FramingRecipe(params=FramingParams(vignette=0.0))
    cr = CreativeRecipe.from_framing(fr, source="owner")
    assert cr.kind == "framing" and cr.recipe_id == "blurred_fill@1" and cr.version == 1
    assert cr.digest() == fr.digest()
    assert cr.as_framing() == fr
    with pytest.raises(ValidationError):         # framing params are validated as FramingParams
        CreativeRecipe(recipe_id="blurred_fill@1", kind="framing", version=1, params={"blur_sigma": -1},
                       source="default")


# --- EditDecision --------------------------------------------------------------------------------------------
def test_edit_decision_roundtrip_exact_rationals():
    d = _dec()
    j = json.loads(d.model_dump_json())
    assert j["src_rate"] == "30000/1001" and j["tl_rate"] == "30000/1001"
    assert j["src_real_out"] == "1001/100" and d.real_seconds() == Fraction(1001, 100)
    assert d.speed == 1 and d.timing_mode == "realtime"
    assert EditDecision.model_validate_json(d.model_dump_json()) == d
    assert d.tl_seconds() == Fraction(300) / NTSC


def test_edit_decision_ids_and_bounds():
    with pytest.raises(ValidationError):
        _dec(edit_id="edit:other:V1:0000")
    with pytest.raises(ValidationError):
        _dec(src_out=0)
    with pytest.raises(ValidationError):
        _dec(tl_out=0)
    with pytest.raises(ValidationError):
        _dec(asset_id="/Users/x/proxies/a.mp4")   # assets are referenced by hash only
    with pytest.raises(ValidationError):
        _dec(track="B1")
    with pytest.raises(ValidationError):
        _dec(transition_in="wipe")
    assert _dec(transition_out="dissolve:12").transition_out == "dissolve:12"


def test_framing_required_on_video_tracks_only():
    with pytest.raises(ValidationError):
        _dec(framing_recipe_id=None, framing_recipe_digest=None)
    a = _dec(edit_id=make_edit_id(TL, "A1", 0), track="A1", framing_recipe_id=None, framing_recipe_digest=None)
    assert a.framing_recipe_id is None
    with pytest.raises(ValidationError):
        _dec(edit_id=make_edit_id(TL, "A1", 0), track="A1")


def test_override_is_owner_only_and_never_from_planner():
    with pytest.raises(ValidationError):
        EditOverride(by="planner", reason="x")
    with pytest.raises(ValidationError):
        EditOverride(by="owner", reason="  ")
    with pytest.raises(ValidationError):          # the planner never emits an override
        _dec(timing_mode="creative_conform", src_rate="30", src_real_out="10", audio_sync_required=True,
             override={"by": "owner", "reason": "x"}, decision_source="planner")
    d = _dec(timing_mode="creative_conform", src_rate="30", src_real_out="10", audio_sync_required=True,
             override={"by": "owner", "reason": "dreamy pace"}, decision_source="owner")
    assert d.override.by == "owner" and d.speed == Fraction(1000, 1001)


def test_speed_is_recorded_and_checked():
    d = _dec(timing_mode="slow_motion", src_rate="120", src_real_out="5/2", decision_source="owner")
    assert d.speed == Fraction(300, 120) / (Fraction(300) / NTSC)      # 0.2497... => 4x slower
    with pytest.raises(ValidationError):
        _dec(speed="2")                                                  # realtime is always 1


@pytest.mark.parametrize("field,value", [
    ("rationale", "taken from /Users/x/TravelStudio/projects/p/proxies/edit/abc.mp4"),
    ("rationale", "see ~/proxies/a.mov"),
    ("rationale", "use clip.MP4"),
    ("rationale", "file:///tmp/a"),
    ("rationale", "../moves/a"),
    ("rationale", "C:\\media\\a"),
    ("rationale", "from proxies/edit/abc"),
    ("rationale", "see edit_proxies/abc"),
    ("rationale", "previews/2048/x"),
    ("rationale", "see FILE:/tmp"),
    ("rationale", "C:/Users/x/a"),
    ("rationale", "see:/Users/x/a"),
    ("rationale", "proxies\\x\\edit"),
    ("rationale", "TravelStudio/projects/demo-trip/edit/a"),
])
def test_proxy_and_file_paths_rejected(field, value):
    with pytest.raises(ValidationError, match="path"):
        _dec(**{field: value})


@pytest.mark.parametrize("text", ["30→29.97 cadence, dissolve:12 into the reveal; 2/3 of the way in",
                                  "Good profile: grandma close-up", "tea /coffee", "7:30 /night", "and/or",
                                  "the previews were great", "file the receipts"])
def test_rationale_without_paths_is_fine(text):
    assert _dec(rationale=text).rationale == text


def test_marker_labels_and_range():
    d = _dec(markers=[{"tl_frame": 10, "label": "first laugh"}])
    assert d.markers[0].label == "first laugh"
    with pytest.raises(ValidationError):
        _dec(markers=[{"tl_frame": 300, "label": "x"}])            # outside [tl_in, tl_out)
    with pytest.raises(ValidationError, match="path"):
        _dec(markers=[{"tl_frame": 1, "label": "/Users/x/a"}])


def test_av_offset_is_signed_exact():
    d = _dec(av_offset_s="-1/2")
    assert d.av_offset_s == Fraction(-1, 2) and json.loads(d.model_dump_json())["av_offset_s"] == "-1/2"
    assert _dec().av_offset_s == 0


def test_link_fields():
    a = _dec(edit_id=make_edit_id(TL, "A1", 0), track="A1", framing_recipe_id=None, framing_recipe_digest=None,
             link_group="link:0", link_offset=-15)
    assert a.link_offset == -15
    with pytest.raises(ValidationError):
        _dec(link_offset=3)                                            # offset without a group
    with pytest.raises(ValidationError):
        _dec(link_group="link:0", link_offset=3)                       # the V event's offset is 0


def test_photo_move_recipe_id_and_digest_go_together():
    with pytest.raises(ValidationError):
        _dec(photo_move_recipe_id="photo_move@1")
    d = _dec(photo_move_recipe_id="photo_move:kb@1", photo_move_recipe_digest="c" * 64)
    assert d.photo_move_recipe_id == "photo_move:kb@1"
    with pytest.raises(ValidationError):
        _dec(photo_move_recipe_id="ken_burns@1", photo_move_recipe_digest="c" * 64)


def test_recipe_params_path_guard_and_asset_ids():
    ok = CreativeRecipe(recipe_id="music_bed:temp@1", kind="music_bed", version=1, source="planner",
                        params={"track": {"asset_id": AID}, "beds": [{"asset_ids": [AID]}], "title": "Good profile: x"})
    assert ok.params["track"]["asset_id"] == AID
    with pytest.raises(ValidationError, match="path"):
        CreativeRecipe(recipe_id="music_bed:temp@1", kind="music_bed", version=1, source="planner",
                       params={"beds": [{"file": "/Users/x/music/a.mp3"}]})
    with pytest.raises(ValidationError, match="asset"):
        CreativeRecipe(recipe_id="music_bed:temp@1", kind="music_bed", version=1, source="planner",
                       params={"track": {"asset_id": "song-1"}})
    with pytest.raises(ValidationError, match="asset"):
        CreativeRecipe(recipe_id="mix@1", kind="mix", version=1, source="planner",
                       params={"source_asset_ids": ["x"]})


# --- Timeline / ReviewDecision / RenderSegment ---------------------------------------------------------------
def test_timeline_and_review():
    t = Timeline(timeline_id=TL, name="Direction A", decision_source="planner")
    assert t.rate == NTSC and (t.width, t.height) == (1920, 1080)
    with pytest.raises(ValidationError):
        Timeline(timeline_id="cp4-a", name="x", decision_source="planner")
    with pytest.raises(ValidationError):
        Timeline(timeline_id=TL, name="/tmp/x.otio", decision_source="planner")
    when = datetime(2025, 3, 21, tzinfo=timezone.utc)
    r = ReviewDecision(review_id="review:cp4:0001", gate="cp4", subject_id="directions:abc",
                       choice="select:direction:b", created_at=when)
    assert r.by == "owner" and r.notes == ""
    for choice in ("approve", "reject", "changes", "select:story_direction:b@1"):
        assert ReviewDecision(review_id="review:x", gate="cp5", subject_id=TL, choice=choice, created_at=when)
    for choice in ("ok!", "approve with notes", "select:", "yes"):
        with pytest.raises(ValidationError):              # free text goes in notes
            ReviewDecision(review_id="review:x", gate="cp5", subject_id=TL, choice=choice, created_at=when)
    with pytest.raises(ValidationError):
        ReviewDecision(review_id="review:cp4:0002", gate="cp4", subject_id="s", choice="approve", by="planner",
                       created_at=when)
    with pytest.raises(ValidationError):                  # a review is always of something
        ReviewDecision(review_id="review:cp4:0002", gate="cp4", choice="approve", created_at=when)
    with pytest.raises(ValidationError):          # naive timestamps are ambiguous
        ReviewDecision(review_id="review:cp4:0003", gate="cp4", subject_id="s", choice="approve",
                       created_at=datetime(2025, 3, 21))


def test_render_segment_is_content_addressed():
    inputs = {"edit": make_edit_id(TL, "V1", 0), "framing": FR.digest(), "frames": 300}
    key = make_segment_key(inputs)
    assert key == make_segment_key(dict(reversed(list(inputs.items()))))
    s = RenderSegment(segment_key=key, timeline_id=TL, edit_id=inputs["edit"], frames=300, fps="30000/1001",
                      path="render_cache/segments/" + key + ".mp4", inputs=inputs)
    assert s.fps == NTSC
    with pytest.raises(ValidationError):
        RenderSegment(segment_key="0" * 64, timeline_id=TL, edit_id=inputs["edit"], frames=300, fps="30000/1001",
                      path="render_cache/x.mp4", inputs=inputs)
    for bad in ("x.mp4", "/abs/render_cache/x.mp4", "render_cache/../x.mp4", "renders/x.mp4", "render_cache/",
                "C:/render_cache/x.mp4", "~/render_cache/x.mp4", "render_cache//x.mp4"):
        with pytest.raises(ValidationError, match="render_cache"):
            RenderSegment(segment_key=key, timeline_id=TL, edit_id=inputs["edit"], frames=300, fps="30000/1001",
                          path=bad, inputs=inputs)


# --- A3: deterministic serialisation -------------------------------------------------------------------------
def test_canonical_json_is_deterministic():
    a = canonical_json(_dec())
    b = canonical_json(EditDecision.model_validate(json.loads(_dec().model_dump_json())))
    assert a == b
    assert a == json.dumps(json.loads(a), sort_keys=True, separators=(",", ":"))
    assert canonical_json(_dec(rationale="other")) != a
