"""Forbidden-term scan for L2 text (identity / relationship / hidden emotion) and the location-evidence check; the
shared cumulative sub-cap helper (A4/A5)."""
import pytest

from travelstudio.catalog import db
from travelstudio.core.models import PhotoSemanticPayload, SemanticPayload
from travelstudio.inference.budget import subcap_budget
from travelstudio.inference.term_scan import location_claim_has_evidence, scan_flags, scan_l2_text


def test_relationship_identity_and_hidden_emotion_terms_hit():
    p = PhotoSemanticPayload(description="A mother holds her son's hand", subjects=["grandma", "a girl named Mia"],
                             quality_notes="she secretly feels sad", composition="Dad in the centre")
    hits = scan_l2_text(p)
    assert {"mother", "son", "grandma", "named", "secretly", "feels", "dad"} <= set(hits)
    assert hits == sorted(set(hits))


@pytest.mark.parametrize("text", ["a grand staircase", "the Grand Hotel", "a grandiose hall", "Sony camera",
                                  "transparent umbrella", "parentheses", "season lights", "brotherhood statue sign"])
def test_false_positives_do_not_hit(text):
    assert scan_l2_text(PhotoSemanticPayload(description=text)) == []


@pytest.mark.parametrize("term", ["grandpa", "grandmother", "grandfather", "grandparents", "grandson",
                                  "granddaughter", "grandchildren", "family member", "wife", "husband", "sibling"])
def test_grand_family_and_relationship_words_hit(term):
    assert scan_l2_text(SemanticPayload(description=f"a {term} waving")) != []


def test_scan_works_on_video_semantic_payloads_and_lists():
    p = SemanticPayload(description="two people", expressions=["Brother smiling"], interactions=["wife hugging"])
    assert scan_l2_text(p) == ["brother", "wife"]
    assert scan_flags(p) == ["forbidden_term:brother", "forbidden_term:wife"]


def test_location_claim_needs_evidence():
    assert location_claim_has_evidence(PhotoSemanticPayload(description="x"))
    assert location_claim_has_evidence(PhotoSemanticPayload(location_candidate="Old Town", location_evidence="sign"))
    assert not location_claim_has_evidence(PhotoSemanticPayload(location_candidate="Old Town", location_evidence="  "))
    assert not location_claim_has_evidence(PhotoSemanticPayload(location_candidate="Old Town"))
    assert "location_claim_without_evidence" in scan_flags(PhotoSemanticPayload(location_candidate="Old Town"))


def test_subcap_budget_is_cumulative_and_prefix_exact(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.add_cost(conn, "v", "m", "semantic@2", "s", 0, 0, 1.0)
    db.add_cost(conn, "v", "m", "photo_semantic@1", "p", 0, 0, 0.25)
    db.add_cost(conn, "v", "m", "photo_semantic@1:unconfirmed", "p", 0, 0, 0.10)
    db.add_cost(conn, "v", "m", "photoXsemantic@1", "p", 0, 0, 0.40)            # '_' must not act as a wildcard
    b = subcap_budget(conn, "photo_semantic", 0.80, 5.0)
    assert b.task_spent == pytest.approx(0.35) and b.ledger_total == pytest.approx(1.75)
    assert b.budget == pytest.approx(1.75 + 0.45) and b.remaining == pytest.approx(0.45)
    assert subcap_budget(conn, "photo_semantic", 0.80, 2.0).budget == pytest.approx(2.0)    # project cap wins
    db.add_cost(conn, "v", "m", "photo_semantic@1", "p", 0, 0, 0.60)
    spent = subcap_budget(conn, "photo_semantic", 0.80, 5.0)
    assert spent.remaining == 0.0 and spent.budget == pytest.approx(spent.ledger_total)


@pytest.mark.parametrize("text,term", [("mother-in-law smiling", "mother"), ("father-and-son walking", "father"),
                                       ("father-and-son walking", "son"), ("mother-daughter selfie", "daughter"),
                                       ("parents-to-be posing", "parents"), ("a mother-in-law", "in-law"),
                                       ("a family posing", "family"), ("child thinking", "thinking"),
                                       ("adult wondering", "wondering"), ("a worried adult", "worried")])
def test_hyphenated_compounds_and_new_terms_hit(text, term):
    assert term in scan_l2_text(PhotoSemanticPayload(description=text))


@pytest.mark.parametrize("text", ["a grand staircase", "Sony camera", "familiar street", "unworried crowd"])
def test_new_terms_keep_false_positives_out(text):
    assert scan_l2_text(PhotoSemanticPayload(description=text)) == []
