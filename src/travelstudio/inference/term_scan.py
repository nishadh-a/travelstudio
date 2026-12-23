"""Post-hoc checks on L2 text (any payload with the semantic fields: video SemanticPayload or PhotoSemanticPayload).
The prompts forbid identities, relationship labels and hidden emotions; this scan surfaces any that slipped through as
row flags (`forbidden_term:<term>`) so they are reviewed, never silently dropped. Word-boundary matches only, with a
hyphen counting as a boundary: "grand staircase", "Sony" or "familiar" never hit; "grandma", "son", and the parts of
"mother-in-law" or "father-and-son" do."""
from __future__ import annotations

import re

TEXT_FIELDS = ("description", "location_candidate", "location_evidence", "composition", "quality_notes")
LIST_FIELDS = ("subjects", "actions", "expressions", "gestures", "interactions", "emotional_reactions")

_RELATIONSHIP = ("mother", "father", "mom", "mum", "mommy", "mummy", "dad", "daddy", "papa", "mama", "son", "sons",
                 "daughter", "daughters", "wife", "husband", "spouse", "brother", "brothers", "sister", "sisters",
                 "sibling", "siblings", "aunt", "uncle", "cousin", "cousins", "nephew", "niece", "parent", "parents",
                 "grandma", "grandpa", "grandmother", "grandfather", "grandparent", "grandparents", "grandson",
                 "granddaughter", "grandchild", "grandchildren", "boyfriend", "girlfriend", "fiance", "fiancee",
                 "in-law", "family", "family member", "family members")
_IDENTITY = ("named", "identified as", "is called", "whose name")
_HIDDEN = ("feels", "feeling", "inwardly", "secretly", "deep down", "thinks", "thinking", "wondering", "worried",
           "wishes", "longs")
FORBIDDEN = tuple(sorted(set(_RELATIONSHIP + _IDENTITY + _HIDDEN)))
_RE = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in sorted(FORBIDDEN, key=len, reverse=True))
                 + r")(?!\w)", re.IGNORECASE)


def _texts(payload):
    for f in TEXT_FIELDS:
        v = getattr(payload, f, None)
        if isinstance(v, str):
            yield v
    for f in LIST_FIELDS:
        for v in getattr(payload, f, None) or []:
            if isinstance(v, str):
                yield v


def scan_l2_text(payload) -> list[str]:
    """Sorted distinct forbidden terms (lower-case) found in any free-text field."""
    return sorted({m.group(1).lower() for t in _texts(payload) for m in _RE.finditer(t)})


def location_claim_has_evidence(payload) -> bool:
    claim = getattr(payload, "location_candidate", None)
    if not claim or not str(claim).strip():
        return True
    ev = getattr(payload, "location_evidence", None)
    return bool(ev and str(ev).strip())


def scan_flags(payload) -> list[str]:
    flags = [f"forbidden_term:{t}" for t in scan_l2_text(payload)]
    if not location_claim_has_evidence(payload):
        flags.append("location_claim_without_evidence")
    return flags
