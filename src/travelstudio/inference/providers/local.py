"""Local heuristic stand-in for L2 (spec §6): derived only from measured L0/L1 values. It never invents a mood,
place or identity; unknowns stay null."""
from __future__ import annotations


class LocalHeuristicProvider:
    kind, id, model = "local", "local", "heuristic@1"

    def run(self, task, payload, context: dict) -> dict:
        tech, speech = context.get("technical"), context.get("speech")
        mm = tech.motion_mean if tech is not None else None
        bits = ["static" if mm is not None and mm < 0.5 else "moving" if mm is not None else "motion unknown"]
        if payload.face_status == "present":
            bits.append("people visible")
        talking = speech is not None and speech.speech_ratio > 0.3
        if talking:
            bits.append("speech")
        return {"description": "local heuristic: " + ", ".join(bits), "location_candidate": None,
                "location_evidence": None, "subjects": ["person"] if payload.face_status == "present" else [],
                "actions": ["talking"] if talking else [], "expressions": [], "gestures": [], "interactions": [], "emotional_reactions": [],
                "expression_visibility": "no_faces" if payload.face_status == "none" else "unknown",
                "emotional_beat": None,
                "narrative_relevance": 0.0, "composition": None, "confidence": 0.1,
                "evidence_frames": list(payload.frame_refs[:1])}
