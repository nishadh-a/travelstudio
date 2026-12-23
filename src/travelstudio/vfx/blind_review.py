"""Two-pass independent CREATIVE review, on top of the existing Gemini review path (review.call:
own $3 ledger, audited derived uploads, budget refusal). It is separate from TECHNICAL verification (vfx verify,
reopen checks, scene deps), which it never replaces.

PASS 1 - blind perceptual comprehension. The model receives ONE derived, silent, metadata-stripped clip under an opaque
  name (`clip_<random>.mp4`) and a fixed prompt that names nothing but the clip id, its duration and that it is silent.
  No brief, title, history, implementation, expectation or prior review. The report is validated, written read-only and
  FROZEN (sha256 in FROZEN.json) before Pass 2 can start.
PASS 2 - creative-intent validation. A SEPARATE request (no shared conversation) receives the SAME uploaded bytes
  (sha-checked), the brief, its beats and acceptance criteria, and the frozen Pass 1 report verbatim. It judges whether
  Pass 1 independently perceived the intended effect; it cannot rewrite Pass 1.

Anti-bias controls enforced here: pass order; leakage scan of everything Pass 1 sends (prompt, file name, container
metadata) against the brief's terms; neutral naming; frozen + hashed Pass 1; identical video identity in both passes;
model / prompt / sampling / resolution recorded per pass; audio is never uploaded (project privacy cloud_audio=false)
so every audio judgement is NOT_EVALUATED; if the model sampled < MIN_MOTION_FPS the report is marked
temporal_continuity_evaluated=false; qualitative confidence only (never a probability); a review failure leaves no
report (fail closed). The gate decision can never authorise promotion: the owner approves (Approval.by == "owner").
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from travelstudio.vfx import mediaqa, review
from travelstudio.vfx.manifest import now

MIN_MOTION_FPS = 4.0                  # below this the model cannot judge motion, tracking or continuity
DEFAULT_FPS = 8.0
DEFAULT_HEIGHT = 960                  # phone-like review size (9:16 -> 540x960)
TOKENS_PER_FRAME = {"MEDIA_RESOLUTION_LOW": 70, "MEDIA_RESOLUTION_MEDIUM": 70, "MEDIA_RESOLUTION_HIGH": 280}
OPAQUE = re.compile(r"^clip_[0-9a-f]{10}\.mp4$")
ALLOWED_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder", "handler_name", "vendor_id", "language"}
Confidence = Literal["high", "medium", "low"]


class ReviewError(RuntimeError):
    pass


# ------------------------------------------------------------------ report schemas (validated; extra keys refused)
class _M(BaseModel):
    model_config = {"extra": "forbid"}


class Event(_M):
    t_start: float
    t_end: float
    event: str
    basis: Literal["observed", "interpretation"]
    confidence: Confidence


class Finding(_M):
    t: str                             # "4.2" or "4.2-5.0"
    description: str
    confidence: Confidence


class Artifact(_M):
    t: str
    kind: str
    explanation: str
    confidence: Confidence


class Changes(_M):
    appear_disappear_transform: list[Finding]
    motion_and_transitions: list[Finding]
    lighting_perspective_scale: list[Finding]
    physical_interactions: list[Finding]
    connections_across_cuts: list[Finding]


class Memorable(_M):
    t: str
    description: str
    why: str


class Pass1Report(_M):
    chronology: list[Event] = Field(min_length=1)
    visual_changes: Changes
    artifacts: list[Artifact]
    memorable: Memorable
    unclear: list[str]
    viewer_reaction: str
    limits: str                        # what the reviewer says it could not judge


Perception = Literal["CLEARLY_PERCEIVED", "PARTIALLY_PERCEIVED", "AMBIGUOUS", "NOT_PERCEIVED", "CONTRADICTED"]


class BeatCheck(_M):
    beat: str
    pass1_refs: list[str]              # ids of the frozen Pass 1 items that support the rating ([] = none)
    perception: Perception
    evaluation: Literal["COMPLETE", "INCOMPLETE_AUDIO_DEPENDENT"]
    explanation: str


class Concern(_M):
    concern: str
    kind: Literal["creative", "technical"]
    severity: Literal["minor", "moderate", "major"]
    evidence: list[str]                # Pass 1 ids and/or "own:<t>" for what Pass 2 itself saw in the video
    audio_dependent: bool


EffectReading = Literal["UNDERSTANDABLE", "COMPELLING_BUT_ABSTRACT", "SOUND_DEPENDENT", "CONFUSING_OR_UNCONVINCING"]
Action = Literal["ACCEPT", "TARGETED_REVISION", "CREATIVE_REDESIGN", "REJECT_AS_INFEASIBLE"]


class Pass2Report(_M):
    findings: list[str]                # (1) observable perceptual findings, each citing Pass 1 ids or own:<t>
    central_effect: BeatCheck
    effect_reading: EffectReading
    beats: list[BeatCheck]
    visual_causality: str
    physical_plausibility: dict[str, str]
    cinematic_impact: dict[str, str]
    concerns: list[Concern]            # (2) creative / technical concerns with severity
    recommended_action: Action         # (3) ADVISORY production action; never a gate
    action_rationale: str
    audio: Literal["NOT_EVALUATED"]


class Brief(_M):
    title: str
    logline: str
    central_effect: str
    beats: list[str] = Field(min_length=1)
    acceptance: list[str] = Field(default_factory=list)
    forbidden_terms: list[str] = Field(default_factory=list)   # extra words that must never reach Pass 1
    sound_role: str = ""                                       # what the (unsent) sound carries, e.g. "the heartbeat is heard"

    def leak_terms(self) -> list[str]:
        words = set(self.forbidden_terms)
        for text in (self.title,):
            words.update(w for w in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", text))
        return sorted({w.lower() for w in words if w.lower() not in _STOP})


_STOP = {"the", "with", "into", "from", "that", "this", "over", "reel", "have", "turns"}

# ------------------------------------------------------------------ prompts (fixed text; Pass 1 sees no brief)
PASS1_PROMPT = """You are an independent viewer. You are watching one short, SILENT video clip, identifier {clip_id},
{duration:.2f} s long. You have been told nothing else about it: no title, story, purpose or expected content, and you
must not guess any. The video is sampled for you at {fps:g} frames per second.

Report only what is perceptually supported by the frames. Keep what you directly observe separate from your
interpretations. Do not invent flaws to fill a list; an empty list is a valid answer. If something cannot be judged from
what you received (for example sound, or motion between sampled frames), say so in "limits" instead of guessing.
Confidence is qualitative (high / medium / low), never a probability. Times are seconds from the start of the clip.

Answer these:
A. What actually happens? Visible events in chronological order, with times.
B. What changes visually? Objects appearing, disappearing or transforming; motion and transitions; changes in lighting,
   perspective or scale; apparent physical interactions; whether visual elements seem connected across cuts.
C. What seems artificial? Specific moments of compositing artifacts, unnatural motion, poor masking, tracking drift,
   inconsistent lighting, unmotivated particles, abrupt discontinuities or visually confusing effects, with times.
D. What is the most memorable moment, and why does it stand out?
E. What would a viewer not understand without extra context? Do not guess an intended story.

Return ONLY a JSON object with exactly these keys:
{{"chronology": [{{"t_start": s, "t_end": s, "event": "...", "basis": "observed"|"interpretation", "confidence": "high"|"medium"|"low"}}],
 "visual_changes": {{"appear_disappear_transform": [F], "motion_and_transitions": [F], "lighting_perspective_scale": [F],
                    "physical_interactions": [F], "connections_across_cuts": [F]}},
 "artifacts": [{{"t": "s or s-s", "kind": "...", "explanation": "...", "confidence": "..."}}],
 "memorable": {{"t": "...", "description": "...", "why": "..."}},
 "unclear": ["..."],
 "viewer_reaction": "two or three plain sentences",
 "limits": "what you could not judge"}}
where F = {{"t": "s or s-s", "description": "...", "confidence": "high"|"medium"|"low"}}."""

PASS2_PROMPT = """You are validating whether a finished video communicates its intended creative experience. You receive:
(1) the video (silent, sampled at {fps:g} fps; you cannot hear it), (2) the creative brief below, and (3) the FROZEN
report of an independent viewer who watched the same video WITHOUT the brief, with every item numbered (E = events,
V = visual changes, A = artifacts, M = memorable, U = unclear). Treat the frozen report as evidence of what an uncued
viewer perceives. You may not change it. Where you disagree with it, say why and cite what you yourself see as own:<t>.

Keep three things separate:
(1) FINDINGS: observable perceptual facts relevant to the brief, each citing Pass 1 ids and/or own:<t>.
(2) CONCERNS: creative or technical problems, each with a severity (minor / moderate / major) and evidence.
(3) RECOMMENDED ACTION: advisory only; the owner decides.

Rules of evidence:
- The blind viewer not naming the intended effect in the brief's words is NOT proof that it failed. Look for any
  description of the same visual event (for example "a liquid ripple transition" may be the intended water move,
  "a brief darkening" may be an intended blackout seen as a glitch). Rate such cases PARTIALLY_PERCEIVED or AMBIGUOUS,
  cite the ids, and say how it was read.
- A generic description (for example "glowing dots appear near smoke") is not evidence that a transformation was seen.
- Rate each beat CLEARLY_PERCEIVED, PARTIALLY_PERCEIVED, AMBIGUOUS, NOT_PERCEIVED or CONTRADICTED, with the supporting
  Pass 1 ids (empty list if none).
- If a beat or concern depends on sound (see "Sound role"), its evaluation is INCOMPLETE_AUDIO_DEPENDENT and the
  concern is audio_dependent: you cannot judge it silently.
- Classify the central effect as UNDERSTANDABLE (a viewer can see what happens and why), COMPELLING_BUT_ABSTRACT
  (striking and coherent, but not literally legible as the brief describes it), SOUND_DEPENDENT (its meaning is carried
  by sound you do not have) or CONFUSING_OR_UNCONVINCING.
- Judge visual causality from the video itself (continuity of shape, motion, material, lighting, timing), not from the
  brief. Judge the believability of the illusion, not whether magic is possible. Do not reward technical complexity.
- If it fails, name what the audience perceives instead (the underlying creative failure), not parameter tweaks.
{motion_note}
Sound was not provided: "audio" must be "NOT_EVALUATED".

BRIEF
Title: {title}
Logline: {logline}
Central effect: {central_effect}
Required beats:
{beats}
Acceptance criteria:
{acceptance}
Sound role: {sound_role}

FROZEN BLIND REPORT (sha256 {p1_sha}), numbered:
{p1_index}

Return ONLY a JSON object with exactly these keys:
{{"findings": ["..."], "central_effect": B, "effect_reading": "UNDERSTANDABLE"|"COMPELLING_BUT_ABSTRACT"|"SOUND_DEPENDENT"|"CONFUSING_OR_UNCONVINCING",
 "beats": [B, ...one per required beat, in order], "visual_causality": "...",
 "physical_plausibility": {{"geometry": "...", "occlusion": "...", "motion": "...", "perspective": "...", "lighting": "...",
 "texture": "...", "depth": "...", "camera_integration": "..."}},
 "cinematic_impact": {{"clarity": "...", "originality": "...", "surprise": "...", "pacing": "...", "composition": "...",
 "payoff": "...", "phone_size": "..."}},
 "concerns": [{{"concern": "...", "kind": "creative"|"technical", "severity": "minor"|"moderate"|"major",
 "evidence": ["E2", "own:4.2"], "audio_dependent": true|false}}],
 "recommended_action": "ACCEPT"|"TARGETED_REVISION"|"CREATIVE_REDESIGN"|"REJECT_AS_INFEASIBLE", "action_rationale": "...",
 "audio": "NOT_EVALUATED"}}
where B = {{"beat": "...", "pass1_refs": ["E1", "V2"], "perception": "...", "evaluation": "COMPLETE"|"INCOMPLETE_AUDIO_DEPENDENT",
"explanation": "..."}}."""

MOTION_LOW = ("The video was sampled too sparsely to judge motion: do NOT claim tracking stability, smooth motion or a "
              "seamless transformation; mark such judgements not evaluable.")


# ------------------------------------------------------------------ helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _freeze(path: Path, text: str) -> str:
    path.write_text(text)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)       # read-only: Pass 2 cannot rewrite Pass 1
    return hashlib.sha256(text.encode()).hexdigest()


def _container_tags(path: Path) -> dict:
    out = subprocess.run([mediaqa.FFPROBE, "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(path)],
                         capture_output=True, text=True, timeout=120)
    d = json.loads(out.stdout or "{}")
    tags = dict((d.get("format") or {}).get("tags") or {})
    for s in d.get("streams") or []:
        tags.update(s.get("tags") or {})
    return tags


def _streams(path: Path) -> dict:
    p = mediaqa.probe(path)
    return {"width": p.get("width"), "height": p.get("height"), "fps": p.get("fps"), "frames": p.get("frames"),
            "duration_s": p.get("video_s") or p.get("duration_s"), "has_audio": bool(p.get("audio_s"))}


def assert_no_leak(texts: list[str], brief: Brief) -> None:
    """Fail closed if any brief term appears in anything Pass 1 would send."""
    terms = brief.leak_terms()
    for t in texts:
        low = t.lower()
        hit = [w for w in terms if re.search(r"\b" + re.escape(w) + r"\b", low)]
        if hit:
            raise ReviewError(f"brief leakage into Pass 1: {hit}")


def extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ReviewError("the reviewer returned no JSON object")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise ReviewError(f"the reviewer returned invalid JSON: {e}") from e


# ------------------------------------------------------------------ the run
def prepare(video: Path, run_dir: Path, *, height: int = DEFAULT_HEIGHT, derive: Callable = review.derive_clip) -> dict:
    """Opaque, silent, metadata-stripped upload copy + local key. The key (source path) is never uploaded."""
    video, run_dir = Path(video), Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} is not empty: every review run uses a fresh directory")
    clip_id = "clip_" + secrets.token_hex(5)
    up = derive(video, run_dir / "upload" / f"{clip_id}.mp4", height=height, audio=False)
    info = {"clip_id": clip_id, "upload": str(up), "upload_sha256": sha256_file(up), "upload_streams": _streams(up),
            "source": str(video), "source_sha256": sha256_file(video), "prepared_at": now()}
    if info["upload_streams"]["has_audio"]:
        raise ReviewError("the upload copy carries audio (project privacy: cloud_audio=false)")
    key = run_dir / "key"; key.mkdir(parents=True, exist_ok=True)
    (key / "KEY.json").write_text(json.dumps(info, indent=1))
    return info


def _call(prep: dict, prompt: str, task: str, out: Path, *, fps: float, media_res: str, transport, config) -> dict:
    n = float(prep["upload_streams"]["duration_s"] or 0) * fps
    est_in = int(n * TOKENS_PER_FRAME.get(media_res, 280) + 4000 + len(prompt) / 3)
    return review.call([("video/mp4", Path(prep["upload"]), None)], prompt, task, out, media_res=media_res,
                       transport=transport, config=config, video_fps=fps, json_response=True, temperature=0.2, est_in=est_in)


def pass1(prep: dict, run_dir: Path, brief: Brief, *, fps: float = DEFAULT_FPS, media_res: str = "MEDIA_RESOLUTION_MEDIUM",
          transport=None, config=None) -> dict:
    """Blind pass. `brief` is used ONLY to scan what is sent for leakage; it is never sent."""
    run_dir = Path(run_dir); out = run_dir / "pass1"
    if (out / "FROZEN.json").exists():
        raise ReviewError("Pass 1 already frozen for this run")
    up = Path(prep["upload"])
    if not OPAQUE.match(up.name) or up.name != prep["clip_id"] + ".mp4":
        raise ReviewError(f"upload name is not opaque: {up.name}")
    if sha256_file(up) != prep["upload_sha256"]:
        raise ReviewError("upload changed since prepare()")
    tags = _container_tags(up)
    extra = {k: v for k, v in tags.items() if k.lower() not in ALLOWED_TAGS}
    if extra:
        raise ReviewError(f"upload carries metadata: {sorted(extra)}")
    dur = float(prep["upload_streams"]["duration_s"] or 0)
    prompt = PASS1_PROMPT.format(clip_id=prep["clip_id"], duration=dur, fps=fps)
    assert_no_leak([prompt, up.name, json.dumps(tags)], brief)
    r = _call(prep, prompt, "blind_pass1", out, fps=fps, media_res=media_res, transport=transport, config=config)
    try:
        rep = Pass1Report.model_validate(extract_json(r["text"]))
    except (ValidationError, ReviewError) as e:
        (out / "INVALID.txt").write_text(str(e))
        raise ReviewError(f"Pass 1 report invalid; nothing frozen: {e}") from e
    text = rep.model_dump_json(indent=1)
    rsha = _freeze(out / "report.json", text)
    frozen = {"report_sha256": rsha, "model": r["model"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "upload": up.name, "upload_sha256": prep["upload_sha256"], "video_fps_sent": fps, "media_resolution": media_res,
              "resolution": [prep["upload_streams"]["width"], prep["upload_streams"]["height"]], "duration_s": dur,
              "audio_sent": False, "temporal_continuity_evaluated": fps >= MIN_MOTION_FPS,
              "inputs_sent": ["video (silent, inline)", "Pass 1 prompt"], "brief_sent": False, "cost_usd": r["cost_usd"],
              "usage": r["usage"], "frozen_at": now()}
    _freeze(out / "FROZEN.json", json.dumps(frozen, indent=1))
    return {"report": rep, "frozen": frozen}


def pass1_index(rep: Pass1Report) -> tuple[str, set[str]]:
    """Deterministic numbered rendering of the frozen report for Pass 2 (ids E/V/A/M/U), and the set of valid ids."""
    lines, ids = [], set()
    for i, e in enumerate(rep.chronology, 1):
        ids.add(f"E{i}"); lines.append(f"E{i} [{e.t_start:g}-{e.t_end:g} s, {e.basis}, {e.confidence}] {e.event}")
    n = 0
    for cat, items in rep.visual_changes.model_dump().items():
        for f in items:
            n += 1; ids.add(f"V{n}"); lines.append(f"V{n} [{f['t']} s, {cat}, {f['confidence']}] {f['description']}")
    for i, a in enumerate(rep.artifacts, 1):
        ids.add(f"A{i}"); lines.append(f"A{i} [{a.t} s, {a.kind}, {a.confidence}] {a.explanation}")
    ids.add("M"); lines.append(f"M [{rep.memorable.t} s] {rep.memorable.description} (why: {rep.memorable.why})")
    for i, u in enumerate(rep.unclear, 1):
        ids.add(f"U{i}"); lines.append(f"U{i} {u}")
    lines.append(f"Viewer reaction: {rep.viewer_reaction}")
    lines.append(f"Viewer's stated limits: {rep.limits}")
    return "\n".join(lines), ids


def load_frozen_pass1(run_dir: Path) -> tuple[Pass1Report, dict, str]:
    out = Path(run_dir) / "pass1"
    if not (out / "FROZEN.json").is_file():
        raise ReviewError("Pass 2 refused: Pass 1 has not been run and frozen")
    frozen = json.loads((out / "FROZEN.json").read_text())
    text = (out / "report.json").read_text()
    if hashlib.sha256(text.encode()).hexdigest() != frozen["report_sha256"]:
        raise ReviewError("Pass 2 refused: the Pass 1 report changed after it was frozen")
    return Pass1Report.model_validate_json(text), frozen, text


def pass2(prep: dict, run_dir: Path, brief: Brief, *, transport=None, config=None, media_res: Optional[str] = None) -> dict:
    run_dir = Path(run_dir); out = run_dir / "pass2"
    rep1, frozen, p1_text = load_frozen_pass1(run_dir)
    if sha256_file(Path(prep["upload"])) != frozen["upload_sha256"]:
        raise ReviewError("Pass 2 refused: not the same video bytes as Pass 1")
    fps = frozen["video_fps_sent"]; media_res = media_res or frozen["media_resolution"]
    index, ids = pass1_index(rep1)
    prompt = PASS2_PROMPT.format(fps=fps, motion_note="" if frozen["temporal_continuity_evaluated"] else MOTION_LOW,
                                 title=brief.title, logline=brief.logline, central_effect=brief.central_effect,
                                 beats="\n".join(f"{i + 1}. {b}" for i, b in enumerate(brief.beats)),
                                 acceptance="\n".join(f"- {a}" for a in brief.acceptance) or "- (none given)",
                                 sound_role=brief.sound_role or "(none stated)", p1_sha=frozen["report_sha256"], p1_index=index)
    r = _call(prep, prompt, "intent_pass2", out, fps=fps, media_res=media_res, transport=transport, config=config)
    raw = extract_json(r["text"])
    raw["audio"] = "NOT_EVALUATED"                     # never sent: no audio judgement can stand
    try:
        rep = Pass2Report.model_validate(raw)
    except ValidationError as e:
        (out / "INVALID.txt").write_text(str(e))
        raise ReviewError(f"Pass 2 report invalid: {e}") from e
    if len(rep.beats) != len(brief.beats):
        (out / "INVALID.txt").write_text("beat count mismatch")
        raise ReviewError(f"Pass 2 rated {len(rep.beats)} beats, the brief has {len(brief.beats)}")
    cited = [x for bc in [rep.central_effect, *rep.beats] for x in bc.pass1_refs] + \
            [x for c in rep.concerns for x in c.evidence if not x.startswith("own:")]
    bad = sorted({x for x in cited if x not in ids})
    if bad:                                            # every cited observation must exist in the frozen report
        (out / "INVALID.txt").write_text(f"unknown Pass 1 ids {bad}")
        raise ReviewError(f"Pass 2 cites Pass 1 items that do not exist: {bad}")
    rsha = _freeze(out / "report.json", rep.model_dump_json(indent=1))
    meta = {"report_sha256": rsha, "model": r["model"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "pass1_report_sha256": frozen["report_sha256"], "upload_sha256": frozen["upload_sha256"], "video_fps_sent": fps,
            "media_resolution": media_res, "audio_sent": False, "brief_sent": True, "cost_usd": r["cost_usd"], "usage": r["usage"],
            "at": now()}
    _freeze(out / "FROZEN.json", json.dumps(meta, indent=1))
    return {"report": rep, "meta": meta}


# ------------------------------------------------------------------ gate decision (creative and technical stay separate)
class GateReport(_M):
    gate: Literal["hero_proof", "full_reel"]
    technical: Literal["PASS", "FAIL", "NOT_RUN"]      # ENFORCED by the existing technical gates, not by this review
    technical_ref: str
    technical_blocks: bool                              # only an independently verified technical FAIL blocks
    effect_reading: Optional[str]                       # ADVISORY from here down
    central_effect_perception: Optional[str]
    recommended_action: Optional[str]
    major_concerns: list[str]
    audio_dependent_incomplete: list[str]
    audio: Literal["NOT_EVALUATED"] = "NOT_EVALUATED"
    temporal_continuity_evaluated: bool
    advisory_signals: list[str]
    stop_for_owner: Literal[True] = True                # the owner makes every creative decision
    promotable_by_ai: Literal[False] = False            # an AI review can never authorise promotion
    discardable_by_ai: Literal[False] = False           # nor reject / discard creative work


def decide(gate: str, technical: str, technical_ref: str, run_dir: Path) -> GateReport:
    signals, major, incomplete = [], [], []
    reading = perc = action = None
    try:
        _, frozen, _ = load_frozen_pass1(run_dir)
        cont = bool(frozen["temporal_continuity_evaluated"])
    except ReviewError as e:
        signals.append(str(e)); cont = False
    p2 = Path(run_dir) / "pass2" / "report.json"
    if p2.is_file():
        r2 = Pass2Report.model_validate_json(p2.read_text())
        reading, perc, action = r2.effect_reading, r2.central_effect.perception, r2.recommended_action
        major = [c.concern for c in r2.concerns if c.severity == "major"]
        incomplete = [b.beat for b in [r2.central_effect, *r2.beats] if b.evaluation == "INCOMPLETE_AUDIO_DEPENDENT"] + \
                     [c.concern for c in r2.concerns if c.audio_dependent]
        if perc != "CLEARLY_PERCEIVED":
            signals.append(f"central effect {perc} ({reading}) for an uncued silent viewer: for the owner to judge")
        if incomplete:
            signals.append("audio-dependent judgements are incomplete (silent review)")
    else:
        signals.append("Pass 2 missing")
    if not cont:
        signals.append("temporal continuity not evaluated (sparse sampling)")
    g = GateReport(gate=gate, technical=technical, technical_ref=technical_ref, technical_blocks=technical == "FAIL",
                   effect_reading=reading, central_effect_perception=perc, recommended_action=action, major_concerns=major,
                   audio_dependent_incomplete=incomplete, temporal_continuity_evaluated=cont, advisory_signals=signals)
    (Path(run_dir) / "GATE.json").write_text(g.model_dump_json(indent=1))
    return g


# ------------------------------------------------------------------ neutral Codex critique request (replaces leading questions)
CODEX_SECTIONS = ("My observations (own)", "Gemini evidence (secondhand)", "Brief versus what is visible",
                  "Implementation claims: checked / unchecked", "Disagreements investigated", "Concerns (severity)",
                  "Advisory action", "Not evaluated")


def codex_request(media: list[Path], run_dirs: list[Path], brief: Brief, claims: list[str], context: str = "") -> str:
    """A neutral, evidence-based critique request for the Codex handoff. Codex inspects the media FIRST (before reading
    the brief, the Gemini reports or the claims), then reads them, and must keep the four sources apart. No leading
    questions about the intended beats."""
    reps = []
    for d in run_dirs:
        f1 = json.loads((Path(d) / "pass1" / "FROZEN.json").read_text())
        f2p = Path(d) / "pass2" / "FROZEN.json"
        f2 = json.loads(f2p.read_text()) if f2p.is_file() else None
        reps.append(f"- `{d}`: pass1/report.json (sha256 {f1['report_sha256'][:16]}, {f1['model']}, {f1['video_fps_sent']:g} fps, "
                    f"{f1['resolution'][0]}x{f1['resolution'][1]}, silent)" + (f"; pass2/report.json (sha256 {f2['report_sha256'][:16]})" if f2 else ""))
    return "\n".join([
        "# Independent critique request (neutral, evidence-based)", "",
        "Reply as an independent critic. Your reply is advice; the owner decides. Do not modify files.", "",
        "## Step 1: inspect the media yourself, BEFORE reading Steps 2-4",
        *[f"- `{m}`" for m in media],
        "Describe what you see with timestamps. State exactly how you inspected it (frames sampled, rate, resolution, "
        "whether you could judge motion). You cannot hear audio: say so; do not judge sound.", "",
        "## Step 2: evidence from the frozen two-pass Gemini review (secondhand)",
        *reps,
        "Label anything you take from these as \"Gemini reported\". Never present it as your own observation.", "",
        "## Step 3: the production brief (intent, not evidence)",
        f"- Title: {brief.title}", f"- Logline: {brief.logline}", f"- Central effect: {brief.central_effect}",
        *[f"- Beat {i + 1}: {b}" for i, b in enumerate(brief.beats)], *[f"- Acceptance: {a}" for a in brief.acceptance],
        *([f"- Sound role: {brief.sound_role}"] if brief.sound_role else []), "",
        "## Step 4: implementation claims by the production agent (unverified)",
        *[f"- {c}" for c in claims], *([context] if context else []), "",
        "## Task",
        "Compare your own observations with Gemini's. Where they disagree, go back to the frames at those times and "
        "report what decides it; do not simply endorse either. Check implementation claims only against what you can "
        "verify; mark the rest unchecked. Keep findings, concerns (with severity) and an advisory action separate.", "",
        "## Reply structure (use these headings)", *[f"- {h}" for h in CODEX_SECTIONS],
    ])
