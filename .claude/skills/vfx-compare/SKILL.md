---
name: vfx-compare
description: Use when two VFX treatments or versions of the same shot need an A/B decision - normalises them, builds a blind LEFT/RIGHT side-by-side with a slowed dense window, reports objective defects, and only on request runs a paid blind model review.
---

# VFX compare

Blind pairwise comparison. Objective measurements first; a model's preference is an opinion, reported separately.

## Hard rules

1. **Originals are read-only.** Compare reads the candidates and writes only into a fresh `--out` dir; never into a protected path.
2. **Never two renders at once.** Do not run a compare encode while Blender/AE/Resolve is rendering.
3. **One application/project writer at a time.**
4. **Derived uploads only.** Only `upload/sbs.mp4` and `upload/sheet.jpg` (derived, metadata-stripped, neutral names) may be uploaded. `KEY.json` is never uploaded or shown in a prompt.
5. **$3 VFX budget**, own ledger. Run `travelstudio vfx review spent` before `--review`; the call refuses when the estimate would cross the cap.
6. **Audit before viewing personal media.** Run `travelstudio audit-view --project demo-trip --provider anthropic --purpose "<why>" <files>` before you Read the sheet or any frame.

## Procedure

1. Pick the dense window: the sub-second span where the transition happens (from the manifests/limitations), in seconds of the compared interval.
2. Objective pass (free): `travelstudio vfx compare <a> <b> --window S,E --out <exp>/compare/<id>` (add `--interval S,E` to compare only part of the clips). It writes `compare.json`, `COMPARE.md`, `KEY.json` (local), `upload/`.
3. Read the objective checks in `COMPARE.md` (frame counts, black/frozen frames, PSNR between candidates). An objective defect overrides any preference.
4. Paid blind review, only when the owner wants it: `travelstudio vfx review spent`, then the same command with `--review` into a NEW `--out` dir (the hook asks for confirmation). The prompt names only LEFT and RIGHT.
5. Read the verdict: `WINNER: <LEFT|RIGHT|NEITHER>, MARGIN: <CLEAR|MARGINAL>` is parsed and unblinded through `KEY.json`; if it is missing or ambiguous it stays `None` - never guess it from the prose.
6. For the owner, make a labelled human A/B (`travelstudio.vfx.compare.synced_ab(a, b, out, ("v001", "v002"))`); labels are allowed there because it is never uploaded.

## Lessons that apply

- Pairwise preference says which side is better, not whether either communicates the effect: for that, use the two-pass `travelstudio vfx review blind` (vfx-prototype / vfx-finish creative gate).
- Gemini samples video at about 1 fps (unless `videoMetadata.fps` is set) and misses sub-second transitions: the upload replays the dense window slowed 2x plus a contact sheet. Never send only the normal-speed clip.
- Absolute scores are unreliable: always pairwise, always blind, random LEFT/RIGHT, key kept locally.
- Never reveal which version is newer, which is the "fix", or any version name in the prompt or upload file names.
- Gemini listening caught audio defects that VAD missed: when sound matters, review a with-sound derived clip separately (`review.derive_clip(..., audio=True)`, normal speed).
- Same display transform for both sides (BT.709 SDR); HDR inputs are refused, tone-map both the same way first.

## STOP

**STOP and present to the owner.** Show the objective checks, the unblinded preference (or "not parsed"), the cost, and the trade-offs. A preference is not an approval: do not promote, delete or re-render based on the review alone.
