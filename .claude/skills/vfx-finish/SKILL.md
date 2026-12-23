---
name: vfx-finish
description: Use when an owner-approved VFX version must be assembled and delivered in DaVinci Resolve - builds an isolated Resolve project with a contiguous timeline and stems, renders, exports the .drp and hands the package to vfx-verify.
---

# VFX finish (E1: reuses the existing Resolve operations)

Assemble only what the owner approved, in an isolated `VFX_` Resolve project, then prove the delivered package.

## Hard rules

1. **Originals are read-only.** Media is linked, never moved or re-encoded in place. Protected Resolve projects (Final_A, Final_B, the M3 rc projects) are never loaded, saved or modified.
2. **Never two renders at once.** One Resolve render at a time, and nothing else rendering meanwhile.
3. **One application/project writer at a time.** Only the harness writes the `VFX_` project; the owner must not have it open.
4. **Derived uploads only.** Finish uploads nothing; any review goes through `vfx-compare`.
5. **$3 VFX budget**, own ledger: finish spends nothing.
6. **Audit before viewing personal media.** Run `travelstudio audit-view --project demo-trip --provider anthropic --purpose "<why>" <files>` before you Read any rendered frame.

## Procedure

1. Confirm the approval: the version was promoted (`travelstudio vfx promote <version_dir> --approval approval.json`; the hashes are re-checked) and `CURRENT.json` points at it.
2. Resolve must already be running. In Python (`PYTHONPATH=src`), with `pm = travelstudio.interchange.resolve.connect().GetProjectManager()`:
   - `project = resolve_vfx.open_isolated(pm, "VFX_<reel>_<exp>")` and `resolve_vfx.configure_isolated(project, 1080, 1920, "29.97")`;
   - `resolve_vfx.build_timeline(project, "<name>", [Segment(path, src_in, src_out_excl, rec), ...], [stems...])` - the plan is checked contiguous before Resolve is touched and asserted contiguous after;
   - put each audio stem on its own track (dialogue/ambience/music/effects), never pre-mixed into the picture.
3. Render: `resolve_vfx.render_range(project, timeline, <deliver dir>, "<name>")` - frames are counted after the render.
4. Export: `resolve_vfx.export_drp(pm, "VFX_<reel>_<exp>", <deliver dir>/projects/<name>.drp)`.
5. Copy the projects, renders and a `package.json` into the delivery folder, then run `vfx-verify` on that DELIVERED copy (`travelstudio vfx verify <deliver dir>`).
6. Freeze only after the owner approves the delivery: `travelstudio vfx protect freeze <deliver dir> --reason frozen_final`.

## Creative gate (two-pass independent review)

Technical verification and creative review are SEPARATE: a passing technical check is never creative approval, and a
positive creative review never overrides a technical defect. Run both before the STOP:
1. Technical verification first (adapter frame counts, reopen check, scene deps, `vfx verify` where a package exists).
2. Write a brief JSON (title, logline, central_effect, beats, acceptance, forbidden_terms = the words that must never
   reach the blind pass). Then, paid and confirmed by the hook: `travelstudio vfx review blind <render> --brief brief.json
   --out <exp>/review/blind_<n> --gate full_reel --technical PASS|FAIL --technical-ref <report>`.
   - Pass 1 sees only a silent, opaque, metadata-stripped clip (8 fps, HIGH resolution) and a fixed prompt; its report is
     frozen and hashed. Pass 2 gets the same bytes, the brief and the frozen report. Audio is never uploaded
     (privacy cloud_audio=false): audio is NOT_EVALUATED, and human listening stays with the owner.
3. Present GATE.json with both reports. Judge storytelling and transitions in context: does the hero stay understandable inside the whole reel? The AI review can never promote: only the owner's approval
   (`Approval.by == "owner"`) can.

## Lessons that apply

- `AppendToTimeline` endFrame is EXCLUSIVE: `Segment.src_out_excl` is passed as is; a 1-frame gap or overlap fails the contiguity assert.
- Image sequences import at 24 fps: set the clip FPS before appending.
- Resolve serves a cached clip when a file is replaced at the same path: `reimport=True` only in an isolated project with no other timeline (deleting media strips it from other timelines).
- `GetClipList()` includes Timeline items: excluded from media-link checks.
- You cannot delete the open project; the adapter only ever deletes its own `_verify_` temp projects.
- Assert the V1 duration equals the expected frame count; a render job "Complete" is not proof.

## STOP

**STOP and deliver for owner review.** Present the delivered package, the VERIFY report and the render facts. Do not freeze, publish, upload or start another reel until the owner approves.
