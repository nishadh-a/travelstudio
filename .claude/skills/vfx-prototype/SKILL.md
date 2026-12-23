---
name: vfx-prototype
description: Use when the owner has approved a preflight candidate and approach and a short VFX proof must be built - creates a versioned experiment, builds two meaningfully different treatments through the Blender / After Effects adapters with the minimum toolchain, and records render manifests and limitations.
---

# VFX prototype

Short proofs (3-5 s) on the real plates, built through the harness adapters so every render is versioned, verified
and manifested. Never a full reel.

## Hard rules

1. **Originals are read-only.** Never write, move, re-encode in place or re-tag anything under the originals folder or a protected path (`travelstudio vfx protect list`). Frozen scene scripts are COPIED into the version's `projects/` and edited there.
2. **Never two renders at once.** One Blender, After Effects, Resolve or heavy ffmpeg render at a time; wait for it, verify it, then start the next.
3. **One application/project writer at a time.** One AE project open by one script; never edit a project the owner has open.
4. **Derived uploads only.** No original or deliverable is uploaded; reviews go through `vfx-compare`.
5. **$3 VFX budget**, own ledger. Check `travelstudio vfx review spent` first.
6. **Audit before viewing personal media.** Run `travelstudio audit-view --project demo-trip --provider anthropic --purpose "<why>" <files>` before you Read any frame or sheet.

## Procedure

1. `travelstudio vfx experiment new <reel> <exp_id>` (prints the experiment path).
2. For each treatment: `travelstudio vfx version new <exp_dir>` (prints `v###`, created with a `.partial` marker). Default: TWO meaningfully different treatments (different technique, not two parameter values).
3. Justify the app choice in one line per treatment: the minimum toolchain that can do it (AE-only if a 2D comp suffices; Blender only when real 3D/refraction/simulation is needed).
4. Copy (never edit in place) any scene script or project into `v###/projects/`, then render through the adapters (Python, from the repo with `PYTHONPATH=src`):
   - Blender: `travelstudio.vfx.blender.render(scene_script, v/"renders"/"cg", frames, save=v/"projects"/"scene.blend")` - factory startup, Metal asserted, frames counted and timestamped.
   - After Effects: `travelstudio.vfx.aftereffects.run_jsx(...)` to build, `render_comp(project, comp, v/"renders"/"comp.mov", span=(first, n))` to render (AE must already be running; a modal dialog raises `AEBlocked`: ask the owner to dismiss it).
4b. **Scene intelligence (E2-D), when an element is pinned to the plate or occluded by a subject:**
   - Pin: `travelstudio.vfx.scene.prototype_pin.plan_pin(source, first, count, element_quad, place_first, place_count)`. It picks the pin model from THIS shot's evidence (similarity, anchored homography, or model C = chained motion + gradual anchored correction, alpha 0.1) and then requires the ELEMENT's own gate (one segment, >= 50 % area inside tracked support every frame, no flip/stretch, jitter vs the nearby plate <= 0.5 px median / 2 px max). If it returns `"none"`, do NOT place the element with that track: report the reasons. `corner_pin_keys(plan, quad, layer_offset)` gives AE Corner Pin keys (use HOLD keys).
   - Matte: `prototype_pin.plan_matte(source, first, count, positive=..., negative=..., model=...)`: SAM with the formal 1-frame initialisation, refined with the SAME model on a crop around the subject when that raises model resolution >= 1.3x. (The guided-filter refinement is experimental only: it bled background into low-contrast edges.)
   - Record every scene-cache dependency in the version: `prototype_pin.record_scene_deps(v, plan["scene_deps"] + matte["scene_deps"])`. Promotion verifies them and pins + protects them; a missing or corrupt dependency refuses the promotion.
   - Camera recording modes are unvalidated: everything is in pixels, no metric/3D claims.
5. `travelstudio.vfx.workspace.mark_complete(v, manifest)` with the RenderManifest the adapter returned (only a verified `complete=True` manifest clears `.partial`).
6. Make a before/after against the source for each treatment (`travelstudio.vfx.compare.synced_ab(source, render, out, ("source", "v001"))`) and a full-res step sheet at the key frames (`compare.step_sheet`). Audit, then inspect them at 1:1.
7. Write `v###/review/LIMITATIONS.md`: known defects with timecodes and frames, what was not tested, what the proof does not show.

## Creative gate (two-pass independent review)

Technical verification and creative review are SEPARATE: a passing technical check is never creative approval, and a
positive creative review never overrides a technical defect. Run both before the STOP:
1. Technical verification first (adapter frame counts, reopen check, scene deps, `vfx verify` where a package exists).
2. Write a brief JSON (title, logline, central_effect, beats, acceptance, forbidden_terms = the words that must never
   reach the blind pass). Then, paid and confirmed by the hook: `travelstudio vfx review blind <render> --brief brief.json
   --out <exp>/review/blind_<n> --gate hero_proof --technical PASS|FAIL --technical-ref <report>`.
   - Pass 1 sees only a silent, opaque, metadata-stripped clip (8 fps, HIGH resolution) and a fixed prompt; its report is
     frozen and hashed. Pass 2 gets the same bytes, the brief and the frozen report. Audio is never uploaded
     (privacy cloud_audio=false): audio is NOT_EVALUATED, and human listening stays with the owner.
3. Present GATE.json with both reports. If the central effect is anything but CLEARLY_PERCEIVED, STOP for creative direction: do not assemble a full reel because the effect renders correctly. The AI review can never promote: only the owner's approval
   (`Approval.by == "owner"`) can.

## Lessons that apply

- Blender without `--factory-startup` + Metal silently renders on the CPU: the adapter asserts Metal; never bypass `require_metal`.
- `blender -b` exits 0 after a raising script: the adapter checks the log for `Traceback` and counts the frames; trust it, not the exit code.
- Frame lists: empty fields are ignored (a trailing comma from `seq -s,` is fine).
- Per-frame render settings must be KEYFRAMED in the scene script, or the saved .blend will not reproduce.
- Save .blend files with absolute paths (the boot script does this).
- After Effects: a modal dialog blocks scripting (timeout + result file); an existing output opens an overwrite prompt (the adapter moves it aside first); the Best Settings template resets the time span (the span is set after the template).
- Render proof frames at every beat before a longer render, and look at full-res crops, not only sheets.
- reel 6 r1: a reviewer briefed by the production agent (told the intent and what changed) recommended sending; the owner rejected it because the transformation did not read. The blind pass, told nothing, saw "synthetic twinkle dots" and a travel montage. Ask the blind pass first.

## STOP

**STOP after the proofs; no full reel.** Present the two treatments (manifests, before/after, limitations) and hand over to `vfx-compare`. Do not render a full assembly, promote, or touch Resolve until the owner chooses.
