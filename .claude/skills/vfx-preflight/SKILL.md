---
name: vfx-preflight
description: Use when a VFX transition or effect is proposed for a TravelStudio reel and before anything is rendered - turns the brief into a catalog shortlist of real source shots with measured facts, handles and risks, and writes the feasibility report the owner decides on.
---

# VFX preflight

Feasibility before pixels. Preflight reads the project catalog (read-only), never renders and never calls the cloud.
With `--scene`, the candidate pool gets MEASURED camera evidence from validated E2 scene artifacts (local, cached): motion, tracking confidence, independent motion, untrackable regions, calibration status, 3D-solve feasibility and geometric warnings. Depth and segmentation stay `not_assessed` in preflight (they need an object prompt). Nothing unmeasured is guessed.

## Hard rules

1. **Originals are read-only.** Never write, move, re-encode in place or re-tag anything under the originals folder or a protected path (`travelstudio vfx protect list`). The PreToolUse hook denies such writes; never work around it.
2. **Never two renders at once** (Blender, After Effects, Resolve or a heavy ffmpeg encode). Preflight renders nothing.
3. **One application/project writer at a time.** Never open a project another process or the owner is writing.
4. **Derived uploads only.** Anything sent to a cloud model is a derived, downscaled, metadata-stripped copy made by the harness. Preflight uploads nothing.
5. **$3 VFX budget** in its own ledger (`~/TravelStudio/vfx/ledger.sqlite`). Check `travelstudio vfx review spent` before any paid call.
6. **Audit before viewing personal media.** Before you Read any frame, thumbnail or contact sheet of the owner's footage, run `travelstudio audit-view --project demo-trip --provider anthropic --purpose "<why>" <files>`.

## Procedure

1. Restate the brief in one line (concept, the two sides A and B, target length) and confirm the project (default `demo-trip`).
2. Run `travelstudio vfx preflight --brief "<brief>" --project demo-trip --scene [--must-include <term> ...] [--range FILE:IN:OUT_EXCL ...]`. It prints JSON and writes `preflight.json` + `PREFLIGHT.md` under `~/TravelStudio/vfx/preflight/<stamp>/`.
3. Check that the shortlist covers BOTH sides of the brief (`must_include_missing` must be empty). If a side is missing, rerun with clearer terms; do not substitute footage from memory.
4. Pick the candidate frames to inspect (start/end of each shortlisted range). Run `travelstudio audit-view ...` for exactly those files, then view them.
5. Write the feasibility report into the preflight dir as `FEASIBILITY.md`:
   - concept;
   - Source A and Source B: real filename and source range (timecode and frames) from the shortlist;
   - the illusion (what the viewer should believe);
   - primary challenge;
   - evidence (catalog facts you used; mark `not_assessed` items as such);
   - risks (from the pair checklist: camera motion, resolution, fps, handles, excluded/unprocessed media);
   - **visual dominance and perceptual causality** (reel 6 lesson): for the element that transforms, measure its share of the
     frame and its contrast against the brightest competing lights at PHONE size, and say whether its material change could be
     seen and understood by an uncued viewer in 2-5 s. A thin, small or low-contrast element next to strong practicals is a
     HIGH risk: flag it at preflight, and test it with a blind two-pass review of a rough proof before any polish;
   - approaches (at least two, from the strategy table, with the minimum toolchain for each);
   - alternative (a simpler cut if the effect fails);
   - qualified confidence (low/medium/high plus why; never "will work");
   - proof required (a 3-5 s composite on the real plates).
6. Present the report and the shortlist to the owner.

## Lessons that apply

- Verify by measurement, not by a tool's "complete": the facts are catalog measurements; anything not measured is `unknown` or `not_assessed`.
- `chroma_location` is not location metadata (tags only).
- A detector window can catch the wrong transient: look at the actual frames of the range before you commit to it.
- A whole-clip catalog shot has NO chosen edit range: its handles are `unknown`, never 0 s. Pass `--range FILE:IN:OUT_EXCL` for measured handles.
- Calibration in preflight is `unknown`/`inconclusive` for every recording mode; an `UNVALIDATED_SINGLE_CLIP` estimate is diagnostic only, never production intrinsics.
- Camera evidence is 2D (pixels); `solve_feasibility` says whether a 3D solve is even supported. Cite the artifact key when you use a number.
- reel 6: real incense smoke that filled ~1/5 of the frame beside bright lamps never read as "smoke becoming stars", however correct the particles. Technical correctness does not create perceptual causality: the transforming material must dominate the composition.

## STOP

**STOP before any render.** Preflight ends with the feasibility report in front of the owner. Do not start `vfx-prototype`, open Blender/After Effects/Resolve or spend budget until the owner picks a candidate and an approach.
