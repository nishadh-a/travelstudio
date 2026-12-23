---
name: vfx-verify
description: Use when a VFX package (a promoted version, a delivered folder or a frozen FINAL) must be proven to reopen and reproduce - writes package.json and runs the harness verification on the DELIVERED copy across Blender, After Effects, Resolve and the output files.
---

# VFX verify

Prove the delivered copy, not the working copy: every project file must live inside the package, every app
reproduction is classified `bit_identical`, `within_tolerance` or `failed`, and a skipped app is never ok.

## Hard rules

1. **Originals are read-only.** Originals are only hashed (read). Verification writes nothing into the package; its report goes to `--out` (default `~/TravelStudio/vfx/verify/<pkg>_<stamp>`).
2. **Never two renders at once.** The Blender, AE and Resolve reproductions run one after another; do not start another render meanwhile.
3. **One application/project writer at a time.** Resolve verification imports the .drp as a temporary `_verify_` project and deletes only that; never open a protected project.
4. **Derived uploads only.** Verify uploads nothing.
5. **$3 VFX budget**: verify spends nothing.
6. **Audit before viewing personal media.** Run `travelstudio audit-view --project demo-trip --provider anthropic --purpose "<why>" <files>` before you Read any re-rendered frame.

## Procedure

1. Write `package.json` in the package (or next to it if the package is frozen, and pass the spec in Python) with:
   - `originals`: `[{"path", "sha256"}]` (the sha256 is the catalog `asset_id`);
   - `required`: files that must exist;
   - `blender`: `[{"blend", "frames", "reference_dir", "tolerance_db"}]`;
   - `aftereffects`: `[{"aep", "comps", "references": {comp: mov}, "allowed_missing": [documented names]}]`;
   - `resolve`: `[{"drp", "timeline", "reference", "section": [in, out]}]`;
   - `outputs`: `[{"path", "w", "h", "fps", "frames", "audio": true}]`.
2. Make sure the apps the spec needs are available: After Effects and Resolve must already be running (the harness never launches them). One app at a time.
3. Run `travelstudio vfx verify <delivered package dir> [--out DIR]`. Exit 0 only when every check passed.
4. Report from `VERIFY.md`: SHA256SUMS, originals, required files, each app check with its status (`bit_identical` vs `within_tolerance` with the measured dB/MSE, or `failed`), each output's problems, and every skipped check as NOT ok.

## Lessons that apply

- Verify by measurement: frame counts, PSNR (alpha over mid grey for Blender passes), max abs diff for sound; a tool's "Complete" proves nothing.
- Blender reproduces at >= 60 dB on Metal (GPU path tracing varies: 67-99 dB observed); CPU would differ - the adapter refuses it.
- Resolve: `GetClipList()` lists Timeline items too (excluded from link checks); a cached clip can be served after a file was replaced at the same path.
- Verification references are dependencies: a cleanup that removes a reference breaks reproduction (reel 2's master moved to `deliverables/FINAL/`).
- Documented missing footage (e.g. reel 2's 6 rejected-version items) must be listed in `allowed_missing`; anything else missing fails.
- `chroma_location` is not location metadata: outputs are checked for location TAGS only.

## STOP

**STOP and report only.** Do not fix, re-render, re-freeze or edit the package because a check failed; report the failure with its evidence and let the owner decide.
