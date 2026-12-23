# Architecture

How the VFX harness is put together. "The owner" is the person using it.

## 1. Architecture

```
brief ──> preflight ──> experiment/vNNN ──> adapters (Blender | After Effects | Resolve) ──> RenderManifest
            (catalog,       (workspace:           each adapter: refuses protected paths,     (sha256 of project,
             read-only)      versioned, .partial   moves old outputs aside, verifies what      script, outputs)
                             until complete)       it wrote, records app/device/settings)
      ──> compare (blind L/R, objective checks, optional paid review, $3 cap) ──> owner decides
      ──> promote (approved/<n>, re-verified refs, read-only) / rollback
      ──> package + package.json ──> verify (on the DELIVERED copy: sums, originals, reopen + reproduce per app, outputs)
```

`src/travelstudio/vfx/` modules:

| Module | Role |
|---|---|
| `paths` | `vfx_root()` = `~/TravelStudio/vfx` (`TS_VFX_ROOT` overrides it) |
| `protect` | protected-path registry `protected.json`; `freeze` / `check_frozen` / `make_readonly` |
| `workspace` | experiments, versions, `safe_output`, `promote`, `rollback` |
| `manifest` | pydantic records: FileRef, DirRef, AppInfo, RenderManifest, Approval, ExperimentRecord |
| `blender_boot`, `blender` | headless Blender: factory startup and **Metal asserted**; `render`, `reproduce` |
| `aftereffects` | ExtendScript via `osascript DoScriptFile ... with override`; `run_jsx`, `render_comp`, `reopen_check` |
| `resolve_vfx` | isolated `VFX_*` projects only: `open_isolated`, `delete_isolated`, `build_timeline`, `render_range`, `export_drp`, `verify_drp` |
| `mediaqa` | probe, PSNR, black/frozen/clipping checks, streaming `iter_rgb48` |
| `compare` | normalise, blind pair, diff report, verdict parsing |
| `review` | paid review gateway: budget, ledger, audit, derived clips only |
| `preflight` | catalog shortlist plus risks |
| `verify` | `verify_package` |
| `doctor` | capability matrix |

- **CLI:** `travelstudio vfx doctor | preflight | experiment | version | compare | promote | rollback | verify | protect | review spent`.
- **Skills** (`.claude/skills/`): `vfx-preflight`, `vfx-prototype`, `vfx-compare`, `vfx-verify`, `vfx-finish`.
- **Hook:** `.claude/hooks/vfx_guard.py` (PreToolUse). It denies writes into protected paths and asks before a paid review. It is best-effort: the primary protection is `chmod a-w` plus SHA256SUMS.

## 2. Capability matrix (as tested)

| App | Version | Scripted | Not scripted |
|---|---|---|---|
| Blender | 5.2.3 with Metal | scene build, Cycles render, save, reopen | n/a |
| After Effects | 25.1x68 | projects, comps, footage, effects, keyframes, masks, render queue | Roto Brush, tracker UI; modal dialogs block scripting |
| Resolve Studio | 21.1.1.10 | projects, pool, timeline append, render, .drp export/import | transitions, audio automation, most Fusion |
| FFmpeg | 8.0.1 | all QA and derivation | n/a |

## 3. Data layout

```
~/TravelStudio/vfx/
  protected.json                 registry (originals, frozen_final, approved, approved_dependency, resolve_projects)
  ledger.sqlite                  paid-review ledger, $3 default budget
  <reel>/experiments/<exp>/      experiment.json, v001.., superseded/, approved/<n>, current
     vNNN/{projects,renders,manifest,review}/  (+ .partial until mark_complete)
  verify/<pkg>_<stamp>/          VERIFY.json + VERIFY.md (never written into the package)
  tmp/                           adapter temp dirs (JSX results, reopen copies, reproduce renders)
```

`package.json` (verify spec):
- `originals[{path, sha256}]`
- `required[]`
- `blender[{blend, frames, reference_dir, tolerance_db}]`
- `aftereffects[{aep, comps, references, allowed_missing, template_re}]`
- `resolve[{drp, timeline, reference, section, allowed_offline, audio_unchecked}]`
- `outputs[{path, w, h, fps, frames, audio}]`

Classification is `bit_identical`, `within_tolerance`, `failed` or `skipped`. A skipped check is never ok.

## 4. Safety rules (enforced in code)

- **Never touched:** originals and frozen/approved packages. Adapters refuse protected paths. FINAL folders are read-only.
- **After Effects:**
  - A user's project is never saved.
  - A dirty open project makes every run **refuse**.
  - A delivered `.aep` is opened only as a **temp copy**: a read-only folder otherwise makes AE hang on a hidden auto-save modal.
- **Resolve:**
  - The adapter creates, renders, saves and deletes only `VFX_*` projects and its own `<stem>_verify_<stamp>` imports.
  - Protected projects are never loaded.
- **Blender:** Metal is required. A CPU render is a different image.
- **Comparisons** stream frames: one frame pair in memory at a time.
- **Cloud and privacy:**
  - Paid review runs only with `--review` and a confirmation.
  - Each run is checked against the $3 budget, and the cost is logged.
  - Uploads are derived and metadata-stripped. The unblinding key never leaves the machine.

## 5. Recovery

- **AE stuck** (script dialog not updating): a hidden modal. Force-quit AE; the delivered copy is never written. Reopen AE and choose **Continue** in Crash Repair.
- **Leftover Resolve temp projects:** delete projects matching `^.+_verify_\d{8}T\d{6}$` only, or `resolve_vfx.delete_isolated` for `VFX_*`.
- **Interrupted version:** a `.partial` file marks it. Start a new version (numbers are never reused). Nothing is promoted from a partial version.
- **Memory:** run verification with only the app it needs, and nothing else heavy open (16 GB machine).
