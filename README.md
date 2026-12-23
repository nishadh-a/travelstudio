# TravelStudio

**An AI video studio that runs Blender, After Effects and DaVinci Resolve for you, and never touches your originals.**

Point it at a folder of travel footage. It catalogues every shot, then [Claude Code](https://claude.com/claude-code) uses it to plan an effect, build two versions of it in real professional apps, compare them blind, and hand you a finished Resolve project. Nothing is final until you approve it.

It was built while making real travel reels. The rules in here exist because something went wrong without them.

```mermaid
flowchart LR
    F[Your footage<br>read-only] --> C[Catalogue<br>shots, motion, faces, speech]
    C --> P[vfx-preflight<br>can this effect work?]
    P -->|you choose| T[vfx-prototype<br>two real versions]
    T --> B[Blender]
    T --> A[After Effects]
    B --> X[vfx-compare<br>blind A/B]
    A --> X
    X -->|you approve| R[vfx-finish<br>DaVinci Resolve]
    R --> V[vfx-verify<br>reopen and re-render]
    V --> D[Finished package]
```

## Why it's different

- **It drives the real apps.** You get an editable `.blend`, `.aep` and `.drp`, not a flat AI-generated clip.
- **Your originals are safe.** A Claude Code hook blocks writes to protected folders, the app adapters refuse them too, and finished packages are locked and checksummed.
- **"Done" has to be proved.** Render tools report success on broken files. Here frames are counted, projects are reopened, and delivered work is re-rendered and compared.
- **The reviewer can't be led.** The first AI review sees a silent, renamed clip with no brief, and must say what it sees. Only then is it told what the effect was meant to be.
- **Private by default.** Cloud features are off until you switch each one on. Uploads are small re-encoded copies without location data, and every one is logged.
- **A hard spending cap.** Paid reviews are refused when they would go over budget ($3 by default).

## Install

You need a Mac with Apple Silicon, Python 3.11, [ffmpeg](https://ffmpeg.org) and [ExifTool](https://exiftool.org).

```bash
git clone https://github.com/nishadh-a/travelstudio.git
cd travelstudio
python3.11 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/travelstudio doctor
.venv/bin/travelstudio vfx doctor
```

The two `doctor` commands list what is ready and what is missing. You only need the apps you plan to use:

| App | Tested version | Used for |
|---|---|---|
| Blender | 5.2 | 3D scenes and simulation |
| After Effects | 2025 | Compositing and motion graphics |
| DaVinci Resolve **Studio** | 21 | Final assembly. The free version does not allow outside scripting |

## Catalogue your footage

```bash
.venv/bin/travelstudio project create --name "My Trip" --slug my-trip --input ~/Movies/my-trip
.venv/bin/travelstudio ingest --project my-trip
.venv/bin/travelstudio analyze --project my-trip
.venv/bin/travelstudio moments --project my-trip
.venv/bin/travelstudio vfx protect add ~/Movies/my-trip --reason originals
```

`ingest` reads the files and makes small working copies. `analyze` finds shots, camera movement, faces (presence only, never identity) and speech. `moments` picks out the highlights. All of them run on your Mac and can be repeated safely. Projects live in `~/TravelStudio/`, which you can change with `TS_PROJECTS_ROOT` and `TS_VFX_ROOT`.

## Make an effect

Open the folder in Claude Code and describe what you want:

> Use vfx-preflight on my-trip: a waterfall that turns into the city skyline at night.

| Skill | What happens | Where it stops |
|---|---|---|
| `vfx-preflight` | Finds real shots that could work, with measured risks | Before any render |
| `vfx-prototype` | Builds two different 3–5 second versions | Before a full reel |
| `vfx-compare` | Blind left/right comparison and defect checks | Before choosing |
| `vfx-finish` | Assembles the approved version in Resolve | Before locking it |
| `vfx-verify` | Reopens and re-renders the delivered package | With a pass or fail |

You make the decision at every stop.

## Optional extras

- **AI review and shot descriptions** use Gemini. Set the provider, model and prices in your project's `project.yaml`, and turn on the privacy switches you accept.
- **Face presence** needs OpenCV's YuNet model, `face_detection_yunet_2023mar.onnx`, in `~/.local/share/travelstudio-tools/models/`.
- **Object masks and depth** use SAM 2.1 and Depth Anything V2 in a separate Python environment. Versions and checksums are in [`models.json`](src/travelstudio/vfx/scene/models.json).

## Lessons built into the code

- After Effects can hang on a hidden window when a project sits in a read-only folder, so delivered projects are opened as temporary copies.
- In Resolve's scripting API the end frame is exclusive. Off by one leaves a one-frame gap, so timelines are checked for gaps after they are built.
- Blender can fall back to the CPU, which gives a different image. Metal is checked before every render.
- Video models sample about one frame per second and miss fast transitions. Reviews slow down the important moment.
- A technically perfect effect can still fail to read on a phone. That is why the blind review exists.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limits

- Mac only: it relies on AppleScript, Metal and the Mac versions of these apps.
- After Effects is expected at the 2025 install path, and must already be open.
- This release covers cataloguing, effects and finishing. It does not write scripts, choose music or cut a whole film.
- The write-protection hook is a strong safety net, not a guarantee. Keep a backup of your footage.

## Development

```bash
.venv/bin/pytest -q                  # about 6 minutes, no apps needed
```

Good first contributions: Windows adapters, newer After Effects versions, and new effect recipes. Please do not add real people's footage to issues or tests.

## Licence

[MIT](LICENSE). Blender, After Effects, DaVinci Resolve and the optional models have their own licences. This project is not affiliated with their makers.
