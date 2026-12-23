# TravelStudio: rules for agents

- **Originals are read-only.** Never write, move, rename or re-tag anything in a project's input folders or under a protected path (`travelstudio vfx protect list`). If the hook refuses a command, do not work around it.
- **The owner decides.** The person using this repo is "the owner" in the code and skills. Stop at every STOP in a skill. An AI review is never an approval.
- **Cloud is off by default.** Do not upload media unless the project's `privacy` switches allow it. Record any frame you look at with `travelstudio audit-view`.
- **Prove it.** Verify media by measuring it (frame counts, durations, pixel comparison), never by a tool's "complete" status. Anything not measured is `unknown`.
- **One heavy app at a time.** Never run two renders together, and never edit a project somebody else has open.
- Never identify people in footage. Describe what is visible.

Skills, in order: `vfx-preflight`, `vfx-prototype`, `vfx-compare`, `vfx-finish`, `vfx-verify`.
Commands: `.venv/bin/travelstudio doctor` · `.venv/bin/travelstudio vfx doctor` · `.venv/bin/pytest -q`.
