"""Runs INSIDE Blender (only `bpy` + the stdlib; no travelstudio imports):

    Blender -b --factory-startup [file.blend] --python-exit-code 1 -P blender_boot.py -- '<json args>'

Args (one JSON string after `--`): {"mode": "probe"|"render"|"reopen", "scene_script": path|null, "out": dir,
"frames": "a,b,c" | [..], "save": path|null, "require_metal": true, "report": path}.

Production lessons encoded here:
- Device: without --factory-startup + Metal, Cycles silently renders on the CPU (different noise). Metal is enabled,
  ONLY Metal devices are used, and the device is asserted (exit 3, report `no Metal device`) and recorded.
  A Cycles scene whose own device is CPU is refused on reopen; in render mode the boot sets it to GPU.
- Frames: `seq -s,` leaves a trailing comma, so empty fields are ignored.
- Per-frame settings set only inside a render loop are not saved: the boot owns the loop and changes nothing but the
  frame and the output path; a scene script that registers a frame/render handler is refused when saving (exit 4):
  keyframe the setting instead, so the saved .blend reproduces it on reopen.
- The .blend is saved with absolute paths (`make_paths_absolute` + `relative_remap=False`) BEFORE rendering.
A report is always written (ok true/false); a Python error also prints its Traceback, which the adapter detects.
"""
import json
import os
import sys
import traceback

HANDLERS = ("frame_change_pre", "frame_change_post", "render_pre", "render_post")


class BootFailure(RuntimeError):
    def __init__(self, msg, code=2):
        super().__init__(msg)
        self.code = code


def parse_frames(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    return [int(x) for x in str(v).split(",") if x.strip()]


def frame_name(f):
    return "f_%04d.png" % int(f)


def setup_device(bpy, require_metal=True):
    """Enable Metal, use ONLY Metal devices. Returns "METAL:<names>" or "CPU"."""
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "METAL"
    if hasattr(p, "get_devices"):
        p.get_devices()
    else:
        p.refresh_devices()
    for d in p.devices:
        d.use = d.type == "METAL"
    used = [d.name for d in p.devices if d.use]
    if not used:
        if require_metal:
            raise BootFailure("no Metal device", 3)
        return "CPU"
    return "METAL:" + ",".join(used)


def _handler_counts(bpy):
    return {h: len(getattr(bpy.app.handlers, h, [])) for h in HANDLERS}


def _scene_device(bpy, device, require_metal, mode):
    sc = bpy.context.scene
    if sc.render.engine != "CYCLES":
        return device
    if sc.cycles.device != "GPU":
        if mode == "render" and device.startswith("METAL"):
            sc.cycles.device = "GPU"
        elif require_metal:
            raise BootFailure("the scene's Cycles device is CPU: renders would not match a Metal render", 3)
        else:
            return "CPU"
    return device


def _report_fields(bpy, device):
    sc = bpy.context.scene
    r = sc.render
    cyc = getattr(sc, "cycles", None)
    return {"ok": True, "blender": bpy.app.version_string, "device": device, "engine": r.engine,
            "samples": getattr(cyc, "samples", None) if r.engine == "CYCLES" else None,
            "seed": getattr(cyc, "seed", None) if r.engine == "CYCLES" else None,
            "view_transform": sc.view_settings.view_transform, "film_transparent": bool(r.film_transparent),
            "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage]}


def _write(path, obj):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def run(bpy, args):
    mode = args.get("mode")
    if mode not in ("probe", "render", "reopen"):
        raise BootFailure("unknown mode %r" % (mode,))
    require = bool(args.get("require_metal", True))
    device = setup_device(bpy, require)
    frames = parse_frames(args.get("frames"))
    if mode == "render":
        before = _handler_counts(bpy)
        script = args.get("scene_script")
        if script:
            ns = {"__name__": "__vfx__", "__file__": script, "bpy": bpy}
            with open(script) as fh:
                exec(compile(fh.read(), script, "exec"), ns)
        added = [h for h, n in _handler_counts(bpy).items() if n > before[h]]
        if added and args.get("save"):
            raise BootFailure("the scene script registered %s handler(s): per-frame settings set at render time are "
                              "not saved in the .blend; keyframe them instead" % ",".join(added), 4)
    if mode != "probe":
        device = _scene_device(bpy, device, require, mode)
    rep = _report_fields(bpy, device)
    if mode == "render" and args.get("save"):
        bpy.ops.file.make_paths_absolute()
        bpy.ops.wm.save_as_mainfile(filepath=args["save"], relative_remap=False)
        rep["saved"] = args["save"]
    if mode != "probe":
        out = args.get("out")
        if not out or not frames:
            raise BootFailure("render/reopen needs `out` and a non-empty `frames`")
        os.makedirs(out, exist_ok=True)
        sc = bpy.context.scene
        for f in frames:           # only the frame and the path change here: everything else is in the scene/keys
            sc.frame_set(f)
            sc.render.filepath = os.path.join(out, frame_name(f))
            bpy.ops.render.render(write_still=True)
        rep["frames"] = frames
    _write(args.get("report"), rep)
    return rep


def main(bpy):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = json.loads(argv[0]) if argv else {}
    try:
        run(bpy, args)
    except BootFailure as e:
        _write(args.get("report"), {"ok": False, "error": str(e)})
        print("VFXBOOT FAILED: %s" % e, file=sys.stderr)
        sys.exit(e.code)
    except Exception as e:
        traceback.print_exc()
        _write(args.get("report"), {"ok": False, "error": "%s: %s" % (type(e).__name__, e)})
        sys.exit(2)
    print("VFXBOOT DONE")


if __name__ == "__main__":
    import bpy  # noqa: E402  (only inside Blender)
    main(bpy)
