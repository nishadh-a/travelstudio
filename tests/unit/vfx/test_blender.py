"""Blender adapter (E1 T9) with a fake runner, plus blender_boot.py's logic against a tiny fake `bpy`.

Lessons encoded: device asserted and recorded (no silent CPU), exit code 0 + Traceback is a failure, tolerant frame
list (trailing comma), per-frame settings must be keyframed (a per-frame handler is refused when saving), .blend
saved with absolute paths BEFORE rendering, every frame counted and timestamped after the run."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from travelstudio.vfx import blender as B
from travelstudio.vfx import blender_boot as boot
from travelstudio.vfx import protect


def _png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), "RGBA").save(path)


def _img(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
    a[..., 3] = 255
    return a


REPORT_OK = {"ok": True, "blender": "5.2.3 LTS", "device": "METAL:Apple M4 Max (GPU - 40 cores)", "engine": "CYCLES",
             "samples": 16, "seed": 0, "view_transform": "Standard", "film_transparent": False,
             "resolution": [64, 64, 100]}


class FakeBlender:
    """Stands in for `subprocess.run` of Blender: reads the JSON args after `--`, writes frames and the report."""

    def __init__(self, *, report=None, log="", rc=0, write_frames=True, skip=(), stale=(), image=None):
        self.report, self.log, self.rc = report if report is not None else dict(REPORT_OK), log, rc
        self.write_frames, self.skip, self.stale = write_frames, set(skip), set(stale)
        self.image = image or (lambda f: _img(f))
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), kw))
        args = json.loads(cmd[cmd.index("--") + 1])
        frames = boot.parse_frames(args.get("frames"))
        out = Path(args["out"]) if args.get("out") else None
        if self.write_frames and out is not None:
            for f in frames:
                if f in self.skip:
                    continue
                p = out / boot.frame_name(f)
                _png(p, self.image(f))
                if f in self.stale:
                    os.utime(p, (time.time() - 3600, time.time() - 3600))
        if args.get("save") and self.report.get("ok"):
            Path(args["save"]).write_bytes(b"BLENDER-v502")
        if self.report is not False:
            Path(args["report"]).write_text(json.dumps({**self.report, "frames": frames}))
        return SimpleNamespace(returncode=self.rc, stdout="Blender 5.2.3 LTS\n" + self.log, stderr="")


@pytest.fixture
def scene(tmp_path):
    s = tmp_path / "scene.py"
    s.write_text("import bpy\n")
    return s


# --- the frame parser ------------------------------------------------------------------------------------------
def test_frame_parser_ignores_empty_fields():
    assert boot.parse_frames("30,31,") == [30, 31]
    assert boot.parse_frames(",1,,2 , ") == [1, 2]
    assert boot.parse_frames([3, 4]) == [3, 4]
    assert boot.parse_frames(None) == []


# --- run_boot ---------------------------------------------------------------------------------------------------
def test_run_boot_command_shape(tmp_path):
    fake = FakeBlender()
    blend = tmp_path / "x.blend"
    blend.write_bytes(b"x")
    B.run_boot({"mode": "reopen", "out": str(tmp_path / "o"), "frames": [1], "report": str(tmp_path / "r.json")},
               blend=blend, run=fake)
    cmd = fake.calls[0][0]
    assert cmd[0] == B.BLENDER and cmd[1] == "-b" and "--factory-startup" in cmd
    assert cmd.index("--factory-startup") < cmd.index(str(blend)) < cmd.index("-P")
    assert cmd[cmd.index("-P") + 1] == str(B.BOOT)
    assert cmd.index("--python-exit-code") < cmd.index("-P")
    assert json.loads(cmd[-1])["mode"] == "reopen" and cmd[-2] == "--"     # ONE json string after `--`


def test_traceback_in_log_raises_even_with_exit_zero(tmp_path):
    fake = FakeBlender(log="Traceback (most recent call last):\n  File x\nNameError: y\n", rc=0)
    with pytest.raises(B.BlenderError, match="Traceback"):
        B.run_boot({"mode": "probe", "report": str(tmp_path / "r.json")}, run=fake)


def test_nonzero_exit_raises(tmp_path):
    with pytest.raises(B.BlenderError, match="exit"):
        B.run_boot({"mode": "probe", "report": str(tmp_path / "r.json")}, run=FakeBlender(rc=3))


def test_missing_report_raises(tmp_path):
    with pytest.raises(B.BlenderError, match="report"):
        B.run_boot({"mode": "probe", "report": str(tmp_path / "r.json")}, run=FakeBlender(report=False))


def test_report_not_ok_no_metal_raises(tmp_path):
    fake = FakeBlender(report={"ok": False, "error": "no Metal device"})
    with pytest.raises(B.BlenderError, match="no Metal device"):
        B.run_boot({"mode": "probe", "report": str(tmp_path / "r.json")}, run=fake)


# --- render -----------------------------------------------------------------------------------------------------
def test_render_success_manifest(tmp_path, scene):
    out, save = tmp_path / "frames", tmp_path / "proj" / "s.blend"
    save.parent.mkdir()
    m = B.render(scene, out, [1, 2, 3], save=save, run=FakeBlender())
    assert m.complete and m.frames == [1, 2, 3]
    assert m.app.name == "blender" and m.app.device.startswith("METAL") and m.app.version == "5.2.3 LTS"
    assert m.app.settings["engine"] == "CYCLES" and m.app.settings["view_transform"] == "Standard"
    assert m.sequences[0].files == 3 and m.project.path == str(save.resolve()) and m.script.role == "script"
    assert Path(m.log).is_file()


def test_render_missing_frame_raises(tmp_path, scene):
    with pytest.raises(B.BlenderError, match="missing"):
        B.render(scene, tmp_path / "o", [1, 2, 3], run=FakeBlender(skip={2}))


def test_render_frame_older_than_start_raises(tmp_path, scene):
    with pytest.raises(B.BlenderError, match="older"):
        B.render(scene, tmp_path / "o", [1, 2], run=FakeBlender(stale={2}))


def test_render_exit_zero_but_nothing_rendered_raises(tmp_path, scene):
    with pytest.raises(B.BlenderError, match="missing"):
        B.render(scene, tmp_path / "o", [1], run=FakeBlender(write_frames=False))


def test_render_cpu_device_refused(tmp_path, scene):
    fake = FakeBlender(report={**REPORT_OK, "device": "CPU"})
    with pytest.raises(B.BlenderError, match="CPU|Metal"):
        B.render(scene, tmp_path / "o", [1], run=fake)


def test_render_refuses_existing_frame(tmp_path, scene):
    out = tmp_path / "o"
    _png(out / boot.frame_name(1), _img())
    fake = FakeBlender()
    with pytest.raises(FileExistsError):
        B.render(scene, out, [1], run=fake)
    assert fake.calls == []


def test_render_refuses_protected_out(tmp_path, scene):
    d = tmp_path / "frozen"
    d.mkdir()
    protect.add_path(d, "approved")
    with pytest.raises(PermissionError):
        B.render(scene, d / "frames", [1], run=FakeBlender())


def test_render_refuses_empty_frame_list(tmp_path, scene):
    with pytest.raises(ValueError):
        B.render(scene, tmp_path / "o", [], run=FakeBlender())


# --- reproduce --------------------------------------------------------------------------------------------------
def _close(f: int) -> np.ndarray:
    a = _img(f).copy()
    a[0, 0, 0] = (int(a[0, 0, 0]) + 7) % 256             # tiny difference: high but < 99 dB PSNR
    return a


def test_reproduce_classifies_bit_identical_and_within_tolerance(tmp_path):
    ref = tmp_path / "ref"
    for f in (1, 2):
        _png(ref / boot.frame_name(f), _img(f))
    blend = tmp_path / "d.blend"
    blend.write_bytes(b"x")
    fake = FakeBlender(image=lambda f: _img(f) if f == 1 else _close(f))
    r = B.reproduce(blend, [1, 2], ref, run=fake, workdir=tmp_path / "w")
    assert r["per_frame_db"][1] == 99.0 and 60 <= r["per_frame_db"][2] < 99
    assert r["bit_identical"] == [1] and r["within_tolerance"] == [2] and r["ok"] is True
    assert r["device"].startswith("METAL") and r["version"] == "5.2.3 LTS"
    args = json.loads(fake.calls[0][0][-1])
    assert args["mode"] == "reopen" and args["require_metal"] is True and args.get("save") is None


def test_reproduce_below_tolerance_not_ok(tmp_path):
    ref = tmp_path / "ref"
    _png(ref / boot.frame_name(1), _img(1))
    blend = tmp_path / "d.blend"
    blend.write_bytes(b"x")
    r = B.reproduce(blend, [1], ref, run=FakeBlender(image=lambda f: _img(99)), workdir=tmp_path / "w")
    assert r["ok"] is False and r["failed"] == [1]


# --- blender_boot against a fake bpy ----------------------------------------------------------------------------
class _Dev(SimpleNamespace):
    pass


def _fake_bpy(devices, log):
    prefs = SimpleNamespace(compute_device_type="NONE", devices=[])

    def get_devices():
        prefs.devices = devices
    prefs.get_devices = get_devices
    cycles_addon = SimpleNamespace(preferences=prefs)
    render = SimpleNamespace(engine="CYCLES", filepath="", resolution_x=64, resolution_y=64,
                             resolution_percentage=100, film_transparent=False)
    scene = SimpleNamespace(render=render, cycles=SimpleNamespace(device="GPU", samples=16, seed=0),
                            view_settings=SimpleNamespace(view_transform="Standard"),
                            frame_set=lambda f: log.append(("frame_set", f)))
    handlers = SimpleNamespace(frame_change_pre=[], frame_change_post=[], render_pre=[], render_post=[])
    ops = SimpleNamespace(
        file=SimpleNamespace(make_paths_absolute=lambda: log.append(("abs",))),
        wm=SimpleNamespace(save_as_mainfile=lambda **k: log.append(("save", k))),
        render=SimpleNamespace(render=lambda **k: log.append(("render", scene.render.filepath, k))))
    return SimpleNamespace(context=SimpleNamespace(preferences=SimpleNamespace(addons={"cycles": cycles_addon}),
                                                   scene=scene),
                           app=SimpleNamespace(version_string="5.2.3 LTS", handlers=handlers), ops=ops)


METAL = [_Dev(name="Apple M4 Max (GPU)", type="METAL", use=False), _Dev(name="Apple M4 Max", type="CPU", use=True)]


def test_boot_metal_enabled_only_metal_used():
    log = []
    bpy = _fake_bpy([_Dev(**vars(d)) for d in METAL], log)
    dev = boot.setup_device(bpy, require_metal=True)
    assert dev == "METAL:Apple M4 Max (GPU)"
    used = {d.type: d.use for d in bpy.context.preferences.addons["cycles"].preferences.devices}
    assert used == {"METAL": True, "CPU": False}


def test_boot_no_metal_device_fails():
    bpy = _fake_bpy([_Dev(name="cpu", type="CPU", use=True)], [])
    with pytest.raises(boot.BootFailure, match="no Metal device") as e:
        boot.setup_device(bpy, require_metal=True)
    assert e.value.code == 3


def test_boot_render_saves_absolute_before_rendering_and_reports(tmp_path):
    log = []
    bpy = _fake_bpy([_Dev(**vars(d)) for d in METAL], log)
    scr = tmp_path / "s.py"
    scr.write_text("assert __name__ == '__vfx__'\nbpy.context.scene.cycles.samples = 32\n")
    args = {"mode": "render", "scene_script": str(scr), "out": str(tmp_path / "o"), "frames": "5,6,",
            "save": str(tmp_path / "s.blend"), "require_metal": True, "report": str(tmp_path / "r.json")}
    rep = boot.run(bpy, args)
    kinds = [e[0] for e in log]
    assert kinds.index("abs") < kinds.index("save") < kinds.index("render")
    save = next(e for e in log if e[0] == "save")[1]
    assert save["relative_remap"] is False and save["filepath"] == str(tmp_path / "s.blend")
    renders = [e for e in log if e[0] == "render"]
    assert [Path(e[1]).name for e in renders] == ["f_0005.png", "f_0006.png"] and renders[0][2] == {"write_still": True}
    assert rep["ok"] and rep["frames"] == [5, 6] and rep["samples"] == 32 and rep["device"].startswith("METAL")
    assert json.loads(Path(args["report"]).read_text()) == rep


def test_boot_refuses_per_frame_handler_when_saving(tmp_path):
    bpy = _fake_bpy([_Dev(**vars(d)) for d in METAL], [])
    scr = tmp_path / "s.py"
    scr.write_text("bpy.app.handlers.frame_change_pre.append(lambda sc, *a: None)\n")
    args = {"mode": "render", "scene_script": str(scr), "out": str(tmp_path / "o"), "frames": [1],
            "save": str(tmp_path / "s.blend"), "require_metal": True, "report": str(tmp_path / "r.json")}
    with pytest.raises(boot.BootFailure, match="keyframe"):
        boot.run(bpy, args)


def test_boot_cycles_scene_on_cpu_is_refused_on_reopen(tmp_path):
    bpy = _fake_bpy([_Dev(**vars(d)) for d in METAL], [])
    bpy.context.scene.cycles.device = "CPU"
    args = {"mode": "reopen", "out": str(tmp_path / "o"), "frames": [1], "require_metal": True,
            "report": str(tmp_path / "r.json")}
    with pytest.raises(boot.BootFailure, match="CPU"):
        boot.run(bpy, args)


def test_boot_main_writes_failure_report(tmp_path, monkeypatch):
    bpy = _fake_bpy([_Dev(name="cpu", type="CPU", use=True)], [])
    rp = tmp_path / "r.json"
    monkeypatch.setattr("sys.argv", ["blender", "-b", "--", json.dumps({"mode": "probe", "report": str(rp),
                                                                       "require_metal": True})])
    with pytest.raises(SystemExit) as e:
        boot.main(bpy)
    assert e.value.code == 3 and json.loads(rp.read_text()) == {"ok": False, "error": "no Metal device"}


# --- review finding 7: stale frames never count -------------------------------------------------------------------
def test_render_refuses_out_dir_with_any_png_before_the_run(tmp_path, scene):
    out = tmp_path / "o"
    _png(out / boot.frame_name(99), _img())                  # a frame NOT requested: would inflate the DirRef
    fake = FakeBlender()
    with pytest.raises(FileExistsError, match="png"):
        B.render(scene, out, [1, 2], run=fake)
    assert fake.calls == []


def test_render_dirref_covers_exactly_the_requested_frames(tmp_path, scene):
    class Extra(FakeBlender):
        def __call__(self, cmd, **kw):
            r = super().__call__(cmd, **kw)
            args = json.loads(cmd[cmd.index("--") + 1])
            _png(Path(args["out"]) / "stray.png", _img(7))   # the run left an extra PNG
            return r
    with pytest.raises(B.BlenderError, match="stray"):
        B.render(scene, tmp_path / "o", [1, 2], run=Extra())
    m = B.render(scene, tmp_path / "o2", [1, 2], run=FakeBlender())
    assert m.sequences[0].files == 2
