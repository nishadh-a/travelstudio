"""Resolve fakes for the VFX adapter (E1 T11): subclasses of the M3 fake object model in
`tests/unit/test_resolve_fake.py` (left untouched), adding what `vfx.resolve_vfx` calls and the quirks it must survive:

- every timeline also appears in the media pool as a `Type == "Timeline"` item (GetClipList includes it);
- AppendToTimeline's endFrame is EXCLUSIVE (inherited); `short_by` simulates the old `b-1` bug (items one short);
- LoadProject is allowed only for unprotected names; DeleteProject only for names containing `_verify_` and never
  for the open project; SaveProject on a protected project, DeleteTimelines and Quit raise `Forbidden`;
- ImportProject builds a project from `resolve.drps[path](project)`; ExportProject writes the file;
- rendering calls `resolve.render_hook(project, settings, path)` (default: writes a placeholder file).
"""
from __future__ import annotations

from pathlib import Path

from tests.unit.test_resolve_fake import (FakeMediaPool, FakeProject, FakeProjectManager, FakeResolve,  # noqa: F401
                                          Forbidden, NTSC)
from travelstudio.vfx import protect


class FakeTimelineClip:
    """The pool item Resolve adds for every timeline."""

    def __init__(self, tl):
        self.tl = tl
        self.path = ""

    def GetName(self):
        return self.tl.name

    def GetClipProperty(self, key=None):
        props = {"File Path": "", "Type": "Timeline", "Clip Name": self.tl.name}
        return props if key is None else props.get(key, "")


class VfxPool(FakeMediaPool):
    def __init__(self, project):
        super().__init__(project)
        self.deleted: list = []

    def CreateEmptyTimeline(self, name):
        tl = super().CreateEmptyTimeline(name)
        if tl is not None:
            self.current.clips.append(FakeTimelineClip(tl))
        return tl

    def DeleteClips(self, clips):
        self.deleted.extend(clips)
        return super().DeleteClips(clips)

    def DeleteTimelines(self, timelines):
        raise Forbidden("DeleteTimelines must never be called (timelines are renamed, not deleted)")

    def AppendToTimeline(self, infos):
        out = super().AppendToTimeline(infos)
        short = self.resolve.short_by
        for it in out:
            if short and it.kind == "video":
                it.end -= short
        return out


class VfxProject(FakeProject):
    def __init__(self, resolve, name):
        super().__init__(resolve, name)
        self.pool = VfxPool(self)
        self.jobs: dict = {}
        self.render_settings: dict = {}
        self.format = None
        self.rendered: list = []

    def DeleteAllRenderJobs(self):
        self.jobs.clear()
        return True

    def SetCurrentRenderFormatAndCodec(self, fmt, codec):
        self.format = (fmt, codec)
        return True

    def SetRenderSettings(self, settings):
        self.render_settings.update(settings)
        return True

    def AddRenderJob(self):
        jid = f"job-{len(self.jobs) + 1}"
        self.jobs[jid] = {"settings": dict(self.render_settings), "format": self.format, "status": "Ready"}
        return jid

    def StartRendering(self, jobs, *a):
        for j in jobs:
            s = self.jobs[j]["settings"]
            path = Path(s["TargetDir"]) / f"{s['CustomName']}.mov"
            self.resolve.render_hook(self, s, path)
            self.rendered.append((j, s, path))
            self.jobs[j]["status"] = "Complete"
        return True

    def GetRenderJobStatus(self, j):
        return {"JobStatus": self.jobs[j]["status"], "CompletionPercentage": 100}


def _write_placeholder(project, settings, path):
    Path(path).write_bytes(b"MOV")


class VfxPM(FakeProjectManager):
    def __init__(self, resolve, names):
        super().__init__(resolve, ())
        self.projects = {n: VfxProject(resolve, n) for n in names}
        self.loaded: list = []
        self.deleted: list = []
        self.exported: list = []
        self.saved_names: list = []

    def CreateProject(self, name, media_location=None):
        if name in self.projects or name in self.resolve.create_refuse:
            return None
        p = VfxProject(self.resolve, name)
        self.projects[name] = p
        self.current = p
        self.created.append(name)
        return p

    def LoadProject(self, name):
        if protect.resolve_project_protected(name):
            raise Forbidden(f"LoadProject on protected {name!r}")
        p = self.projects.get(name)
        if p is not None:
            self.current = p
            self.loaded.append(name)
        return p

    def DeleteProject(self, name):
        if "_verify_" not in name and not name.startswith("VFX_"):
            raise Forbidden(f"DeleteProject on {name!r}")
        if self.current is not None and self.current.name == name:
            return False                                  # Resolve refuses to delete the open project
        if name not in self.projects:
            return False
        del self.projects[name]
        self.deleted.append(name)
        return True

    def SaveProject(self):
        if self.current is not None and protect.resolve_project_protected(self.current.name):
            raise Forbidden(f"SaveProject on protected {self.current.name!r}")
        self.saved_names.append(self.current.name if self.current else None)
        return super().SaveProject()

    def ImportProject(self, path, name=None):
        build = self.resolve.drps.get(str(path))
        if build is None or name in self.projects:
            return False
        p = VfxProject(self.resolve, name)
        self.projects[name] = p
        build(p)
        return True

    def ExportProject(self, name, path, with_stills=True):
        if name not in self.projects:
            return False
        Path(path).write_bytes(b"DRP:" + name.encode())
        self.exported.append((name, str(path)))
        return True


class VfxResolve(FakeResolve):
    def __init__(self, projects=(), media=None, **kw):
        super().__init__((), media, **kw)
        self.pm = VfxPM(self, projects)
        self.short_by = 0
        self.drps: dict = {}
        self.render_hook = _write_placeholder
