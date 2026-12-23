"""A small fake of the DaVinci Resolve scripting object model (M3 T13), used by the resolve adapter and round-trip
tests. It models only what `interchange.resolve` / `interchange.roundtrip` call, with switches for the quirks the
adapter must survive: pool items invalid right after import, an importer that fails, OTIO source starts read as
absolute timecode, source frames reported with the clip's start timecode added, and project-name collisions.

Calls that must never happen on a user's project (LoadProject, DeleteProject, CloseProject, Quit, DeleteTimelines on
another project ...) raise immediately, so a test fails loudly if the adapter ever reaches for them."""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Optional

import opentimelineio as otio

from travelstudio.interchange.otio_export import url_to_path

NTSC = Fraction(30000, 1001)


class Forbidden(AssertionError):
    pass


def tc_frames(tc: str, rate: float) -> int:
    hh, mm, ss, ff = (int(x) for x in tc.replace(";", ":").split(":"))
    nominal = round(rate)
    frames = ((hh * 60 + mm) * 60 + ss) * nominal + ff
    if ";" in tc:
        minutes = hh * 60 + mm
        frames -= 2 * (minutes - minutes // 10)
    return frames


class FakeMPI:
    """A media pool item. `fps` None = a still. `start_tc` = the file's start timecode (or None)."""

    def __init__(self, pool: "FakeMediaPool", path: str, *, fps: Optional[float], frames: Optional[int],
                 start_tc: Optional[str] = None, invalid_checks: int = 0):
        self.pool, self.path, self.fps, self.frames, self.start_tc = pool, path, fps, frames, start_tc
        self.invalid_checks = invalid_checks           # property reads that come back empty (just imported)
        self.proxy: Optional[str] = None
        self.uid = f"mpi-{len(pool.all_items)}"

    @property
    def still(self) -> bool:
        return self.fps is None

    def GetName(self):
        return Path(self.path).name

    def GetUniqueId(self):
        return self.uid

    def GetClipProperty(self, key=None):
        if self.invalid_checks > 0:
            self.invalid_checks -= 1
            return {} if key is None else ""
        import unicodedata
        fp = unicodedata.normalize("NFD", self.path) if self.pool.resolve.nfd_paths else self.path
        props = {"File Path": fp, "Clip Name": Path(self.path).name,
                 "Type": "Still" if self.still else "Video + Audio",
                 "FPS": self.fps if self.fps is not None else "", "Frames": str(self.frames or 1),
                 "Start TC": self.start_tc or "00:00:00:00",
                 "Proxy Media Path": self.proxy or "", "Proxy": "Linked" if self.proxy else "None"}
        return props if key is None else props.get(key, "")

    ALLOWED_FPS = (16, 18, 23.976, 24, 25, 29.97, 30, 47.952, 48, 50, 59.94, 60, 72, 95.904, 96, 100, 119.88, 120)

    def SetClipProperty(self, key, value):
        if key == "FPS" and not self.pool.resolve.fps_locked:
            v = float(value)
            if self.pool.resolve.snap_fps:             # measured: "26" reads back as 24 (rc2)
                v = max((f for f in self.ALLOWED_FPS if f <= v), default=v)
            self.fps = v
            return True
        return False

    def LinkProxyMedia(self, path):
        if self.pool.resolve.proxy_fail and path in self.pool.resolve.proxy_fail:
            return False
        self.proxy = path
        return True

    def tc(self) -> int:
        return tc_frames(self.start_tc, self.fps) if (self.start_tc and self.fps) else 0


class FakeItem:
    def __init__(self, timeline: "FakeTimeline", kind: str, track: int, *, name: str, mpi: Optional[FakeMPI],
                 start: int, end: int, src_start: int, src_end: int, enabled: bool = True,
                 speed: float = 100.0, item_type: Optional[str] = None):
        self.timeline, self.kind, self.track = timeline, kind, track
        self.name, self.mpi = name, mpi
        self.start, self.end, self.src_start, self.src_end = start, end, src_start, src_end
        self.enabled, self.speed = enabled, speed
        self.type = item_type or kind
        self.src_time: Optional[float] = None          # source start seconds from the clip's first frame
        self.tc_off = (mpi.tc() if (mpi is not None and timeline.project.resolve.report_with_tc) else 0)
        self.props = {"AudioVolume": 0.0, "AudioVolumeEnabled": True} if kind == "audio" else {}
        self.uid = f"item-{id(self)}"

    def GetType(self):
        return self.type

    def GetName(self):
        return self.name

    def SetName(self, name):
        self.name = name
        return True

    def GetUniqueId(self):
        return self.uid

    def GetStart(self, subframe=False):
        return self.start

    def GetEnd(self, subframe=False):
        return self.end

    def GetDuration(self, subframe=False):
        return self.end - self.start

    def GetSourceStartFrame(self):
        return self.src_start

    def GetSourceEndFrame(self):
        return self.src_end

    def GetLeftOffset(self, subframe=False):
        if self.mpi is None or not self.mpi.fps:
            return 0
        off = self.tc_off
        return round((self.src_start - off) / self.mpi.fps * float(self.timeline.rate))

    def GetRightOffset(self, subframe=False):
        if self.mpi is None or not self.mpi.fps:
            return 0
        off = self.tc_off
        true_end = getattr(self, "true_end", self.src_end - off)
        return round((self.mpi.frames - true_end) / self.mpi.fps * float(self.timeline.rate))

    def GetSourceStartTime(self):
        if self.src_time is not None:
            return self.src_time
        if self.mpi is None or not self.mpi.fps:
            return 0.0
        return (self.src_start - self.tc_off) / self.mpi.fps

    def GetMediaPoolItem(self):
        return self.mpi

    def GetClipEnabled(self):
        return self.enabled

    def SetClipEnabled(self, value):
        self.enabled = bool(value)
        return True

    def GetSpeed(self):
        return {"Percentage": self.speed}

    def SetSpeed(self, options):
        pct = float(options["Percentage"])
        src = getattr(self, "src_len", self.src_end - self.src_start)     # the range it was given
        rate = self.mpi.fps if self.mpi and self.mpi.fps else float(self.timeline.rate)
        self.end = self.start + round(src / rate * float(self.timeline.rate) * 100.0 / pct)
        self.src_end = math.floor(self.src_start + src + 1e-6)
        self.speed = pct
        return True

    def GetProperties(self):
        return dict(self.props)

    def SetProperties(self, props):
        if self.kind != "audio" and any(k.startswith("Audio") for k in props):
            return False
        self.props.update(props)
        return True

    def AddTransition(self, options):
        if self.timeline.project.resolve.refuse_transitions:
            return None
        d = int(options.get("duration") or 24)
        edge = self.end if options.get("position") == "end" else self.start
        t = FakeItem(self.timeline, self.kind, self.track, name="Cross Dissolve", mpi=None,
                     start=edge - d // 2, end=edge - d // 2 + d, src_start=0, src_end=0,
                     item_type="transition")
        self.timeline.transitions.append((self, dict(options)))
        self.timeline.tracks[self.kind][self.track - 1].append(t)
        return t


class FakeTimeline:
    def __init__(self, project: "FakeProject", name: str, start_frame: int = 108000):
        self.project, self.name, self.start_frame = project, name, start_frame
        self.tracks = {"video": [[]], "audio": [[]]}
        self.track_enabled = {"video": [True], "audio": [True]}
        self.settings = {}
        self.transitions = []
        self.rate = NTSC

    def GetName(self):
        return self.name

    def SetName(self, name):
        self.name = name
        return True

    def GetUniqueId(self):
        return f"tl-{id(self)}"

    def GetStartFrame(self):
        return self.start_frame

    def GetEndFrame(self):
        ends = [i.end for kind in self.tracks.values() for t in kind for i in t]
        return max(ends, default=self.start_frame)

    def GetStartTimecode(self):
        return "01:00:00:00" if self.start_frame == 108000 else "00:00:00:00"

    def GetTrackCount(self, kind):
        return len(self.tracks[kind])

    def AddTrack(self, kind, sub=None):
        self.tracks[kind].append([])
        self.track_enabled[kind].append(True)
        return True

    def GetItemListInTrack(self, kind, index):
        return sorted(self.tracks[kind][index - 1], key=lambda i: i.start)

    def GetIsTrackEnabled(self, kind, index):
        return self.track_enabled[kind][index - 1]

    def SetTrackEnable(self, kind, index, value):
        self.track_enabled[kind][index - 1] = bool(value)
        return True

    def GetSetting(self, key=None):
        merged = {**self.project.settings, **self.settings}
        return merged if key is None else merged.get(key, "")

    def SetSetting(self, key, value):
        self.settings[key] = str(value)
        return True

    def ensure(self, kind, index):
        while len(self.tracks[kind]) < index:
            self.AddTrack(kind)
        return self.tracks[kind][index - 1]


class FakeFolder:
    def __init__(self, name):
        self.name, self.clips, self.subfolders = name, [], []

    def GetName(self):
        return self.name

    def GetClipList(self):
        return list(self.clips)

    def GetSubFolderList(self):
        return list(self.subfolders)


class FakeMediaPool:
    def __init__(self, project: "FakeProject"):
        self.project = project
        self.resolve = project.resolve
        self.root = FakeFolder("Master")
        self.current = self.root
        self.all_items: list[FakeMPI] = []
        self.import_calls: list[list[str]] = []

    def GetRootFolder(self):
        return self.root

    def AddSubFolder(self, parent, name):
        f = FakeFolder(name)
        parent.subfolders.append(f)
        return f

    def SetCurrentFolder(self, folder):
        self.current = folder
        return True

    def GetCurrentFolder(self):
        return self.current

    def ImportMedia(self, paths):
        r = self.resolve
        if not self.import_calls:
            self.settings_at_first_import = dict(self.project.settings)
        self.import_calls.append(list(paths))
        out = []
        for p in paths:
            spec = r.media.get(p)
            if spec is None or p in r.unsupported:
                continue
            if r.drop_first.get(p, 0) > 0:          # the first import(s) silently return nothing for this path
                r.drop_first[p] -= 1
                continue
            if p in r.sequence_paths:                   # Resolve grouped it into an image sequence
                stem, ext = p.rsplit(".", 1)
                p = f"{stem}[3122-3123].{ext}"
            item = FakeMPI(self, p, fps=spec.get("resolve_fps", spec.get("fps")), frames=spec.get("frames"), start_tc=spec.get("start_tc"),
                           invalid_checks=r.invalid_checks.get(p, 0))
            r.invalid_checks[p] = 0
            self.all_items.append(item)
            self.current.clips.append(item)
            out.append(item)
        return out

    def DeleteClips(self, clips):
        for c in clips:
            for f in [self.root] + self.root.subfolders:
                if c in f.clips:
                    f.clips.remove(c)
        return True

    def _find(self, path) -> Optional[FakeMPI]:
        for f in [self.root] + self.root.subfolders:
            for c in f.clips:
                if c.path == path:
                    return c
        return None

    def CreateEmptyTimeline(self, name):
        return self.project._new_timeline(name)

    def ImportTimelineFromFile(self, path, options=None):
        r = self.resolve
        fmt = "fcpxml" if str(path).endswith(".fcpxml") else "otio"
        r.timeline_imports.append((str(path), dict(options or {})))
        if fmt in r.fail_import:
            return None
        if fmt == "fcpxml":                    # the fake reads the sibling OTIO (same edit) for an FCPXML import
            path = Path(str(path)).with_suffix(".otio")
        tl = otio.adapters.read_from_file(str(path))
        timeline = self.project._new_timeline((options or {}).get("timelineName") or tl.name)
        rate = float(NTSC)
        for track in tl.tracks:
            kind = "video" if track.kind == otio.schema.TrackKind.Video else "audio"
            index = sum(1 for t in tl.tracks[: list(tl.tracks).index(track) + 1]
                        if (t.kind == otio.schema.TrackKind.Video) == (kind == "video"))
            timeline.ensure(kind, index)
            if not track.enabled and r.honour_track_enable:
                timeline.SetTrackEnable(kind, index, False)
            for child in track:
                if isinstance(child, otio.schema.Transition):
                    cut = timeline.start_frame + round(track.range_of_child(
                        track[list(track).index(child) + 1]).start_time.value_rescaled_to(rate))
                    t = FakeItem(timeline, kind, index, name=child.name, mpi=None,
                                 start=cut - round(child.in_offset.value_rescaled_to(rate)),
                                 end=cut + round(child.out_offset.value_rescaled_to(rate)), src_start=0, src_end=0,
                                 item_type="transition")
                    if not r.drop_transitions:
                        timeline.tracks[kind][index - 1].append(t)
                    continue
                if not isinstance(child, otio.schema.Clip):
                    continue
                rr = track.range_of_child(child)
                start = timeline.start_frame + round(rr.start_time.value_rescaled_to(rate))
                n = round(rr.duration.value_rescaled_to(rate))
                p = url_to_path(child.media_reference.target_url)
                mpi = self._find(p)
                if mpi is None and (options or {}).get("importSourceClips", True):
                    mpi = (self.ImportMedia([p]) or [None])[0]
                scalar = 1.0
                for e in child.effects:
                    if isinstance(e, otio.schema.LinearTimeWarp):
                        scalar *= e.time_scalar
                src_rate = child.source_range.start_time.rate
                s = child.source_range.start_time.value
                avail = child.media_reference.available_range
                a0 = avail.start_time.to_seconds() if avail is not None else 0.0
                rel_s = s / src_rate - a0        # Resolve: source start relative to the media's first frame
                if r.relink_tc and mpi is not None and mpi.tc():      # measured: relinked to ANOTHER file
                    mpi = next((c for c in self.all_items if not c.tc() and not c.still and c is not mpi), mpi)
                elif r.otio_absolute_tc and mpi is not None and mpi.tc():
                    rel_s = s / src_rate - mpi.tc() / mpi.fps    # the quirk: OTIO start read as absolute timecode
                if r.otio_grid_floor:            # the quirk: source start floored onto the timeline frame grid
                    rel_s = math.floor(rel_s * rate + 1e-6) / rate
                if r.relink_short and mpi is not None and not mpi.still and mpi.fps:
                    need = rel_s + n / rate * scalar             # source seconds the clip must cover
                    if need > mpi.frames / mpi.fps + 1e-6:      # measured: relinked to a long-enough other file
                        mpi = next((c for c in self.all_items if c is not mpi and not c.still and c.fps
                                    and c.frames / c.fps >= need), mpi)
                if mpi is not None and mpi.still:
                    src_start, src_end = 0, n
                else:
                    clip_rate = mpi.fps if mpi is not None and mpi.fps else src_rate
                    if r.otio_grid_floor:
                        src_start = max(0, math.floor(rel_s * clip_rate + 1e-6))
                        src_end = math.floor(rel_s * clip_rate + n / rate * scalar * clip_rate + 1e-6)
                    else:
                        src_start = max(0, round(rel_s * clip_rate))
                        exact_end = rel_s * clip_rate + n / rate * scalar * clip_rate
                        src_end = math.ceil(exact_end - 1e-9) if r.ceil_end else round(exact_end)
                off = mpi.tc() if (r.report_with_tc and mpi is not None) else 0
                item = FakeItem(timeline, kind, index, name=child.name if not r.untagged else
                                (mpi.GetName() if mpi else "offline"), mpi=mpi, start=start, end=start + n,
                                src_start=src_start + off, src_end=src_end + off, enabled=child.enabled,
                                speed=scalar * 100.0)
                if mpi is not None and not mpi.still:
                    item.src_time = rel_s
                    if r.tc_end_short and mpi.tc():          # measured: GetSourceEndFrame 2 short on DF-TC media
                        item.true_end = item.src_end - off
                        item.src_end -= r.tc_end_short
                timeline.tracks[kind][index - 1].append(item)
        return timeline

    def AppendToTimeline(self, infos):
        r = self.resolve
        if "append" in r.fail_import:
            return []
        timeline = self.project.current_timeline
        out = []
        for info in infos:
            mpi = info["mediaPoolItem"]
            kind = "audio" if info.get("mediaType") == 2 else "video"
            index = info.get("trackIndex", 1)
            timeline.ensure(kind, index)
            s, e = float(info["startFrame"]), math.floor(float(info["endFrame"]) + 1e-9)   # endFrame floored
            rate = mpi.fps if mpi.fps else float(timeline.rate)
            tl_rate = float(timeline.rate)
            n = math.floor((e - s) / rate * tl_rate + 1e-6) if mpi.fps else round(e - s)
            start = round(info["recordFrame"])
            off = mpi.tc() if r.report_with_tc else 0
            item = FakeItem(timeline, kind, index, name=mpi.GetName(), mpi=mpi, start=start, end=start + n,
                            src_start=(math.floor(s + 1e-9) if mpi.fps else 0) + off,
                            src_end=(math.floor(s + n * rate / tl_rate + 1e-6) if mpi.fps else n) + off)
            item.src_len = e - s
            timeline.tracks[kind][index - 1].append(item)
            out.append(item)
        return out


class FakeProject:
    def __init__(self, resolve: "FakeResolve", name: str):
        self.resolve, self.name = resolve, name
        self.settings = {"timelineFrameRate": "24", "timelineDropFrameTimecode": "0",
                         "timelineResolutionWidth": "3840", "timelineResolutionHeight": "2160",
                         "timelinePlaybackFrameRate": "24"}
        self.pool = FakeMediaPool(self)
        self.timelines: list[FakeTimeline] = []
        self.current_timeline: Optional[FakeTimeline] = None
        self.saved = 0
        self.setting_log: list[tuple[str, str]] = []

    def GetName(self):
        return self.name

    def GetMediaPool(self):
        return self.pool

    def GetSetting(self, key=None):
        return dict(self.settings) if key is None else self.settings.get(key, "")

    def SetSetting(self, key, value):
        if self.resolve.locked_settings and key in self.resolve.locked_settings:
            return False
        if key == "timelinePlaybackFrameRate":
            return False                                   # read-only in 21.1
        self.settings[key] = str(value)
        if key == "timelineFrameRate":
            self.settings["timelinePlaybackFrameRate"] = str(value)
        self.setting_log.append((key, str(value)))
        return True

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1]

    def GetCurrentTimeline(self):
        return self.current_timeline

    def SetCurrentTimeline(self, tl):
        self.current_timeline = tl
        return True

    def IsRenderingInProgress(self):
        return self.resolve.rendering

    def _new_timeline(self, name):
        if any(t.name == name for t in self.timelines):
            return None
        tl = FakeTimeline(self, name, start_frame=self.resolve.timeline_start)
        self.timelines.append(tl)
        self.current_timeline = tl
        return tl


class FakeProjectManager:
    def __init__(self, resolve: "FakeResolve", names):
        self.resolve = resolve
        self.projects = {n: FakeProject(resolve, n) for n in names}
        self.current = None
        self.created: list[str] = []

    def GetProjectListInCurrentFolder(self):
        return list(self.projects)

    def GetCurrentFolder(self):
        return ""

    def GetCurrentProject(self):
        return self.current

    def CreateProject(self, name, media_location=None):
        if name in self.projects or name in self.resolve.create_refuse:
            return None
        p = FakeProject(self.resolve, name)
        self.projects[name] = p
        self.current = p
        self.created.append(name)
        return p

    def SaveProject(self):
        if self.resolve.save_fails:
            return False
        self.current.saved += 1
        return True

    def LoadProject(self, *a, **k):
        raise Forbidden("LoadProject must never be called")

    def DeleteProject(self, *a, **k):
        raise Forbidden("DeleteProject must never be called")

    def CloseProject(self, *a, **k):
        raise Forbidden("CloseProject must never be called")

    def ArchiveProject(self, *a, **k):
        raise Forbidden("ArchiveProject must never be called")


class FakeResolve:
    """`media` = {original path: {"fps": float|None, "frames": int, "start_tc": str|None}}."""

    def __init__(self, projects=(), media=None, *, timeline_start: int = 108000):
        self.media = dict(media or {})
        self.unsupported: set[str] = set()
        self.drop_first: dict[str, int] = {}
        self.invalid_checks: dict[str, int] = {}
        self.fail_import: set[str] = set()
        self.otio_absolute_tc = False
        self.report_with_tc = False
        self.ceil_end = False
        self.otio_grid_floor = False
        self.refuse_transitions = False
        self.drop_transitions = False
        self.untagged = False
        self.nfd_paths = False
        self.relink_tc = False
        self.relink_short = False
        self.tc_end_short = 0
        self.snap_fps = False
        self.sequence_paths: set[str] = set()                # imported items named after the pool clip (no [edit_id] tag)
        self.save_fails = False
        self.fps_locked = False
        self.honour_track_enable = True
        self.proxy_fail: set[str] = set()
        self.locked_settings: set[str] = set()
        self.create_refuse: set[str] = set()
        self.rendering = False
        self.timeline_start = timeline_start
        self.timeline_imports: list = []
        self.pm = FakeProjectManager(self, projects)

    def GetProductName(self):
        return "DaVinci Resolve Studio"

    def GetVersionString(self):
        return "21.1.1.10"

    def GetProjectManager(self):
        return self.pm

    def Quit(self):
        raise Forbidden("Quit must never be called")


# --- sanity of the fake itself --------------------------------------------------------------------------------
def test_fake_forbids_destructive_calls():
    import pytest
    r = FakeResolve(["Existing"])
    for name in ("LoadProject", "DeleteProject", "CloseProject"):
        with pytest.raises(Forbidden):
            getattr(r.GetProjectManager(), name)("Existing")
    with pytest.raises(Forbidden):
        r.Quit()


def test_fake_drop_frame_timecode():
    assert tc_frames("00:01:00;02", 29.97) == 1800
    assert tc_frames("00:10:00;00", 29.97) == 17982
    assert tc_frames("01:00:00:00", 30.0) == 108000
