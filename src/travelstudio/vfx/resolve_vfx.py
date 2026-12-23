"""DaVinci Resolve adapter for VFX (E1 T11), built on `travelstudio.interchange.resolve` (connect, render_busy,
set_setting). Every Resolve object is passed in, so unit tests run on fakes.

Safety rules (stricter than the reference scripts; see the deviations note in the report / docs):
- Protected projects (`protect.resolve_project_protected`) are never loaded, saved, modified or deleted.
- `open_isolated` only opens projects in the adapter namespace (`VFX_` prefix); `build_timeline`/`configure_isolated`/
  `render_range` only touch such projects (`render_range` also verify_drp's own temp project: a name matching
  `<stem>_verify_<YYYYmmddTHHMMSS>` that this call imported; a user project that merely looks like one is refused).
- `DeleteProject` is called ONLY on a `<stem>_verify_<stamp>` project this call imported itself; a pre-existing
  project of that name is refused, never deleted. Timelines are renamed (`<name> superseded <stamp>`), never deleted.
- Every output path goes through `workspace.safe_output` (protected refused, existing moved aside).

Lessons encoded:
- `AppendToTimeline` endFrame is EXCLUSIVE: `Segment.src_out_excl` is passed as is, the plan is checked for
  contiguity before anything is touched, and the read-back is asserted contiguous (no gaps/overlaps, total = sum).
- Resolve serves a cached clip when a file is replaced at the same path: `reimport=True` deletes and re-imports the
  matching pool items, but only in a project with NO other timeline (deleting media strips it from other timelines).
- `GetClipList()` includes Timeline items: they are excluded from pool lookups and media-link checks.
- Verify by measurement: rendered frames are counted (`mediaqa.probe`), picture by PSNR, sound by max abs diff.
"""
from __future__ import annotations

import re
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from travelstudio.vfx import mediaqa, protect
from travelstudio.vfx.workspace import safe_output

ISOLATED_PREFIX = "VFX_"
VERIFY_TAG = "_verify_"
VERIFY_RE = re.compile(r"^.+_verify_\d{8}T\d{6}$")           # exactly `<stem>_verify_<YYYYmmddTHHMMSS>`
MAX_AUDIO_TRACKS = 64
FALLBACK_PROJECT = "VFX_scratch"
RENDER_FORMAT = ("mov", "ProRes422HQ")
AUDIO = {"AudioCodec": "lpcm", "AudioBitDepth": 24, "AudioSampleRate": 48000}


class ResolveError(RuntimeError):
    pass


@dataclass(frozen=True)
class Segment:
    path: Path
    src_in: int
    src_out_excl: int           # EXCLUSIVE, exactly what AppendToTimeline's endFrame means
    rec: int                    # record frame relative to the timeline start

    @property
    def frames(self) -> int:
        return self.src_out_excl - self.src_in


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def _nfc(s) -> str:
    return unicodedata.normalize("NFC", str(s or ""))


def _busy_default() -> Optional[str]:
    from travelstudio.interchange.resolve import render_busy   # lazy: heavy import
    return render_busy()


def _set_setting(obj, key: str, value: str) -> bool:
    from travelstudio.interchange.resolve import set_setting
    return set_setting(obj, key, value)


# --- guards ------------------------------------------------------------------------------------------------------
def _refuse_protected(name: str) -> None:
    if protect.resolve_project_protected(name):
        raise PermissionError(f"Resolve project {name!r} is protected")


def _is_own_verify(name: str, imported) -> bool:
    """A `<stem>_verify_<stamp>` project that THIS adapter imported in the current call (never a user lookalike)."""
    return bool(imported) and name in imported and VERIFY_RE.fullmatch(name) is not None


def _require_isolated(project, imported: frozenset = frozenset()) -> str:
    name = project.GetName()
    _refuse_protected(name)
    if not (name.startswith(ISOLATED_PREFIX) or _is_own_verify(name, imported)):
        raise PermissionError(f"{name!r} is not an isolated VFX project ({ISOLATED_PREFIX}*, or a {VERIFY_TAG} "
                              f"project imported by this call)")
    return name


def open_isolated(pm, name: str):
    """Create (or load) the isolated project `name`. Never saves, modifies or deletes another project."""
    _refuse_protected(name)
    if not name.startswith(ISOLATED_PREFIX):
        raise PermissionError(f"isolated projects are named {ISOLATED_PREFIX}*: {name!r}")
    cur = pm.GetCurrentProject()
    if cur is not None and cur.GetName() == name:
        return cur
    names = list(pm.GetProjectListInCurrentFolder() or [])
    p = pm.LoadProject(name) if name in names else pm.CreateProject(name)
    if p is None or p.GetName() != name:
        raise ResolveError(f"could not open isolated project {name!r}")
    cur = pm.GetCurrentProject()
    if cur is None or cur.GetName() != name:
        raise ResolveError(f"{name!r} is not the open project after opening it")
    return p


def delete_isolated(pm, name: str, switch_to: Optional[str] = None) -> bool:
    """Delete the isolated project `name` (VFX_* only, never protected). Resolve cannot delete the open project, so
    when it is open we first switch to `switch_to` (only if unprotected) or the VFX scratch project. Never saves."""
    _refuse_protected(name)
    if not name.startswith(ISOLATED_PREFIX) or name == ISOLATED_PREFIX:
        raise PermissionError(f"only isolated {ISOLATED_PREFIX}* projects can be deleted: {name!r}")
    if name == FALLBACK_PROJECT:
        raise PermissionError(f"{FALLBACK_PROJECT!r} is the adapter's scratch project; not deleted")
    cur = pm.GetCurrentProject()
    if cur is not None and cur.GetName() == name:
        _restore(pm, switch_to, name)
    return bool(pm.DeleteProject(name))


def configure_isolated(project, width: int, height: int, fps: str = "29.97") -> dict:
    """Timeline format of an isolated project, set before any media is imported; verified by read-back."""
    _require_isolated(project)
    want = {"timelineResolutionWidth": str(width), "timelineResolutionHeight": str(height), "timelineFrameRate": fps}
    got = {}
    for k, v in want.items():
        _set_setting(project, k, v)
        got[k] = project.GetSetting(k)
    bad = {k: got[k] for k in want if str(got[k]) != want[k] and not (k == "timelineFrameRate"
                                                                     and _close(got[k], want[k]))}
    if bad:
        raise ResolveError(f"project settings did not stick: {bad}")
    return got


def _close(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-3
    except (TypeError, ValueError):
        return False


# --- pool / timelines --------------------------------------------------------------------------------------------
def _all_clips(folder) -> list:
    out = list(folder.GetClipList() or [])
    for sub in folder.GetSubFolderList() or []:
        out += _all_clips(sub)
    return out


def media_clips(pool) -> list:
    """Every pool item except Timeline items (GetClipList lists the timelines too)."""
    return [c for c in _all_clips(pool.GetRootFolder()) if c.GetClipProperty("Type") != "Timeline"]


def _timelines(project) -> list:
    return [project.GetTimelineByIndex(i) for i in range(1, (project.GetTimelineCount() or 0) + 1)]


def find_timeline(project, name: str):
    return next((t for t in _timelines(project) if t is not None and t.GetName() == name), None)


def check_plan(video: Sequence[Segment]) -> int:
    """The planned placement must be contiguous from record frame 0; returns the total length."""
    if not video:
        raise ValueError("no video segments")
    pos = 0
    for s in sorted(video, key=lambda s: s.rec):
        if s.frames <= 0:
            raise ValueError(f"empty/negative segment {s}")
        if s.rec != pos:
            raise ValueError(f"{'gap' if s.rec > pos else 'overlap'} at record frame {pos}: next segment at {s.rec}")
        pos += s.frames
    return pos


def check_contiguous(placed: Sequence[tuple[int, int]], total: int) -> None:
    """placed = [(rec, dur)] read back from the timeline: no gaps/overlaps and the sum is `total`."""
    pos = 0
    for rec, dur in sorted(placed):
        if rec != pos:
            raise ResolveError(f"timeline not contiguous: {'gap' if rec > pos else 'overlap'} at {pos} "
                               f"(item at {rec}); placed {list(placed)}")
        pos += dur
    if pos != total:
        raise ResolveError(f"timeline not contiguous: ends at {pos}, expected {total} (gap at the end)")


def build_timeline(project, name: str, video: list[Segment], audio: list[Path], *, reimport: bool = False) -> dict:
    _require_isolated(project)
    total = check_plan(video)                              # before touching Resolve
    video = sorted(video, key=lambda s: s.rec)
    existing = [t for t in _timelines(project) if t is not None]
    if reimport and existing:
        raise ResolveError(f"reimport refused: the project has other timeline(s) {[t.GetName() for t in existing]}; "
                           f"deleting media would strip it from them. Use a fresh isolated project.")
    superseded = None
    old = find_timeline(project, name)
    if old is not None:
        superseded = f"{name} superseded {_stamp()}"
        if not old.SetName(superseded):
            raise ResolveError(f"could not rename the existing timeline {name!r}")
    pool = project.GetMediaPool()
    wanted = [str(s.path) for s in video] + [str(p) for p in audio]
    by_path = {_nfc(c.GetClipProperty("File Path")): c for c in media_clips(pool)}
    reimported = []
    if reimport:
        stale = [c for p, c in by_path.items() if p in {_nfc(w) for w in wanted}]
        if stale:
            if not pool.DeleteClips(stale):
                raise ResolveError("DeleteClips refused the stale items")
            reimported = [str(c.GetClipProperty("File Path")) for c in stale]
            for c in stale:
                by_path.pop(_nfc(c.GetClipProperty("File Path")), None)
    items = {}
    for p in wanted:
        k = _nfc(p)
        if k not in by_path:
            got = pool.ImportMedia([p]) or []
            if len(got) != 1:
                raise ResolveError(f"ImportMedia({p}) returned {len(got)} items")
            by_path[k] = got[0]
        items[p] = by_path[k]
    tl = pool.CreateEmptyTimeline(name)
    if tl is None:
        raise ResolveError(f"CreateEmptyTimeline({name!r}) failed")
    project.SetCurrentTimeline(tl)
    if len(audio) > MAX_AUDIO_TRACKS:
        raise ValueError(f"{len(audio)} audio tracks requested, max {MAX_AUDIO_TRACKS}")
    for _ in range(MAX_AUDIO_TRACKS):
        have = tl.GetTrackCount("audio")
        if have >= len(audio):
            break
        if not tl.AddTrack("audio", "stereo") or tl.GetTrackCount("audio") <= have:
            raise ResolveError(f"AddTrack('audio') failed at {have} of {len(audio)} tracks")
    else:
        raise ResolveError(f"could not reach {len(audio)} audio tracks")
    st = tl.GetStartFrame()
    for s in video:
        ok = pool.AppendToTimeline([{"mediaPoolItem": items[str(s.path)], "startFrame": s.src_in,
                                     "endFrame": s.src_out_excl, "trackIndex": 1, "recordFrame": st + s.rec,
                                     "mediaType": 1}])
        if not ok:
            raise ResolveError(f"AppendToTimeline refused {s}")
    audio_log = []
    for n, p in enumerate(audio, 1):
        ok = pool.AppendToTimeline([{"mediaPoolItem": items[str(p)], "startFrame": 0, "endFrame": total,
                                     "trackIndex": n, "recordFrame": st, "mediaType": 2}])
        if not ok:
            raise ResolveError(f"AppendToTimeline refused audio {p}")
        audio_log.append({"track": n, "path": str(p)})
    back = tl.GetItemListInTrack("video", 1) or []
    placed = [{"name": it.GetName(), "rec": it.GetStart() - st, "dur": it.GetDuration(),
               "src_in": it.GetSourceStartFrame() if hasattr(it, "GetSourceStartFrame") else None} for it in back]
    if len(placed) != len(video):
        raise ResolveError(f"{len(placed)} items on V1, planned {len(video)}")
    check_contiguous([(p["rec"], p["dur"]) for p in placed], total)
    for p, s in zip(sorted(placed, key=lambda p: p["rec"]), video):
        if (p["rec"], p["dur"]) != (s.rec, s.frames):
            raise ResolveError(f"placed {p} != planned rec {s.rec} dur {s.frames}")
    return {"timeline": name, "total": total, "placed": placed, "audio": audio_log, "reimported": reimported,
            "superseded_timeline": superseded}


# --- render / export ---------------------------------------------------------------------------------------------
def _timeline_frames(tl) -> int:
    st = tl.GetStartFrame()
    ends = [it.GetStart() + it.GetDuration() for i in range(1, tl.GetTrackCount("video") + 1)
            for it in (tl.GetItemListInTrack("video", i) or [])]
    return max(ends, default=st) - st


def render_range(project, timeline, out_dir: Path, name: str, mark_in: Optional[int] = None,
                 mark_out: Optional[int] = None, *, busy: Optional[Callable] = None, probe: Callable = mediaqa.probe,
                 wait_s: float = 600, poll_s: float = 2.0, sleep: Callable = time.sleep,
                 render_timeout_s: float = 6 * 3600, _imported: frozenset = frozenset()) -> Path:
    """Render `timeline` (or the inclusive record range mark_in..mark_out, relative to its start) as ProRes 422 HQ +
    LPCM 24-bit 48 kHz to `out_dir/<name>.mov`; verify the decoded frame count. Only an isolated project (it gets
    its render jobs replaced); `_imported` is verify_drp's own temp project name."""
    _require_isolated(project, _imported)
    if (mark_in is None) != (mark_out is None):
        raise ValueError("give both mark_in and mark_out, or neither")
    busy = busy or _busy_default
    waited = 0.0
    while True:
        why = busy() or ("Resolve is rendering" if project.IsRenderingInProgress() else None)
        if not why:
            break
        if waited >= wait_s:
            raise ResolveError(f"render busy for {waited:.0f} s: {why}")
        sleep(poll_s)
        waited += poll_s
    out_dir = Path(out_dir)
    out = safe_output(out_dir / f"{name}.mov")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not project.SetCurrentTimeline(timeline):
        raise ResolveError("SetCurrentTimeline failed")
    project.DeleteAllRenderJobs()
    if not project.SetCurrentRenderFormatAndCodec(*RENDER_FORMAT):
        raise ResolveError(f"render format {RENDER_FORMAT} refused")
    st = timeline.GetStartFrame()
    settings = {"TargetDir": str(out_dir.resolve()), "CustomName": name, "ExportVideo": True, "ExportAudio": True,
                **AUDIO}
    if mark_in is None:
        settings["SelectAllFrames"] = True
        expected = _timeline_frames(timeline)
    else:
        if mark_out < mark_in:
            raise ValueError(f"mark_out {mark_out} < mark_in {mark_in}")
        settings.update({"SelectAllFrames": False, "MarkIn": st + int(mark_in), "MarkOut": st + int(mark_out)})
        expected = int(mark_out) - int(mark_in) + 1
    if not project.SetRenderSettings(settings):
        raise ResolveError(f"SetRenderSettings refused {settings}")
    job = project.AddRenderJob()
    if not job:
        raise ResolveError("AddRenderJob failed")
    start = time.time()
    if not project.StartRendering([job]):
        raise ResolveError("StartRendering failed")
    t0 = time.monotonic()
    while project.IsRenderingInProgress():
        if time.monotonic() - t0 > render_timeout_s:
            raise ResolveError("render did not finish in time")
        sleep(poll_s)
    status = project.GetRenderJobStatus(job) or {}
    if status.get("JobStatus") != "Complete":
        raise ResolveError(f"render job status {status}")
    if not out.is_file() or out.stat().st_mtime < int(start):
        raise ResolveError(f"{out} was not written by this render")
    got = probe(out).get("frames")
    if got != expected:
        raise ResolveError(f"{out}: {got} frames decoded, expected {expected}")
    return out


def export_drp(pm, project_name: str, out: Path) -> Path:
    """Export `project_name` to a .drp (existing file moved aside). Saves first only if it is the open ISOLATED
    (`VFX_*`) project; any other project (protected, or a user `_verify_` lookalike) is exported as last saved."""
    out = safe_output(Path(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    cur = pm.GetCurrentProject()
    if cur is not None and cur.GetName() == project_name and not protect.resolve_project_protected(project_name) \
            and project_name.startswith(ISOLATED_PREFIX):
        if not pm.SaveProject():
            raise ResolveError(f"SaveProject failed for {project_name!r}")
    if not pm.ExportProject(project_name, str(out), True) or not out.is_file():
        raise ResolveError(f"ExportProject({project_name!r}) did not write {out}")
    return out


# --- verify ------------------------------------------------------------------------------------------------------
def _read_video(path: Path, first: Optional[int] = None, count: Optional[int] = None):
    """Lazy uint16 frame stream (mediaqa.iter_rgb48): float64 whole-clip decoding needed ~50 MB per 1080x1920 frame."""
    return mediaqa.iter_rgb48(path, first=first, count=count)


def _read_audio(path: Path, ss: Optional[float] = None, t: Optional[float] = None) -> np.ndarray:
    cmd = [mediaqa.FFMPEG, "-nostdin", "-v", "error"] + (["-ss", f"{ss:.6f}"] if ss is not None else []) + \
          ["-i", str(path)] + (["-t", f"{t:.6f}"] if t else []) + ["-vn", "-ac", "2", "-ar", "48000", "-f", "f32le",
                                                                     "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True, timeout=mediaqa.TIMEOUT_S).stdout,
                         np.float32)


def _delete_verify_project(pm, name: str, created: set) -> bool:
    if not _is_own_verify(name, created):
        raise PermissionError(f"refusing to delete {name!r}: only {VERIFY_TAG} projects this adapter imported")
    _refuse_protected(name)
    return bool(pm.DeleteProject(name))


def _restore(pm, prev_name: Optional[str], temp: str) -> Optional[str]:
    if prev_name and prev_name != temp and not protect.resolve_project_protected(prev_name):
        p = pm.LoadProject(prev_name)
        if p is not None and p.GetName() == prev_name:
            return prev_name
    # a protected previous project is never loaded: switch to the adapter's scratch project instead
    return open_isolated(pm, FALLBACK_PROJECT).GetName()


def verify_drp(pm, drp: Path, timeline: str, reference: Path, section: Optional[tuple[int, int]] = None, *,
               out_dir: Path, busy: Optional[Callable] = None, probe: Callable = mediaqa.probe,
               read_video: Callable = _read_video, read_audio: Callable = _read_audio, stamp: Optional[str] = None,
               min_psnr: float = 60.0, max_abs_diff: float = 1e-3, allowed_offline: Sequence[str] = (),
               audio_unchecked: Optional[str] = None) -> dict:
    """Import the DELIVERED .drp as `<stem>_verify_<stamp>`, check media links (Timeline items skipped), render the
    section (inclusive record frames) and compare picture (PSNR) and sound (max abs diff) to `reference` (a render
    of the whole timeline); then load back the previous project and delete ONLY the temp project.
    `allowed_offline`: pool clip names that may be offline (e.g. rejected versions removed after delivery; they must
    still be named). `audio_unchecked`: the REASON sound is not compared (e.g. the reference master was
    loudness-processed outside Resolve); it is recorded in the result, never silent."""
    drp = Path(drp)
    if not drp.is_file():
        raise FileNotFoundError(drp)
    temp = f"{drp.stem}{VERIFY_TAG}{stamp or _stamp()}"
    if not VERIFY_RE.fullmatch(temp):
        raise ValueError(f"temp project name {temp!r} is not <stem>{VERIFY_TAG}<YYYYmmddTHHMMSS>")
    _refuse_protected(temp)
    if temp in list(pm.GetProjectListInCurrentFolder() or []):
        raise ResolveError(f"a project named {temp!r} already exists; refusing (it would be deleted afterwards)")
    cur = pm.GetCurrentProject()
    prev_name = cur.GetName() if cur is not None else None
    if not pm.ImportProject(str(drp), temp):
        raise ResolveError(f"ImportProject({drp}) failed")
    created = {temp}
    res: dict = {"project": temp}
    try:
        proj = pm.LoadProject(temp)
        if proj is None or proj.GetName() != temp:
            raise ResolveError(f"could not open the imported project {temp!r}")
        clips = media_clips(proj.GetMediaPool())
        offline = [c.GetName() for c in clips if not Path(str(c.GetClipProperty("File Path") or "")).is_file()
                   or not c.GetClipProperty("File Path")]
        res.update(clips=len(clips), offline=offline)
        tl = find_timeline(proj, timeline)
        if tl is None:
            raise ResolveError(f"timeline {timeline!r} not found in the imported project")
        mi, mo = (section if section is not None else (None, None))
        out = render_range(proj, tl, out_dir, f"{temp}_section", mi, mo, busy=busy, probe=probe,
                           _imported=frozenset(created))
        a = read_video(out)
        b = read_video(reference, first=mi, count=(mo - mi + 1)) if section is not None else read_video(reference)
        from itertools import zip_longest
        na = nb = 0
        ps = []
        for fa, fb in zip_longest(a, b):                  # streamed: one frame pair in memory at a time
            na += fa is not None
            nb += fb is not None
            if fa is not None and fb is not None:
                ps.append(mediaqa.psnr(fa, fb))
        fps = Fraction(str(probe(reference).get("fps") or "30000/1001"))
        if section is not None:
            x = read_audio(out)
            y = read_audio(reference, ss=float(mi / fps), t=float((mo - mi + 1) / fps))
        else:
            x, y = read_audio(out), read_audio(reference)
        if audio_unchecked:
            err = None
        else:
            m = min(len(x), len(y))
            err = float(np.abs(x[:m] - y[:m]).max()) if m else None
        res.update(frames=[na, nb], min_psnr=round(min(ps), 2) if ps else None, max_abs_diff=err,
                   render=str(out))
    finally:
        try:
            res["restored"] = _restore(pm, prev_name, temp)
        except Exception as exc:                          # still try to delete the temp project
            res["restored"], res["restore_error"] = None, f"{type(exc).__name__}: {exc}"
        res["deleted"] = _delete_verify_project(pm, temp, created)
    res["offline_allowed"] = [o for o in res.get("offline") or [] if o in set(allowed_offline)]
    res["audio_unchecked"] = audio_unchecked
    sound_ok = bool(audio_unchecked) or (res["max_abs_diff"] is not None and res["max_abs_diff"] < max_abs_diff)
    res["ok"] = bool(res["deleted"] and not set(res["offline"]) - set(allowed_offline) and res["clips"] > 0
                     and res["frames"][0] == res["frames"][1] > 0
                     and res["min_psnr"] is not None and res["min_psnr"] >= min_psnr and sound_ok)
    return res
