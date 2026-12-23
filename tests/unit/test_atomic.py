import subprocess
import sys

import pytest

from travelstudio.core.atomic import atomic_output, cleanup_partials, exclusive_lock


def test_success_renames(tmp_path):
    final = tmp_path / "out" / "a.mp4"
    with atomic_output(final) as tmp:
        assert tmp.name == "a.partial.mp4"
        tmp.write_bytes(b"x")
    assert final.read_bytes() == b"x" and not tmp.exists()


def test_failure_leaves_nothing(tmp_path):
    final = tmp_path / "a.mp4"
    with pytest.raises(RuntimeError):
        with atomic_output(final) as tmp:
            tmp.write_bytes(b"half")
            raise RuntimeError("crash")
    assert not final.exists() and not tmp.exists()


def test_missing_tmp_is_error(tmp_path):
    with pytest.raises(RuntimeError, match="was not written"):
        with atomic_output(tmp_path / "a.mp4"):
            pass


def test_cleanup_partials(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "a.partial.mp4").write_bytes(b"1")
    (tmp_path / "x" / "keep.mp4").write_bytes(b"1")
    (tmp_path / "x" / "keep.partials.json").write_bytes(b"1")
    assert cleanup_partials(tmp_path) == 1
    assert (tmp_path / "x" / "keep.partials.json").exists()
    assert (tmp_path / "x" / "keep.mp4").exists()


_TRY = ("import fcntl,sys\nfd=open(sys.argv[1],'a+')\n"
        "try:\n fcntl.flock(fd.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError:\n sys.exit(1)\n")


def _try_lock(path) -> int:
    return subprocess.run([sys.executable, "-c", _TRY, str(path)]).returncode


def test_exclusive_lock(tmp_path):
    lock = tmp_path / "catalog" / ".lock"
    with exclusive_lock(lock):
        assert _try_lock(lock) == 1
        with pytest.raises(RuntimeError, match="one process per project"):
            with exclusive_lock(lock):
                pass
    assert _try_lock(lock) == 0
    with exclusive_lock(lock):
        pass
