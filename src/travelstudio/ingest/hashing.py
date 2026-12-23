import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:          # read-only; originals are never opened for writing
        while block := fh.read(chunk):
            h.update(block)
    return "sha256:" + h.hexdigest()
