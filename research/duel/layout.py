"""Share the large read-only array of practice poses between simulator workers."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from . import pool


def shared(poses, folder):
    """One immutable .npy per distinct bank. Never trust an old file by name."""
    array = np.ascontiguousarray(poses)
    if array.dtype != np.dtype("i4") or array.ndim != 4 or array.shape[2] != 10:
        raise ValueError("Bad practice bank")
    key = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    folder.mkdir(exist_ok=True, parents=True)
    final = folder / (key + ".npy")
    if not final.is_file():
        # Publish whole arrays only. Windows rename refuses to replace an
        # existing file. A POSIX link has the same no-overwrite property.
        temporary = None
        try:
            with NamedTemporaryFile(mode="wb", dir=folder, suffix=".partial", delete=False) as f:
                temporary = Path(f.name)
                np.save(f, array, allow_pickle=False)
            try:
                if os.name == "nt":
                    os.rename(temporary, final)
                else:
                    os.link(temporary, final)
            except FileExistsError:
                pass
            except OSError:
                # Some network volumes do not support hard links.
                return array
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    cached = np.load(final, allow_pickle=False, mmap_mode="r")
    if cached.dtype != array.dtype or cached.shape != array.shape or not np.array_equal(cached, array):
        raise ValueError("Practice poses changed")
    return cached


def games(files, folder):
    loaded = {}
    for file in files:
        path = Path(file).resolve()
        if path not in loaded:
            d = pool.load(path, "learn")
            d["people"] = shared(d["people"], folder)
            loaded[path] = d
        yield loaded[path]


def frame(d, j, flip):
    """Rotate just this start. Never keep a second copy of the whole bank."""
    if not flip:
        return d, j
    return pool.opposite({k: v[j : j + 1] for k, v in d.items()}, slice(None)), 0
