"""Full PHL games as NumPy arrays. Needs numpy and the packs you want to read.

    from research.replays import games, load
    for g in map(load, games("train")):
        g.puck[:, :3]                 # metres, 30 Hz

Only full-strength play is kept. The first read of a game takes a few seconds
and leaves a small copy in local/arrays. G113 to G120 are closed for new work, load() warns.
"""

import os
import time
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from phl_brains.challenge.archive import DEFAULT, blocks, catalog

ARRAYS = Path("local/arrays")
RAW = ("ice", "skaters", "shift", "offset", "period", "start", "hand", "last")
CLOSED = frozenset(f"G{n}" for n in range(113, 121))      # kept for the last test of our shooters


@dataclass(frozen=True)
class Game:
    """N ticks in K unbroken stretches. Slots 0-4 attack +z. Slots 4 and 9 keep goal."""
    id: str
    build: str
    puck: np.ndarray    # N,6      x y z and velocity
    body: np.ndarray    # N,10,13  x z vx vz fx fz stamina, then blade x y z and velocity
    flag: np.ndarray    # N,10,7   sprint pivot brake fallen strafe drive roll
    touch: np.ndarray   # N,10,2   stick touch began, stick touch ended
    shift: np.ndarray   # N
    offset: np.ndarray  # N        ticks since the shift began
    period: np.ndarray  # N
    start: np.ndarray   # K+1      stretch k is start[k]:start[k+1]
    hand: np.ndarray    # K,10     -1 or 1, the side of the stick
    last: np.ndarray    # K        true if the stretch ends with its shift

    def stretches(self):
        return [slice(a, b) for a, b in zip(self.start, self.start[1:])]


def games(split="train"):
    """Game IDs in a split. Ask for "test" only to score something already frozen."""
    return [g["id"] for p in catalog()["packs"] if p["split"] == split for g in p["games"]]


def read(name, folder=DEFAULT):
    pack = next((p["pack"] for p in catalog()["packs"] if name in [g["id"] for g in p["games"]]), None)
    if pack is None:
        raise ValueError(f"No game {name}. Games run from G001 to G150.")
    ice, skaters, clock, start, hand, stretch, ends = [], [], [], [0], [], [], {}
    key = after = build = None
    n = 0
    for b in blocks(pack, folder, game=name):
        stop = b.offset + len(b.packed)
        build, ends[b.shift] = b.build, stop
        now = (b.shift, b.period, b.roster) if b.five_on_five else None
        if now is None:
            key = None
            continue
        if now != key or b.offset != after:
            if n:
                start.append(n)
            hand.append([r[1] for r in b.roster])
            stretch.append([b.shift, stop])
        key, after, stretch[-1][1] = now, stop, stop
        ice.append(np.array([f[0] for f in b.packed], "i4"))
        skaters.append(np.array([f[1:] for f in b.packed], "i4"))
        clock.append(np.stack(np.broadcast_arrays(b.shift, np.arange(b.offset, stop), b.period), 1))
        n += len(b.packed)
    clock = np.concatenate(clock)
    return dict(build=build, ice=np.concatenate(ice), skaters=np.concatenate(skaters),
                shift=clock[:, 0], offset=clock[:, 1], period=clock[:, 2],
                start=np.array([*start, n]), hand=np.array(hand, "i4"),
                last=np.array([ends[s] == e for s, e in stretch]))


def load(name, folder=DEFAULT):
    if name in CLOSED:
        warnings.warn(f"{name} is closed for new work, like all of G113 to G120. Read it to repeat an old page, not to teach or to choose.", stacklevel=2)
    path, raw = ARRAYS / f"{name}.npz", None
    if path.exists():
        try:
            with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
                raw = {k: z[k] for k in (*RAW, "build")}
            raw["skaters"] = np.cumsum(raw["skaters"], -1).transpose(2, 0, 1)
        except (BadZipFile, EOFError, KeyError, ValueError, zlib.error):
            raw = None
        if raw is None:                         # a power cut has damaged the small copy, so it is made again
            path.unlink(missing_ok=True)
    if raw is None:
        raw = read(name, folder)
        ARRAYS.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.npz")
        # Steps from tick to tick pack into half the space.
        steps = np.diff(raw["skaters"], axis=0, prepend=0).transpose(1, 2, 0)
        np.savez_compressed(part, **{**raw, "skaters": steps})
        for k in range(40):                     # Windows may hold a new file for a moment
            try:
                part.replace(path)
                break
            except PermissionError:
                if k == 39:
                    raise
                time.sleep(.25)
    a = np.ascontiguousarray(raw["skaters"])
    return Game(name, str(raw["build"]), (raw["ice"] / 1000).astype("f4"),
                (a[..., :13] / 1000).astype("f4"), a[..., 16:23], a[..., 23:25],
                *(raw[k] for k in RAW[2:]))
