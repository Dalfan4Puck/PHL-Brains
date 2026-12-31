"""Draw fresh loose-puck openings from public replay arrays outside the new wrist's G001–040."""

from pathlib import Path
import argparse
import numpy as np
from research.brain import starts, openings
from research import replays

FRESH = Path("local/mentor/fresh.npz")
MIX = {"loose front": 3, "loose open": 8, "loose boards": 5, "loose corner": 5, "loose behind": 3}


def games(path=FRESH):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if len(d["game"]) != 24 or not np.isin(d["game"], list(range(41, 49))).all():
        raise ValueError("Wrong games")
    result = sorted([openings.built(d, k) for k in range(24)], key=lambda x: x.id)
    if len({p.id for p in result}) != 24:
        raise ValueError("Duplicate opening")
    return result


def draw(folder, arrays, dest):
    if dest.exists() or folder.exists():
        raise FileExistsError("Use fresh outputs")
    numbers = list(range(41, 49))
    if not all((arrays / f"G{n:03d}.npz").is_file() for n in numbers):
        raise ValueError("Need replay arrays G041–048")
    replays.ARRAYS = arrays
    starts.build(folder, games=numbers, quiet=True)
    openings_ = openings.choose(folder, split="learn", games=numbers, mix=MIX, seed=31042, lines=["1v1"])
    d = {k: np.stack([row[k] for row in openings_]) for k in openings_[0]}
    with dest.open("xb") as f:
        np.savez_compressed(f, **d)
    for i, g in enumerate(games(dest)):
        print(i, g.id, g.kind, g.focus, g.digest()[:12])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("--out", type=Path, default=FRESH)
    p.add_argument("--index", type=Path, default=Path("local/mentor/starts41"))
    a = p.parse_args()
    draw(a.index, a.arrays, a.out)
