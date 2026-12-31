"""Make a training pool for opposed retrieval with local CTU replays."""

import argparse
from pathlib import Path
import numpy as np
from research.brain import starts, openings
from research import replays

MIX = {
    "loose front": 90,
    "loose corner": 118,
    "loose boards": 190,
    "loose behind": 70,
    "loose open": 312,
    "carry": 80,
    "rush": 100,
}


def make(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    folder = dest / "moments"
    if (dest / "pool.npz").exists():
        raise ValueError("Use a new location")
    games = list(range(1, 41))
    if not all((source / f"G{i:03d}.npz").is_file() for i in games):
        raise ValueError("G001 to G040 required")
    replays.ARRAYS = source
    if not folder.exists():
        starts.build(folder, games=games, quiet=True)
    rows = openings.choose(folder, split="learn", games=games, mix=MIX, seed=95113, lines=["1v1"])
    np.random.default_rng(5228).shuffle(rows)
    d = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    print(
        "starts",
        len(rows),
        "groups",
        np.unique(d["kind"], return_counts=True),
        "validation",
        sum(d["game"] % 8 == 0),
    )
    with (dest / "pool.npz").open("xb") as f:
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    make(a.source, a.dest)
