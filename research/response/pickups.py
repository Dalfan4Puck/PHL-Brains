"""Who first controlled a loose puck and for how long? Uses the CTU custody referee."""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import score


def opening(owner, seat, limit=200):
    """Describe the first custody run. Do not skip a rebound or a very short touch."""
    indices = np.flatnonzero(owner >= 0)
    if not len(indices) or indices[0] >= limit:
        return ("loose", None, 0)
    j = int(indices[0])
    k = int(owner[j])
    first_drop = int(np.flatnonzero(np.r_[owner[j:] != k, True])[0])
    return ("ours" if k == seat else "theirs", j, first_drop)


def read(d):
    meta = json.loads((d / "score.json").read_text(encoding="utf8"))
    if meta["controlled"] not in ([0], [5]):
        raise ValueError("Expected one focal player")
    seat = meta["controlled"][0]
    with np.load(d / "tape.npz", allow_pickle=False) as z:
        ticks = z["ticks"]
        poses = [SimpleNamespace(b=b, f=f) for b, f in zip(z["b"], z["f"], strict=True)]
    body, events = score.samples(poses, ticks)
    owner = score.custody(ticks[:, 4:10], body, events)
    return meta["start"], opening(owner, seat), meta["teams"][seat // 5]["movingTicks"]


def report(root):
    from .__main__ import loose

    paths = [d for d in root.iterdir() if (d / "score.json").is_file()]
    results = [read(d) for d in paths]
    if len(paths) != len(loose()) or {r[0] for r in results} != {o.id for o in loose()}:
        raise ValueError("Use a complete --loose series.")
    for key, (winner, j, held), moving in sorted(results):
        print(key, winner, j if j is not None else "-", held, moving)
    print("First in 2 s", {w: sum(q[0] == w for _, q, _ in results) for w in ("ours", "theirs", "loose")})
    print(
        "Ours followed by 0.50 s uninterrupted control",
        sum(q[0] == "ours" and q[2] >= 50 for _, q, _ in results),
    )
    print("Moving seconds", sum(move for _, _, move in results) / 100)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
