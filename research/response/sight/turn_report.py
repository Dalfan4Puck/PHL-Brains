"""Pair every completed CTU start by colour, coordinates, role, seed, duration and style."""

import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import score

from ..compare import metrics, paired, total


def after(d):
    row = json.loads((d / "score.json").read_bytes())
    i = int(row["controlled"][0])
    with np.load(d / "tape.npz", allow_pickle=False) as z:
        frames = [SimpleNamespace(b=b, f=f) for b, f in zip(z["b"], z["f"], strict=True)]
        t = z["ticks"]
    states, h = score.samples(frames, t)
    held = score.custody(t[:, 4:10], states, h) == i
    contact = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    hits = np.flatnonzero(contact & held)
    forward = np.hypot(states[:, i, 11], states[:, i, 13]) >= 4.0
    k = int(hits[0]) if len(hits) else len(held)
    turn = slice(k, k + 100)
    return dict(
        touches=int(len(hits) > 0),
        firstSecondMoving=int((held & forward)[turn].sum()),
        available=int(held[turn].size),
        backhandTicks=row["teams"][i // 5]["backhandTicks"],
    )


def read(root, focus_only=False):
    runs = {}
    sides = ["focus"] if focus_only else ["focus", "other"]
    if focus_only and (root / "other").exists():
        raise ValueError("Use --focus-only for the single-seat extended series")
    for side in sides:
        for d in sorted((root / side).iterdir()):
            if not d.is_dir():
                continue
            if not (d / "response.json").is_file():
                raise ValueError(f"Incomplete run {d}")
            key, meta, stats = metrics(d)
            if (side, key) in runs:
                raise ValueError(f"Duplicate start {key}")
            stats.update(after(d))
            runs[side, key] = meta, stats
    if not runs:
        raise ValueError("No matching runs")
    if focus_only:
        return runs
    for side, key in runs:
        if (
            ("focus", key) not in runs
            or ("other", key) not in runs
            or runs["focus", key][0][2] == runs["other", key][0][2]
        ):
            raise ValueError(f"Play both seats of {key}")
    return runs


def summary(root, focus_only=False):
    a = read(root, focus_only)
    s = total(a)
    main = "touches heldFromHitShift firstSecondMoving available moving control their over1 over2 sweeps faceChanges backhandTicks jumps shots targets gf ga".split()
    return a, dict(shifts=len(a), **{k: int(s[k]) for k in main})


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("baseline", type=Path)
    args.add_argument("candidate", type=Path)
    args.add_argument("--focus-only", action="store_true", help="For the extended series")
    a = args.parse_args()
    left, l = summary(a.baseline, a.focus_only)
    right, r = summary(a.candidate, a.focus_only)
    diff = paired(left, right)
    print(
        json.dumps(
            dict(
                baseline=l,
                candidate=r,
                changeMovingTicks={f"{s}/{k}": int(v) for (s, k), v in diff.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
