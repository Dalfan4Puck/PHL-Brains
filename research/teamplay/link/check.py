"""Which teammate took the pass? Compare the network with two geometry baselines."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research.teamplay.lessons import VALIDATE

from . import options

LEADS = (0, 3, 6, 10, 15, 20, 23)


def grade(x, y, weights):
    """One row per passing window. Keep the lead time to avoid recounting a play."""
    if x.shape != (len(y), 152) or y.shape != (len(x), 14) or not np.isfinite(y).all():
        raise ValueError("Unexpected evaluation windows")
    if not np.array_equal(y[:, 9:12].sum(1), y[:, 3]):
        raise ValueError("Missing or extra passing label")
    take = y[:, 3] == 1
    passing = x[take]
    truth = y[take, 9:12].argmax(1)
    mates = passing[:, 44:80].reshape(-1, 3, 12)
    active = mates[:, :, 2] < 110
    if not active[np.arange(len(truth)), truth].all():
        raise ValueError("Missing receiver")
    nearest = np.argmin(mates[:, :, 2], 1)
    net = np.linalg.norm(passing[:, None, 30:32] - mates[:, :, :2], axis=2)
    closest = np.argmin(np.where(active, net, np.inf), 1)
    rank = options.prob(weights, passing)[:, 11:]
    guess = np.where(active, rank, -1).argmax(1)
    return np.column_stack([y[take, 12], guess == truth, nearest == truth, closest == truth]).astype(int)


def evaluate(folder, weights=None):
    w = options.load(weights)
    games = []
    total = 0
    for g in VALIDATE:
        with np.load(Path(folder) / f"G{g:03d}.npz", allow_pickle=False) as d:
            x, y = d["obs"], d["y"]
        total += len(x)
        games.append(grade(x, y, w))
    records = np.concatenate(games)
    results = []
    for lead in LEADS:
        at = records[records[:, 0] == lead]
        right, near, high = map(int, at[:, 1:].sum(0))
        results.append(dict(lead=lead, n=len(at), link=right, nearest=near, closest_to_goal=high))
    return dict(observations=total, games=list(VALIDATE), results=results)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("examples", type=Path)
    p.add_argument("--weights", type=Path, help="Use a local parameter file")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    doc = evaluate(a.examples, a.weights)
    if a.json:
        print(json.dumps(doc))
        return
    print(f"{doc['observations']:,} observations in {len(doc['games'])} development games")
    print("Correct receiver by lead in 30 Hz frames. Compare within a row.")
    print("frames    passes     Link    nearest    closest to goal")
    for r in doc["results"]:
        print("{lead:6d}    {n:6d}    {link:5d}    {nearest:7d}    {closest_to_goal:15d}".format(**r))


if __name__ == "__main__":
    main()
