"""Make short, reachable chases for training only.

Move one skater's existing 34-pose trajectory as a rigid body. Keep speeds,
stamina, hands, the carrier, the puck and both goalies unchanged. The aim
is to get frequent opportunities to practise the instant of the poke.
These are constructed exercises and are never scored as replay openings.
"""

from pathlib import Path
import argparse
import numpy as np
from research.brain import openings
from . import pool


def unit(v):
    return v / np.maximum(np.linalg.norm(v), 1.0e-6)


def reposition(record, place, look):
    # Rotate in the plane without changing the hand, heights, sticks'
    # relative angles, speed or angular momentum.
    src = record.astype(float)
    old = src[-1, :2].copy()
    facing = unit(src[-1, 4:6])
    c = facing @ look
    s = facing[0] * look[1] - facing[1] * look[0]
    matrix = np.array([[c, s], [-s, c]])
    for col in ([0, 1], [7, 9]):
        src[:, col] = (src[:, col] - old) @ matrix + place
    for col in ([2, 3], [4, 5], [10, 12], [13, 15]):
        src[:, col] = src[:, col] @ matrix
    return np.rint(src).astype(record.dtype)


def place_team(source, seed=499620):
    games = source["game"]
    if not np.isin(games, pool.GROUPS["learn"]).all():
        raise ValueError("Use training games only")
    rng = np.random.default_rng(seed)
    rows = []
    metrics = []
    for i in rng.permutation(len(games)):
        carrier = int(source["focus"][i])
        j = 5 - carrier
        people = source["people"][i]
        at = people[-1, carrier, :2]
        puck = source["puck"][i, -1, [0, 2]]
        velocity = people[-1, carrier, 2:4]
        goal = np.array([0.0, 40259.24 if carrier == 0 else -40259.24])
        line = unit(goal - at)
        if line @ velocity < 1800:
            continue
        defender = people[-1, j]
        speed = np.linalg.norm(defender[2:4])
        if speed < 4200 or unit(defender[4:6]) @ unit(defender[2:4]) < 0.77:
            continue
        across = np.array([line[1], -line[0]])
        side = np.sign((puck - at) @ across) or 1
        for _ in range(10):
            front = rng.uniform(720, 1720)
            lateral = rng.uniform(1320, 2370) * (side if rng.random() < 0.73 else -side)
            origin = at - front * line + lateral * across
            now = unit(
                puck + velocity * rng.uniform(0.16, 0.7) - origin + across * rng.uniform(-880, 880)
            )
            shift = reposition(people[:, j], origin, now)
            distance = np.linalg.norm(shift[-1, [7, 9]] - puck)
            if distance < 640 or distance > 3600:
                continue
            v = people.copy()
            v[:, j] = shift
            there = source["roles"][i] > 0
            if not openings.legal(
                v / np.r_[np.full(16, 1000.0), np.ones(13)], source["puck"][i] / 1000, there
            ):
                continue
            if (np.linalg.norm(v[-4:, j, :2] - v[-4:, carrier, :2], axis=-1) < 1150).any():
                continue
            rows.append((i, v))
            metrics.append([front, abs(lateral), distance, speed])
            break
    if not rows:
        raise ValueError("No practice")
    print(
        "Practice only", len(rows), "median mm or mm/s", np.median(metrics, axis=0).round(), flush=True
    )
    out = {k: t[[r for r, _ in rows]] for k, t in source.items()}
    out.update(kind=np.full(len(rows), "constructed chase"), people=np.stack([u for _, u in rows]))
    for i in range(len(rows)):
        openings.built(out, i)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, default=499620)
    a = p.parse_args()
    d = place_team(pool.load(a.source, "learn"), a.seed)
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **d)
