"""Move a two-skater battle and the puck together near goal in practice only.

Keep both goalies where the source opening put them. Preserve relative
velocities, facing, contact geometry and stick hands. No reflections.
"""

from pathlib import Path
import argparse
import numpy as np
from research.brain import openings
from . import pool
from .pool import lib


def rotate(person, rot, origin, point):
    row = person.astype(float)
    for ij in ([0, 1], [7, 9]):
        row[:, ij] = (row[:, ij] - origin) @ rot + point
    for ij in ([2, 3], [4, 5], [10, 12], [13, 15]):
        row[:, ij] = row[:, ij] @ rot
    return np.rint(row).astype(person.dtype)


def translate(q, index, role, depth, cross, drift):
    """Change the target goal but leave the public recording untouched."""
    mode = int(q["focus"][index])
    attacker = mode if role == 0 else 5 - mode
    sign = 1 if attacker == 0 else -1
    puck = q["puck"][index].astype(float).copy()
    original = puck[-1, [0, 2]].copy()
    people = q["people"][index].copy()
    vel = people[-1, mode, 2:4].astype(float)
    if np.linalg.norm(vel) < 2200:
        return None
    where = np.array([cross, sign * (lib.NET - depth)]) * 1000
    motion = np.array([drift - cross, sign * max(1.7, depth)])
    unit = vel / np.linalg.norm(vel)
    direction = motion / np.linalg.norm(motion)
    co = unit @ direction
    si = unit[0] * direction[1] - unit[1] * direction[0]
    rot = np.array([[co, si], [-si, co]])
    puck[:, [0, 2]] = (puck[:, [0, 2]] - original) @ rot + where
    puck[:, [3, 5]] = puck[:, [3, 5]] @ rot
    for k in (0, 5):
        people[:, k] = rotate(people[:, k], rot, original, where)
    puck = np.rint(puck).astype("i4")
    there = q["roles"][index] > 0
    v = people / np.r_[np.full(16, 1e3), np.ones(13)]
    if not openings.legal(v, puck / 1e3, there):
        return None
    players = v[-1, [0, 5]]
    net = lib.frame(*players[:, :2].T)
    near = lib.frame(*players[:, [7, 9]].T)
    if np.min(net) < 0.6 or near.min() < 0.12 or np.min(lib.boards(*players[:, [7, 9]].T)) < 0.12:
        return None
    if np.min(np.linalg.norm(v[-1, [4, 9], :2] - where / 1e3, axis=1)) < 0.60:
        return None
    if np.linalg.norm(players[1 - attacker // 5, :2] - where / 1e3) > 5:
        return None
    return {
        **{k: m[index] for k, m in q.items()},
        "people": people,
        "puck": puck,
        "focus": attacker,
        "kind": "practice attack" if role == 0 else "practice rescue",
    }


def build(q, seed, count):
    if not np.isin(q["game"], pool.GROUPS["learn"]).all():
        raise ValueError("Training only")
    rng = np.random.default_rng(seed)
    rows = []
    for j in rng.permutation(len(q["focus"])):
        role = int(rng.random() < 0.39)
        for _ in range(4):
            r = translate(
                q, j, role, rng.uniform(1.45, 7.3), rng.uniform(-3.4, 3.4), rng.uniform(-2.7, 2.7)
            )
            if r is None:
                continue
            try:
                op = openings.built({w: np.array([k]) for w, k in r.items()}, 0)
            except (FloatingPointError, ValueError):
                continue
            if np.isfinite(op.b).all():
                rows.append(r)
                break
        if len(rows) >= count:
            break
    if not rows:
        raise ValueError("No legal starting points")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, default=773192)
    p.add_argument("--count", type=int, default=1000)
    args = p.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    batch = build(pool.load(args.source, "learn"), args.seed, args.count)
    print("Built", len(batch["game"]), np.unique(batch["kind"], return_counts=True))
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **batch)
