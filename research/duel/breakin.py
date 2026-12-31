"""Keep the puck, both sticks and both skaters together on contested approaches in practice."""

import argparse
from pathlib import Path

import numpy as np
from research.brain import openings, starts as lib
from . import pool, relocate


def net(q):
    """Lateral offset and depth in front of the goal under attack, in metres."""
    focus = q["focus"].astype(int)
    if not np.isin(focus, [0, 5]).all():
        raise ValueError("Need one carrier per duel")
    keeper = 9 - focus
    ids = np.arange(len(focus))
    if (q["roles"][ids, keeper] <= 0).any():
        raise ValueError("Missing defending goalie")
    where = q["people"][ids, -1, keeper, :2].astype(float) / 1000
    return where[:, 0], lib.NET - where[:, 1] * np.where(focus == 5, -1.0, 1.0)


def available(q):
    """Exclude a vacated crease at the opening, without looking at the outcome."""
    x, z = net(q)
    return (abs(x) <= 3) & (z >= 0) & (z <= 4.5)


def reseat(q, index):
    """For a separate visual sensitivity check only. Keep both skaters and the puck fixed."""
    i = index
    if not 0 <= i < len(q["game"]) or q["game"][i] not in pool.GROUPS["learn"] or q["game"][i] % 7 == 0:
        raise ValueError("Need a training example")
    if available(q)[i]:
        raise ValueError("Goalie already available")
    slot = 9 - int(q["focus"][i])
    pos = q["people"][:, -1, slot, :2].astype(float) / 1000
    x, z = pos[:, 0], lib.NET - (1 if slot == 9 else -1) * pos[:, 1]
    can = (q["game"] == q["game"][i]) & (q["roles"][:, slot] == q["roles"][i, slot])
    can &= (q["hand"][:, slot] == q["hand"][i, slot]) & (z >= 0.8) & (z <= 2.1) & (abs(x) < 0.6)
    if not can.any():
        raise ValueError("No suitable pose in this game")
    j = int(np.argmin(np.where(can, x**2 + (z - 1.3) ** 2, np.inf)))
    group = dict(q, people=q["people"].copy())
    group["people"][i, :, slot] = q["people"][j, :, slot]
    v = group["people"][i].astype(float)
    v[..., :16] /= 1000
    if not openings.legal(v, group["puck"][i].astype(float) / 1000, group["roles"][i] > 0):
        raise ValueError("Illegal restored position")
    openings.built(group, i)
    return group, j


def build(sources, count, seed):
    rng = np.random.default_rng(seed)
    jobs = [(i, j) for i, q in enumerate(sources) for j in range(len(q["game"]))]
    used, rows = set(), []
    for k in rng.permutation(len(jobs)):
        i, j = jobs[k]
        q = sources[i]
        key = int(q["game"][j]), int(q["tick"][j])
        if key in used:
            continue
        if key[0] not in pool.GROUPS["learn"]:
            raise ValueError("Practice games only")
        # The direction of the original rush points into the slot. Keep the defender
        # in front, alongside or chasing as in the original, including its velocity.
        for _ in range(4):
            depth = rng.uniform(3.6, 13.0)
            cross = rng.uniform(-4.6, 4.6)
            drift = rng.uniform(-2.0, 2.0)
            row = relocate.translate(q, j, 0, depth, cross, drift)
            if row is None:
                continue
            try:
                op = openings.built({k: np.array([v]) for k, v in row.items()}, 0)
            except (FloatingPointError, ValueError):
                continue
            if np.isfinite(op.b).all():
                used.add(key)
                rows.append(row)
                break
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError(f"Only {len(rows)} valid training positions")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--reseat", type=int, help="Restore one goalie in a separate visual check")
    p.add_argument("--count", type=int, default=2400)
    p.add_argument("--seed", type=int, default=471193)
    a = p.parse_args()
    if a.dest.exists() or a.count < 1:
        raise ValueError("New practice destination and positive count required")
    sources = [pool.load(s, "learn") for s in a.sources]
    if a.reseat is not None:
        if len(sources) != 1:
            raise ValueError("Need one original practice group")
        group, j = reseat(sources[0], a.reseat)
        print("Source pose", j, "tick", group["tick"][j])
    else:
        group = build(sources, a.count, a.seed)
    print(len(group["game"]), "positions", int((group["game"] % 7 == 0).sum()), "held")
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **group)
