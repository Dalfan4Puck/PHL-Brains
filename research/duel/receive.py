"""Practise meeting loose pucks on both hands with the normal player still skating."""

import argparse
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu import geometry as g, score
from research.mentor import student
from . import available, choices, glide, mind, native, pool, returnstroke

PULSES = np.array(
    [
        [0, 0],
        [0, -3],
        [0, 3],
        [0, -6],
        [0, 6],
        [-3, 0],
        [3, 0],
        [-5, 0],
        [5, 0],
        [-3, -5],
        [-3, 5],
        [3, -5],
        [3, 5],
    ],
    dtype="f",
)
SEED = 621779
EXTRA = "first whole held15 holdEnd ownFirst cleanTouch backhand forehand".split()
FIELDS = glide.FIELDS + EXTRA


def available_puck(o, belief):
    p = o[:, 15:17]
    return (
        (belief[:, 0] >= 0.68)
        & (o[:, 9] < 0.5)
        & (o[:, 17] < 3.3)
        & (o[:, 18] < 0.32)
        & (o[:, 29] >= 0.28)
        & (o[:, 29] <= 1.70)
        & (g.length(o[:, 30:32] - p) > 5.0)
        & (g.length(o[:, 33:35] - p) > 5.0)
    )


def choose(q, rng, seen):
    tick = q["tick"]
    if not np.isin(q["route"][:, 0], pool.GROUPS["learn"]).all():
        raise ValueError("Unexpected training game")
    eligible = (tick >= 3) & (tick % 3 == 0) & available_puck(q["raw"], q["pred"])
    ids = []
    for j in rng.permutation(np.flatnonzero(eligible)):
        role = tuple(q["route"][j])
        if role[2] != 5 * q["seat"][j]:
            raise ValueError("Different seat")
        picks = seen.setdefault(role, [])
        if len(picks) < 4 and all(abs(tick[j] - k) >= 6 for k in picks):
            picks.append(tick[j])
            ids.append(j)
    return ids


@torch.inference_mode()
def select(a):
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    files = sorted(f for d in a.sources for f in d.glob("ice-*/link-*.npz"))
    rng = np.random.default_rng(SEED)
    data = []
    seen = {}
    for f in files:
        q = choices.load_batch(f, reader, a.device, native.HORIZON, previous=True, open_ice=True)
        ids = choose(q, rng, seen)
        if ids:
            data.append({k: v[ids] for k, v in q.items()})
    if not data:
        raise ValueError("Missing practices")
    order = rng.permutation(sum(len(block["tick"]) for block in data))
    bank = {k: np.concatenate([d[k] for d in data])[order] for k in data[0]}
    bank["previous"], bank["past"] = available.connect(bank, files)
    print(
        len(order),
        len(seen),
        "fitting / separate",
        np.bincount((bank["route"][:, 0] % 7 == 0).astype(int)),
        "ownership",
        np.bincount(bank["who"]),
        flush=True,
    )
    with a.dest.open("xb") as f:
        np.savez(f, **bank)


def first_pair(last, old, ask, sign, impulse):
    """Two rates around the incoming neural request. Roll always belongs to the player."""
    if sign not in (-1, 1):
        raise ValueError("Expected hand")
    delta = np.asarray(impulse, dtype="f") * np.array([1, sign], "f")
    wanted = ask.copy()
    wanted[1:] += delta
    one = returnstroke.ease(last, old, np.clip(wanted, student.LO, student.HI))
    target = one.copy()
    target[1:] += 0.65 * (ask[1:] - old[1:]) + 0.75 * delta
    two = returnstroke.ease(old, one, np.clip(target, student.LO, student.HI))
    return np.stack((one[1:], two[1:]))


def orders(q, j):
    original = q["keys"][j, :, int(q["seat"][j]), 5:8]
    ask = original[0]
    sign = q["raw"][j, 10]
    old, last = q["prior"][j], q["previous"][j]
    if (
        len(original) != native.HORIZON
        or not np.isfinite(original).all()
        or (abs(np.diff(np.vstack([last, old, original]), axis=0)) > student.LIMIT + 1e-4).any()
    ):
        raise ValueError("Unexpected wrist history")
    moves = np.repeat(original[None], len(PULSES), axis=0)
    for i, impulse in enumerate(PULSES[1:], start=1):
        motion = moves[i]
        motion[:2, 1:] = first_pair(last, old, ask, sign, impulse)
        for step in range(2, len(motion)):
            motion[step] = returnstroke.ease(motion[step - 2], motion[step - 1], original[step])
    if not np.array_equal(moves[:, :, 0], np.broadcast_to(original[:, 0], moves[:, :, 0].shape)):
        raise ValueError("Unexpected roll change")
    return moves


def new_hold(owner, slot):
    mine = owner == slot
    start = int(np.flatnonzero(mine)[0]) if mine.any() else len(owner)
    free = owner != 5 - slot
    uninterrupted = mine & np.minimum.accumulate(free)
    segments = np.flatnonzero(np.diff(np.r_[False, uninterrupted, False])).reshape(-1, 2)
    longest = int((segments[:, 1] - segments[:, 0]).max(initial=0))
    return [start, longest, int(longest >= 15), int(mine[-1]), int(uninterrupted.any())]


def outcomes(frames, t, slot, who):
    z = glide.assess(frames, t, slot, who)
    b, h = score.samples(frames, t)
    owner = score.custody(t[:, 4:10], b, h)
    tap = (h[:, slot, 0] > 0.5) & (h[:, slot, 1] > 0.003)
    clean = tap & (owner == slot)
    at = int(np.argmax(clean))
    back, fore = h[at, slot, 4:6] > 0
    one = bool(clean.any() and (back != fore))
    return np.r_[z, new_hold(owner, slot), int(clean.any()), int(one and back), int(one and fore)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    mk = sub.add_parser("select")
    mk.add_argument("reader", type=Path)
    mk.add_argument("dest", type=Path)
    mk.add_argument("sources", nargs="+", type=Path)
    mk.add_argument("--device", default="cpu")
    run = sub.add_parser("play")
    run.add_argument("source", type=Path)
    run.add_argument("dest", type=Path)
    for name, default in (
        ("seed", SEED + 1),
        ("parts", 1),
        ("shard", 0),
        ("start", 0),
        ("count", 100000),
    ):
        run.add_argument("--" + name, type=int, default=default)
    run.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.mode == "select":
        select(a)
    else:
        if a.start < 0 or a.count < 1:
            p.error("Bad range")
        native.trials(a, PULSES, orders, FIELDS, outcomes)


if __name__ == "__main__":
    main()
