"""Practice the next touch in space, with no change to the emergency checker."""

import argparse
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu import geometry as g, score
from . import choices, deflect, mind, native, pool

EXTRA = "distance gap slip race moving margin hazard rush away".split()
FIELDS = deflect.FIELDS + EXTRA


def active(o, belief):
    """Treat our estimate of open ice the same in practice and in play."""
    _, tip, _ = mind.relative(o)
    puck = o[:, 15:17]
    to_goal = g.length(o[:, 30:32] - puck)
    from_goal = g.length(o[:, 33:35] - puck)
    return (
        (belief[:, 1] >= 0.60)
        & (o[:, 9] < 0.5)
        & (o[:, 2] >= 4.0)
        & (o[:, 17] < 3.4)
        & (o[:, 18] < 0.38)
        & (o[:, 29] < 0.94)
        & (g.length(tip - puck) >= 2.0)
        & (to_goal >= 12.0)
        & (from_goal >= 8.0)
    )


def choose(batch, rng, seen):
    # Start on the same step of the controller's three-decision clock
    # as the reset, and space out moves on a long carrier shift.
    tick = batch["tick"]
    use = (tick >= 3) & (tick % 3 == 0) & active(batch["raw"], batch["pred"])
    if not np.isin(batch["route"][:, 0], pool.GROUPS["learn"]).all():
        raise ValueError("Expected practice games only")
    ids = []
    for j in rng.permutation(np.flatnonzero(use)):
        key = tuple(batch["route"][j])
        if key[2] != 5 * batch["seat"][j]:
            raise ValueError("Wrong player")
        times = seen.setdefault(key, [])
        if len(times) < 6 and all(abs(tick[j] - k) >= 3 for k in times):
            times.append(tick[j])
            ids.append(j)
    return ids


@torch.inference_mode()
def collect(a):
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    files = sorted(f for d in a.sources for f in d.glob("ice-*/link-*.npz"))
    rng = np.random.default_rng(a.seed)
    batches = []
    seen = {}
    for f in files:
        q = choices.load_batch(f, reader, a.device, native.HORIZON, previous=True, open_ice=True)
        indices = choose(q, rng, seen)
        if indices:
            batches.append({k: v[indices] for k, v in q.items()})
    if not batches:
        raise ValueError("No open carries")
    count = sum(len(item["raw"]) for item in batches)
    shuffled = rng.permutation(count)
    table = {k: np.concatenate([b[k] for b in batches])[shuffled] for k in batches[0]}
    groups = table["route"][:, 0]
    print(
        "Read as ours",
        count,
        "starts",
        len(seen),
        "split",
        np.bincount((groups % 7 == 0).astype(int)),
        flush=True,
    )
    with a.dest.open("xb") as f:
        np.savez(f, **table)


def measure(raw, body, h, slot):
    # The last ten samples cannot inherit any possession from before reset.
    # Ended shifts have only the actual observed samples and no extra credit.
    p = raw[:, 4:10]
    owner = score.custody(p, body, h)
    me = body[:, slot]
    speed = g.length(g.flat(me[:, 11:14]))
    distance = g.length(g.flat(me[:, 4:7] - p[:, :3]))
    gap = g.length(g.blade(me)[0] - p[:, :3])
    slip = g.length(g.flat(me[:, 11:14] - p[:, 3:6]))
    late = slice(30, 40)
    mine = owner == slot
    theirs = owner == (5 - slot)
    behind = (~mine) & (distance >= 3)
    flying = (~mine) & (slip >= 8)
    return np.asarray(
        [
            distance[-1],
            gap[-1],
            slip[-1],
            behind[late].sum(),
            (mine & (speed >= 4))[late].sum(),
            mine[late].sum() - theirs[late].sum(),
            theirs[late].sum(),
            flying[late].sum(),
            (gap[late] >= 0.88).sum(),
        ],
        "f",
    )


def assess(frames, t, slot, who):
    z = deflect.outcomes(frames, t, slot, who)
    extra = measure(t, *score.samples(frames, t), slot)
    if not np.isfinite(extra).all():
        raise FloatingPointError("Invalid control")
    return np.r_[z, extra]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("select")
    make.add_argument("reader", type=Path)
    make.add_argument("dest", type=Path)
    make.add_argument("sources", nargs="+", type=Path)
    make.add_argument("--seed", type=int, default=77452)
    make.add_argument("--device", default="cpu")
    collect_ = sub.add_parser("play")
    collect_.add_argument("source", type=Path)
    collect_.add_argument("dest", type=Path)
    for key, default in (("seed", 97341), ("start", 0), ("count", 100000), ("shard", 0), ("parts", 1)):
        collect_.add_argument("--" + key, type=int, default=default)
    collect_.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.mode == "select":
        collect(a)
    else:
        if a.start < 0 or a.count < 1:
            p.error("Invalid range")
        native.trials(a, deflect.ACTIONS, deflect.commands, FIELDS, assess)
