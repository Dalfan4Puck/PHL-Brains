"""Counterfactual stick height on a defensive approach. See PITCH.md."""

from pathlib import Path
import argparse
import numpy as np
import torch

from research.mentor import student
from . import choices, gesture, mind, native

# Absolute pitch targets. Index zero lets the previous policy control the hand.
# Positive pitch puts the blade lower, at the expense of horizontal extension.
ANGLE = np.array([0, 24, 27, 30, 33, 36, 40], "f")
LENGTH = 5
LIMIT = float(student.LIMIT[1])


def support(o):
    return (
        (o[..., 9] < 0.5)
        & (o[..., 17] < 4.9)
        & (o[..., 29] < 3.0)
        & (o[..., 18] < 0.28)
        & (o[..., 82] < 6.5)
    )


def select_frames(q, seed):
    o = q["raw"]
    ask = q["keys"][np.arange(len(o)), 0, q["seat"], 6]
    ok = (q["tick"] >= 2) & (q["disk"][:, 11] == 0) & (q["who"] == 2) & support(o)
    # Some naturally low approaches are necessary to learn to stay out of the way.
    ok &= ask < 40
    rng = np.random.default_rng(seed)
    priority = rng.random(len(o)) + 0.11 * abs(o[:, 29] - 1.22) + 0.1 * (o[:, 26] < 0.14)
    valid = np.flatnonzero(ok)
    visited = {}
    keep = []
    for i in valid[np.argsort(priority[valid])]:
        k = tuple(q["route"][i])
        time = int(q["tick"][i])
        past = visited.setdefault(k, [])
        if len(past) < 4 and all(abs(time - t) >= 4 for t in past):
            keep.append(i)
            past.append(time)
    return keep


@torch.inference_mode()
def select(a):
    rng = np.random.default_rng(a.seed)
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    files = sorted(f for s in a.sources for f in s.glob("ice-*/link-*.npz"))
    if not files or len(set(files)) != len(files):
        raise ValueError("Missing or duplicate practice")
    loaded = []
    keys = "raw prior route tick seat disk rig keys aim truthX who".split()
    for n, f in enumerate(files):
        q = choices.load_batch(f, reader, a.device, native.HORIZON, previous=True)
        if not np.isin(q["route"][:, 0], [g for g in range(1, 41) if g % 8]).all():
            raise ValueError("Only training games")
        ix = select_frames(q, a.seed + n + 1)
        if len(ix):
            loaded.append({k: q[k][ix] for k in keys})
    count = sum(len(q["tick"]) for q in loaded)
    if not count:
        raise ValueError("No approaches")
    perm = rng.permutation(count)
    data = {k: np.concatenate([q[k] for q in loaded])[perm] for k in keys}
    # Keep an index in place of the optional native input cache.
    data["x"] = np.arange(count, dtype="i4")
    print(count, "approaches", int((data["route"][:, 0] % 7 == 0).sum()), "held out", flush=True)
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **data)


def adjust(old, normal, guide):
    # One smooth stroke instead of snapping the wrist into a low pose.
    # Follow the controller if it asks for a steeper pitch.
    return np.clip(np.maximum(normal, np.minimum(old + 4.5, guide)), old - LIMIT, old + LIMIT)


def alternatives(q, j):
    seat = int(q["seat"][j])
    prev = q["prior"][j]
    original = q["keys"][j, :, seat, 5:8]
    if np.max(abs(np.diff(np.vstack([prev, original]), axis=0)) - student.LIMIT) > 1e-4:
        raise ValueError("Unexpected jump in original commands")
    out = np.repeat(original[None], len(ANGLE), axis=0)
    old = np.full(len(ANGLE) - 1, prev[1], dtype="f")
    for t in range(len(original)):
        normal = original[t, 1]
        now = adjust(old, normal, ANGLE[1:]) if t < LENGTH else np.clip(normal, old - LIMIT, old + LIMIT)
        out[1:, t, 1] = now
        old = now
    return out


def collect(a):
    native.trials(a, ANGLE, alternatives, gesture.FIELDS, gesture.outcome)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    pick = sub.add_parser("select")
    pick.add_argument("reader", type=Path)
    pick.add_argument("dest", type=Path)
    pick.add_argument("sources", nargs="+", type=Path)
    pick.add_argument("--seed", type=int, default=951943)
    pick.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    play = sub.add_parser("play")
    play.add_argument("source", type=Path)
    play.add_argument("dest", type=Path)
    for key, default in (("seed", 186343), ("start", 0), ("count", 100000), ("shard", 0), ("parts", 1)):
        play.add_argument("--" + key, type=int, default=default)
    play.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    {"select": select, "play": collect}[a.mode](a)
