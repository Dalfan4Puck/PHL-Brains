"""Same contest, two lessons, preserving the pre-touch state only in scoring."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import carryover, deflect, native, returnstroke, run


def orders(q, j):
    moves = deflect.commands(q, j)
    for option in moves[1:]:
        for i in range(3, len(option)):
            option[i] = returnstroke.ease(option[i - 2], option[i - 1], moves[0, i])
    return moves


def play(a):
    with np.load(a.source, allow_pickle=False) as f, np.load(a.ages, allow_pickle=False) as h:
        ages = h["age"]
        if (
            h["source"].item() != run.digest(a.source)
            or len(f["tick"]) != len(ages)
            or not (np.isin(f["who"], [1, 2]).all() and np.isin(ages, np.arange(1, 32)).all())
        ):
            raise ValueError("Unpaired prior touch")

    def rollout(ice, q, j, wrist):
        phase = int(q["tick"][j] % 3)
        frames, raw = native.simulate(ice, q, j, wrist, offset=phase)
        values = carryover.measured(
            frames, raw, int(q["seat"][j]) * 5, int(q["who"][j]), int(ages[j]), phase
        )
        return frames, raw, values

    native.trials(a, deflect.ACTIONS, orders, carryover.FIELDS, resumed=rollout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "ages", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.set_defaults(seed=451322, start=0, count=999999, resume=False)
    a = p.parse_args()
    torch.set_num_threads(1)
    play(a)
