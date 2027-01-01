"""Replay the long challenge with a wrist calibrated to human changes of direction."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from research.mentor import student
from . import curve, livehands, rake, relief, repoke

STOP = repoke.STOP
HORIZON = repoke.HORIZON
FIELDS = repoke.FIELDS
detail = repoke.detail
record = repoke.record
N = rake.N
ACTIONS = tuple("curve-" + name if i else name for i, name in enumerate(rake.ACTIONS))


class Sweep(rake.Follow):
    """The initial reach and skate decision are unchanged. Shape the requested swing."""

    def __init__(self, response, decide=None, once=False):
        forward, self.move = response
        super().__init__(forward, decide, once)

    def reset(self):
        super().reset()
        self.angle = None
        self.previous_rate = np.zeros(2, "f")

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        count = self.count
        proposed = super().act(o, one, three, belief, prior, request)
        h = o[0, 10]
        mirror = np.array([1, h], "f")
        current = prior[0, 6:8] * mirror
        rate = current - self.angle if self.angle is not None else np.zeros(2, "f")
        older = self.previous_rate
        self.angle = current.copy()
        self.previous_rate = rate.copy()
        if self.output[2] <= 0 or not self.key:
            return proposed
        shaped = proposed.copy()
        shaped[0, 6:8] = self.move(current, rate, older, proposed[0, 6:8] * mirror) * mirror
        # The next choice has to use the rate actually sent to the stick.
        self.last = (shaped[0, 5:8] - prior[0, 5:8]) * np.array([h, 1, h], "f") / student.LIMIT
        changed = not np.array_equal(shaped, request)
        self.count = count + int(changed)
        self.output[-1] = float(changed)
        return shaped if changed else request


def setup(a):
    q, forward, files = relief.setup(a)
    with np.load(a.curve, allow_pickle=False) as f:
        net = curve.read(f, json.loads(f["curvecfg"].tobytes()))
    return q, (forward, net), [*files, a.curve]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "rival", "motion", "source", "curve", "dest"):
        p.add_argument(k, type=Path)
    for k, v in (
        ("seed", 951732),
        ("parts", 1),
        ("shard", 0),
        ("count", 999999),
        ("start", 0),
        ("batch", 5),
        ("record", 0),
    ):
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(seat="defender", protect=False)
    livehands.collect(p.parse_args(), sys.modules[__name__])
