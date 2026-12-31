"""Borrow a learned release without replacing the two-way skater or its wrist limits."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from phl_brains import FIELDS
from examples import drive, finish, pulse
from examples.pulse import player
from examples.release.skater import EMPTY
from research.mentor import student
from . import run

MODE = "carrier-1"


def manifest():
    return dict(
        algorithm=MODE,
        strike=drive.MODELS["strike"][0],
        power=pulse.POWER,
        finish=finish.WEIGHTS,
        limits=student.LIMIT.tolist(),
    )


@lru_cache(1)
def engines():
    # Only the reviewed swing networks. No extra steering or skating policy.
    base = SimpleNamespace(nets=pulse.power())
    return SimpleNamespace(base=base, strike=drive.weights("strike"), w=finish.weights())


def read(cfg):
    if cfg != manifest():
        raise ValueError("Unknown release predictor or bounds")
    return engines()


def equip(parent, dest):
    with np.load(parent, allow_pickle=False) as z:
        arrays = dict(z)
    cfg = json.loads(arrays.pop("settings").tobytes())
    if cfg["format"] != "duel-press-1" or "release" in cfg:
        raise ValueError("Expected a two-way player without a release head")
    cfg["release"] = dict(model=manifest(), parent=run.digest(parent))
    read(cfg["release"]["model"])
    with dest.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **arrays
        )


def bounded(prior, target):
    move = np.clip(target - prior, -student.LIMIT, student.LIMIT)
    wrist = np.clip(prior + move, student.LO, student.HI)
    wrist[0] = np.rint(wrist[0])
    return wrist


class Release:
    """No requests until the existing skater finds a shooting position."""

    def __init__(self, engine):
        self.finish = engine
        self.base = engine.base
        self.reset()

    def reset(self):
        self.age = self.chance = 0
        self.plan = EMPTY
        self.offers = []
        self.output = [0.0] * 4

    def offer(self, x, old):
        from research.carrier.player import Carrier

        # Carrier.wants uses self.base, self.finish and self.offers only.
        return Carrier.wants(self, x, old)

    def act(self, o, one, prior, order):
        x = dict(zip(FIELDS, map(float, np.r_[o[0], order[0]]), strict=True))
        previous = prior[0, 5:8]
        old = (
            float(one[0, 13]),
            float(one[0, 14]),
            9.0,
            float(previous[1]),
            float(previous[2]),
            self.age,
            0.0,
            float(previous[0]),
        )
        looked = False
        if self.age == 0:
            # Score the motion against the keeper from this skater's observation.
            n = len(self.offers)
            self.age, plan = self.offer(x, old)
            looked = len(self.offers) > n
            self.chance = self.offers[-1]["finish"] if looked else 0.0
            if plan is not None:
                self.plan = tuple(map(float, plan.ravel()))
            if (self.age == 1) != (plan is not None) or self.age not in (-2, -1, 1):
                raise ValueError("Invalid shoot or hold choice")

        phase = max(0, self.age)
        # Starting from a nonzero age prevents Pulse picking another shot.
        state = old[:5] + (self.age,) + old[6:] + self.plan
        request, self.age, self.plan = player.wrist(x, state, self.base.nets, player.PLANS["quick"])
        self.output = [
            float(looked),
            float(self.chance),
            float(phase if request is not None else 0),
            0.0,
        ]
        if request is None:
            return order
        result = order.copy()
        result[0, 5:8] = bounded(previous, request)
        self.output[-1] = float(not np.array_equal(result, order))
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    equip(a.parent, a.dest)
