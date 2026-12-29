from __future__ import annotations

from dataclasses import dataclass

import torch

from phl_brains.ctu.roster.actions import discretize
from phl_brains.ctu.roster.choice import Request

EVENTS = ("shot", "release", "held", "long", "sweep", "swap", "back", "fore", "side", "space")

OPTIONS = ("natural", "retain", "exit", "stride", "sweep", "back", "fore", "release", "shoot")

OUTCOMES = ("touch", "support", "retain", "hard", "jam", "release", "shoot", "early", "middle", "late")


@dataclass(frozen=True)
class Tempo:
    threshold: float = 0.025
    timing: float = 0.7
    offset: int = 0
    wide: float = 0.72
    body: bool = False
    carry: str = "exit"
    release: int = 18
    calibration: float | None = None
    minimum: float = 0.0


class Timing:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.due = -1
        self.retry = 0
        self.caution = -1
        self.weight = 0.0

    def decide(self, t, hazards, p, delay, judge=None):
        c = self.cfg
        future = lambda name: float(p[EVENTS.index(name)])
        risk = max((float(hazards[OUTCOMES.index(name)]) for name in ("jam", "hard")))
        if risk > 0.12:
            self.caution = t + 8
        if self.caution > t:
            self.due = -1
            self.weight = 0.0
            return Request("exit", shift=3)
        if t >= self.retry and future("shot") >= c.threshold:
            eta = c.timing * delay + (1.0 - c.timing) * c.release + c.offset
            utility = 1.0
            if c.calibration is not None:
                if judge is None:
                    raise ValueError("Missing release timing assessment")
                eta, utility = judge(delay, c.calibration)
            if utility >= c.minimum:
                self.due = t + int(round(min(24.0, max(5.0, eta))))
                self.retry = self.due + 12
        if self.due > t:
            self.weight = 0.0
            return Request("shoot", after=self.due - t, keys=c.body)
        evidence = 0.88 * future("sweep") + 0.69 * future("swap")
        self.weight = 0.37 * self.weight + 0.63 * min(0.97, c.wide * evidence)
        return Request(c.carry, shift=3)


def gesture(model, h, ref, opt, eta, use_keys, mix):
    """Blend continuous motor predictions before discretizing the wheel."""
    if mix < 0.01:
        return model.plan(h, ref, opt, eta, use_keys)
    u, k, p = model(
        h.expand(2, -1),
        ref.expand(2, -1, -1),
        torch.cat([opt, opt.new_tensor([OPTIONS.index("sweep")])]),
        eta.expand(2),
    )
    if use_keys:
        u[0, :, :2] = k[0, :, :6].reshape(-1, 2, 3).argmax(-1) - 1
        u[0, :, 2:5] = (k[0, :, 6:] > 0.0).float()
    u[0, :, 5:9] = torch.lerp(u[0, :, 5:9], u[1, :, 5:9], mix)
    u[0, :, 12:] = torch.lerp(u[0, :, 12:], u[1, :, 12:], mix)
    return (discretize(u[:1]), p[:1].sigmoid())
