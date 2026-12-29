from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from phl_brains.ctu.roster.actions import discretize

LENGTH = 12

MOTOR = (5, 6, 7, 8, 12, 13)


@dataclass
class Config:
    hidden: int = 208
    dropout: float = 0.16


class Grip(nn.Module):
    def forward(self, h, ref, style):
        context = self.state(torch.cat([h, ref.flatten(1)], 1))
        mul, bias = self.condition(style).chunk(2, dim=1)
        residual = self.motor(context * (1.0 + mul) + bias).view(-1, LENGTH, len(MOTOR))
        return ref.index_select(2, self.pos) + residual * self.scale


@dataclass(frozen=True)
class Weight:
    scale: float
    strength: float
    memory: float
    continuation: float


class Blend:
    """Use estimated success and human transfer probability to choose an action.

    Older predictions contribute only on overlapping ticks of an
    uninterrupted carry. Never average a shot with a carry.
    """

    def __init__(self, config):
        self.cfg = config
        self.trace = 0.0
        self.previous = None

    def skip(self):
        self.trace = 0.0
        self.previous = None

    def apply(self, model, h, ref, plan, p, ticks):
        cfg = self.cfg
        support = float(p[2])
        tendency = 0.58 * float(p[4]) + 0.71 * float(p[5]) + 0.51 * float(p[8])
        self.trace = cfg.memory * self.trace + (1.0 - cfg.memory) * min(1.0, tendency)
        seek = min(0.97, cfg.strength * (0.34 + 1.45 * self.trace))
        gain = cfg.scale * min(1.0, 1.28 * support)
        raw = model(h.expand(3, -1), ref.expand(3, -1, -1), torch.tensor([1, 2, 3]))
        wide = raw[1].lerp(raw[2], min(0.94, 0.26 + float(p[5])))
        aim = raw[0].lerp(wide, seek)
        z = plan[0].index_select(1, model.pos).lerp(aim, gain)
        if self.previous is not None and cfg.continuation > 0.0:
            n = len(self.previous)
            z[:n] = z[:n].lerp(self.previous, cfg.continuation)
        self.previous = z[ticks:].clone()
        plan[0, :, model.pos] = z
        return (
            discretize(plan),
            dict(retain=round(support, 3), transfer=round(seek, 3), strength=round(gain, 3)),
        )
