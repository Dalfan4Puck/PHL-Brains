from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

EVENTS = ("shot", "release", "held", "long", "sweep", "swap", "back", "fore", "side", "space")


@dataclass
class Config:
    hidden: int = 160
    dropout: float = 0.22


class Signals(nn.Module):
    def forward(self, h, ref):
        v = self.forward_pass(torch.cat([h, ref.flatten(1)], 1))
        return (v[:, : len(EVENTS)], v[:, len(EVENTS) :])

    def estimate(self, h, ref):
        odds, clock = self(h, ref)
        return (odds.sigmoid(), clock.softmax(-1))
