from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from phl_brains.ctu.roster.actions import discretize

D = 14

LENGTH = 12

MODES = ("touch", "settle", "skate")


@dataclass
class Config:
    hidden: int = 192
    dropout: float = 0.175


class Receive(nn.Module):
    def forward(self, h, ref, goal):
        z = self.encode(torch.cat([h, ref.flatten(1)], 1))
        mult, add = self.goal(goal).chunk(2, 1)
        motion = self.act(z * (1.0 + mult) + add).view(-1, LENGTH, D)
        return (ref + motion * self.scale, self.outcome(z))


@dataclass(frozen=True)
class ReceivePlan:
    target: str
    strength: float
    foot: bool = False
    confidence: bool = False


PROFILES = {
    "catch": ReceivePlan(target="settle", strength=0.88, foot=False, confidence=False),
    "touch": ReceivePlan(target="touch", strength=0.82, foot=False, confidence=False),
    "soft": ReceivePlan(target="settle", strength=0.48, foot=False, confidence=False),
    "step": ReceivePlan(target="skate", strength=0.85, foot=True, confidence=False),
    "cushion": ReceivePlan(target="skate", strength=0.7, foot=False, confidence=True),
}


def apply(net, h, ref, base, profile):
    """A separate first-touch response can yield back to the carry model."""
    course, belief = net(h, ref, torch.tensor([MODES.index(profile.target)]))
    p = belief.sigmoid()[0]
    gain = profile.strength * float(p[0])
    if profile.confidence:
        gain *= min(1.0, 0.4 + 1.2 * float(p[1]))
    if gain < 0.06:
        return (base, 0.0)
    y = base.clone()
    for sl in (slice(5, 9), slice(12, 14)):
        y[:, :, sl] = torch.lerp(y[:, :, sl], course[:, :, sl], gain)
    if profile.foot:
        guide = torch.cat([course[:, 3:, :5], course[:, -1:, :5].expand(-1, 3, -1)], 1)
        y[:, :, :5] = torch.lerp(base[:, :, :5], guide, gain)
    return (discretize(y), gain)
