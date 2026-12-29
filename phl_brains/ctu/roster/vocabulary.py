from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import phl_brains.ctu.roster.grip as grip

LENGTH = 12


def origin(h, ref):
    return torch.cat([h[:, 384 + 12 : 384 + 16], ref[:, 0, 12:14]], 1)


def excursion(x):
    return x.amax(-1) - x.amin(-1)


@dataclass
class Config:
    hidden: int = 224
    dropout: float = 0.115
    bins: int = 48


class Codebook(grip.Grip):
    def encode(self, h, ref):
        context = self.state(torch.cat([h, ref.flatten(1)], 1))
        logits, sustain, width, roll = self.head(context).split((self.cfg.bins, 1, 1, 1), dim=1)
        return (context, logits, sustain[:, 0], F.softplus(width[:, 0]), F.softplus(roll[:, 0]))

    def decode(self, h, ref, context, token):
        a, b = self.condition(token).chunk(2, dim=1)
        correction = self.motor(context * (1.0 + a) + b).view(-1, LENGTH, len(grip.MOTOR))
        return origin(h, ref)[:, None] + self.dictionary[token] + correction * self.scale
