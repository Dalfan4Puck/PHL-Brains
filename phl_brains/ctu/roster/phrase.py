from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import phl_brains.ctu.roster.vocabulary as vocabulary

HISTORY = [0, 1, 2, 12, 13, 14, 15, 16, 17, 18, 24, 25, 29, 30, 31, 34]

HORIZON = 24

LENGTH = 12

STEPS = 13

TAGS = (
    "held",
    "wide",
    "both",
    "left",
    "right",
    "back",
    "fore",
    "recover",
    "prior",
    "quick",
    "transfer",
    "turn",
)


def current(window):
    return window[:, -1, [3, 4, 5, 6, 10, 11]]


@dataclass
class Config:
    bins: int = 72
    width: int = 80
    hidden: int = 192
    dropout: float = 0.1
    layers: int = 2
    kind: str = "transformer"


class Paths(nn.Module):
    def encode(self, h, ref, window):
        c = self.context(torch.cat([h, ref.flatten(1)], 1))
        delta = torch.diff(window, dim=1, prepend=window[:, :1]) * 3.8
        poses = self.past(torch.cat([window, delta], 2))
        steps = torch.cat([self.cond(c)[:, None], poses], 1) + self.position
        after = self.motion(steps)
        temporal = torch.cat([after[:, 0], after[:, -1]], 1) if after.ndim == 3 else after
        v = self.state(torch.cat([c, temporal], 1))
        attr = self.conditions(v)
        return (v, self.words(v), attr[:, :-3], F.softplus(attr[:, -3:]))

    def decode(self, h, ref, window, context, token):
        gamma, bias = self.token(token).chunk(2, -1)
        output = self.command(context * (1.0 + gamma) + bias)
        a, b = output.split([LENGTH * 6, HORIZON * 3], -1)
        cmd = vocabulary.origin(h, ref)[:, None] + self.code[token] + a.reshape(-1, LENGTH, 6) * self.scale
        path = current(window)[:, None] + self.path[token] + b.reshape(-1, HORIZON // 2, 6) * self.poseScale
        return (cmd, path)


def ranges(path):
    return (path.amax(1) - path.amin(1))[:, [0, 4, 3]] * path.new_tensor([2.0, 2.0, 1.5])
