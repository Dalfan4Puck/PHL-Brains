from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

DIM = 6

LAGS = (1, 3, 5, 7, 9, 11, 13, 15)

N = 9


@dataclass
class Config:
    modes: int = 16
    width: int = 72
    depth: int = 2
    latent: int = 144
    dropout: float = 0.085
    kind: str = "transformer"


def surface(paths):
    return torch.cat([paths[..., :2], paths[..., 2:3].sin(), paths[..., 2:3].cos(), paths[..., 3:5]], -1)


def pairs(x, y):
    return (
        (x * x).sum(-1, keepdim=True) + (y * y).sum(-1).unsqueeze(-2) - 2.0 * (x @ y.transpose(-1, -2))
    ).clamp_min(0.0) / x.shape[-1]


class Course(nn.Module):
    def straight(self, x):
        v = x[:, -1, None, :2]
        repeat = v.expand(-1, N, -1)
        return torch.cat([v * (self.time * 8.0), self.axis.expand_as(repeat), repeat], 2)

    def local(self, x, y):
        return (y - self.straight(x)) / self.units

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (len(LAGS), 108):
            raise ValueError("Expected eight sensory records")
        now = self.context(x[:, -1])
        delta = (x - torch.cat([x[:, :1], x[:, :-1]], 1)).clamp(-1.0, 1.0)
        back = self.before(torch.cat([x, delta * 2.0], 2))
        z = self.timeline(torch.cat([back, now[:, None]], 1) + self.order)
        if self.cfg.kind == "gated":
            z = z[0]
        state = self.combine(torch.cat([now, z[:, -1], z[:, -2]], 1))
        path = self.center + self.routes(state).view(-1, self.cfg.modes, N, DIM) * 0.51
        absolute = self.straight(x)[:, None] + path * self.units
        return (self.prob(state), absolute)

    def preference(self, x, paths, speedWeight=1.0):
        if x.shape != (16, 108) or paths.shape[1:] != (N, 6):
            raise ValueError("Unknown forecast")
        logits, goals = self(x[None, LAGS])
        bank = surface(paths)
        goal = goals[0]

        def channels(y):
            lateral = y / self.units * self.judgment * self.stages[:, None]
            velocity = y[:, :, 4:6].norm(dim=2, keepdim=True) / self.units[:, 4:5]
            return torch.cat([lateral, velocity * speedWeight], -1).flatten(1)

        diff = pairs(channels(bank), channels(goal))
        density = logits.log_softmax(1) - diff * 3.8
        mismatch = -density.logsumexp(1)
        return (mismatch - mismatch[:1]).clamp(-2.5, 2.5)
