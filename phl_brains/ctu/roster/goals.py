from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from phl_brains.ctu.roster.actions import discretize

D = 14

LENGTH = 12

OPTIONS = ("natural", "retain", "exit", "stride", "sweep", "back", "fore", "release", "shoot")


@dataclass
class GoalConfig:
    hidden: int = 224
    dropout: float = 0.1


class Goals(nn.Module):
    def encode(self, h, ref):
        return self.read(torch.cat([h, ref.flatten(1)], 1))

    def forward(self, h, ref, option, eta):
        ctx = self.encode(h, ref)
        forecast = self.outcomes(ctx)
        e = eta.float()[:, None]
        active = (e > 0).float()
        time = torch.exp(-0.32 * (e - self.band).square()) * active
        cond = torch.cat([F.one_hot(option, num_classes=len(OPTIONS)).float(), time, active, e / 24.0], 1)
        mult, bias = self.work(cond).chunk(2, dim=-1)
        x = self.combine(ctx * (1.0 + mult) + bias)
        correction = self.response(x).view(-1, LENGTH, D)
        raw = ref + correction * self.scale
        keys = self.keys(x).view(-1, LENGTH, 9)
        return (raw, keys, forecast)

    @torch.no_grad()
    def plan(self, h, ref, option, eta, categorical=False):
        u, keys, p = self(h, ref, option, eta)
        if categorical:
            u[:, :, :2] = keys[:, :, :6].reshape(-1, LENGTH, 2, 3).argmax(-1) - 1
            u[:, :, 2:5] = (keys[:, :, 6:] > 0.0).float()
        return (discretize(u), p.sigmoid())
