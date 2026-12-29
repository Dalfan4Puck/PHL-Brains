from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

STEPS = 9


@dataclass
class Config:
    width: int = 144
    dropout: float = 0.11


def state(x, o):
    visible = o[:, 30] > 0.5
    return torch.cat([x[-1:].expand(len(o), -1), o, x[-5:-4, :43].expand(len(o), -1)], 1)[visible]


class Reader(nn.Module):
    def extrapolate(self, v):
        obj = v[:, None, 108:139]
        body = obj[:, :, 3:5] * 5.0
        stick = body + obj[:, :, 14:16] * 2.0
        speed = obj[:, :, 5:7] * 8.0
        flick = obj[:, :, 17:19] * 12.0
        travel = self.time * speed
        base = torch.cat([body + travel, stick + travel], 2)
        offset = stick + travel + flick * (0.088 * (1.0 - torch.exp(-self.time / 0.088)))
        return (base, torch.cat([body + travel, offset], 2))

    def forward(self, v):
        actor = self.actor(v[:, 108:139])
        ego = self.ego(torch.cat([v[:, :108], v[:, 139:]], 1))
        diff = self.combine(torch.cat([actor, ego], 1)).view(-1, STEPS, 5)
        _, prior = self.extrapolate(v)
        path = prior + diff[:, :, :4] * self.err_scale
        return (path, diff[:, :, 4])
