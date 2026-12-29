from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

NOW_POSE = slice(12, 16, None)

NOW_V = slice(0, 2, None)

WIDTHS = (3, 3, 3, 9, 4, 2, 2, 8)


@dataclass
class Config:
    width: int = 128
    depth: int = 4
    heads: int = 4
    dropout: float = 0.085
    method: str = "sequence"


class Block(nn.Module):
    def forward(self, x):
        n, t, d = x.shape
        q, k, v = (
            self.qkv(self.first(x))
            .view(n, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.drop(self.mix(a.transpose(1, 2).reshape(n, t, d)))
        return x + self.drop(self.ff(self.second(x)))


@lru_cache(maxsize=64)
def constant(device, dtype, values):
    with torch.inference_mode(False):
        return torch.tensor(values, device=device, dtype=dtype)


def coeff(t, *values):
    return constant(t.device, t.dtype, values)


def predictions(raw, x):
    turn, drive, control, wheel, hand, speed, heading, events = raw.split(WIDTHS, 2)
    pose = hand + x[:, None, -1, NOW_POSE]
    path = speed + x[:, None, -1, NOW_V]
    angle = heading + coeff(heading, 0.0, 1.0)
    return (turn, drive, control, wheel, pose, path, angle, events)
