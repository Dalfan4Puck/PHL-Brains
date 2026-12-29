from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from phl_brains.ctu.roster.ice import turn

H = 6

HOPS = np.array([2, 4, 6, 8, 10, 12], dtype="<i8")

HZ = 30

N = 12

OUT = 21

SCALE = [
    0.37,
    0.38,
    0.19,
    0.56,
    0.58,
    0.2,
    4.2,
    4.2,
    3.2,
    0.45,
    1.0,
    1.0,
    1.0,
    1.0,
    4.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
]


def geometry(angles):
    p, y = angles.unbind(-1)
    a = 2.5 * p.deg2rad().cos()
    return torch.stack([a * y.deg2rad().sin() - 0.5, a * y.deg2rad().cos() + 0.3], -1)


def distance_pair(x):
    d = x.norm(dim=-1, keepdim=True)
    return torch.cat([x, d, x / d.clamp_min(0.12), torch.exp(-d * 2.7)], -1)


def inputs(x, phi, u):
    """State at the last measurement and proposals only, in body coordinates.

    x [cases,108], phi [cases,2], u [cases,options,12,8].
    Prior is an inertial reference from observed positions, never a label.
    """
    batch, arms = u.shape[:2]
    if x.shape != (batch, 108) or phi.shape != (batch, 2) or u.shape[2:] != (N, 8):
        raise ValueError("Mismatched command proposal")
    v = x[:, :2] * 8.0
    p = x[:, 24:26] * 2.0
    tip = x[:, 12:14] * 2.0
    orbit = x[:, 16:18] * 10.0
    rel = x[:, 32:34] * 5.0
    angular = x[:, 2] * 3.0
    init = geometry(phi)
    initial = torch.cat(
        [
            x[:, :43],
            x[:, 46:57],
            x[:, 61:72],
            phi / x.new_tensor([55.0, 78.0]),
            init - tip,
            distance_pair(init - p),
            distance_pair(tip - p),
        ],
        1,
    )
    t = x.new_tensor(HOPS / HZ)[None, :, None]
    yaw = angular[:, None, None] * 0.32 * (1.0 - torch.exp(-t / 0.32))
    carry = tip[:, None] + t * orbit[:, None] * torch.exp(-t / 0.087)
    puck = p[:, None] + t * rel[:, None]
    slow = (t / 0.078).square().neg().exp()
    before = u[:, :, :, 6:]
    head = phi[:, None, None].expand(-1, arms, 1, -1)
    slope = torch.diff(before, dim=2, prepend=head)
    final = before[:, :, 1::2]
    start = before[:, :, ::2]
    target = geometry(0.68 * final + 0.32 * start)
    body = turn(target, yaw[:, None, :, 0].cos(), yaw[:, None, :, 0].sin())
    tentative = (1.0 - slow[:, None]) * body + slow[:, None] * carry[:, None]

    def repeat(value):
        return value[:, None].expand(-1, arms, -1, -1)

    step = tentative - torch.cat([repeat(tip[:, None]), tentative[:, :, :-1]], 2)
    pkt = repeat(puck)
    vel = repeat(rel[:, None].expand(-1, H, -1))
    gap = tentative - pkt
    rate = step * HZ / 2.0 - vel
    forward = (gap * rate).sum(-1, keepdim=True)
    cross = gap[..., 0:1] * rate[..., 1:2] - gap[..., 1:2] * rate[..., 0:1]
    axes = u[:, :, :, :6].reshape(batch, arms, H, 2, 6)
    control = axes.mean(3) / x.new_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 4.0])
    wheel = axes[:, :, :, 1, 5:6] - repeat(x[:, None, 15:16].expand(-1, H, -1)) * 4.0
    commands = torch.cat(
        [
            control,
            wheel,
            final / x.new_tensor([55.0, 78.0]),
            (final - head) / x.new_tensor([12.0, 22.0]),
            slope[:, :, 1::2] / 8.0,
            slope[:, :, ::2] / 8.0,
            step * 3.0,
            rate / 7.0,
            forward / 3.0,
            cross / 3.0,
            distance_pair(gap),
            distance_pair(body - pkt),
            tentative,
            body,
            repeat(carry),
            pkt,
            repeat(yaw),
            repeat(t.expand(batch, -1, -1)) * 3.0,
        ],
        -1,
    )
    prior = x.new_zeros(batch, arms, H, OUT)
    prior[:, :, :, :2] = tentative
    prior[:, :, :, 3:5] = pkt
    prior[:, :, :, 6:8] = (v + rel)[:, None, None, :]
    prior[:, :, :, 9] = gap.norm(dim=-1).clamp_max(2.8)
    return (initial.clamp(-4.0, 4.0), commands.clamp(-5.0, 5.0), prior)


@dataclass
class Config:
    current: int
    features: int
    width: int = 112
    dropout: float = 0.055
    kind: str = "recurrent"


class Response(nn.Module):
    def residual(self, x, u):
        n, k = u.shape[:2]
        a = self.action(u).flatten(0, 1)
        state = self.state(x)
        b = state[:, None].expand(-1, k, -1).reshape(n * k, -1)
        if self.cfg.kind == "recurrent":
            path = self.motion(a, b[None].contiguous())[0]
        else:
            path = self.motion(torch.cat([b, a.flatten(1)], 1)).reshape_as(a)
        read = torch.cat([path, a, b[:, None].expand(-1, H, -1)], 2)
        return self.result(read).reshape(n, k, H, OUT)

    def forward(self, x, u, prior):
        value = self.residual(x, u)
        y = value * self.scales + prior
        y[..., self.binary] = value[..., self.binary].sigmoid()
        return y
