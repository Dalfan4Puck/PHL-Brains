from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

HOME = 43

TICKS = 4


def position(x):
    return x[:, [12, 13, 14, 24, 25, 29]] * x.new_tensor([2.0, 2.0, 0.5, 2.0, 2.0, 0.5])


def sphere(a):
    theta = a.deg2rad()
    pitch, yaw = theta.unbind(-1)
    radius = pitch.cos() * 2.5
    return torch.stack([radius * yaw.sin() - 0.5, radius * yaw.cos() + 0.3, -2.5 * pitch.sin()], -1)


def inputs(x, phi, u, clock):
    """One current row per command set. No future observations."""
    n = len(u)
    if x.shape != (n, HOME) or phi.shape != (n, 2) or u.shape != (n, TICKS, 8) or (clock.shape != (n,)):
        raise ValueError("Need aligned four-tick observations")
    previous = position(x)
    r = previous[:, :3]
    p = previous[:, 3:]
    source = sphere(phi)
    raw = source - r
    hand = u[:, :, 6:8]
    step = hand - phi[:, None]
    slope = torch.diff(hand, dim=1, prepend=phi[:, None])
    dial = u[:, :, 5:6]
    offset = dial - x[:, None, 15:16] * 4.0
    sphere_target = sphere(hand)
    dif = sphere_target - source[:, None]
    dt = clock[:, None] + torch.arange(TICKS, device=x.device)
    extra = (dt % 3 == 1).to(x.dtype).unsqueeze(2)
    speed = x[:, [16, 17, 18]] * 10.0
    spin = x[:, 2:3] * 3.0
    axis = torch.stack([-r[:, 1], r[:, 0], torch.zeros_like(r[:, 1])], 1)
    impulse = speed + axis * spin
    gap = r - p
    distance = gap.norm(dim=1, keepdim=True)
    state = torch.cat([x, phi, source, raw, impulse, gap, distance, gap / distance.clamp_min(0.08)], 1)
    moves = torch.cat(
        [u[:, :, :5], dial, offset, hand, step, slope, dif, sphere_target - r[:, None], extra], 2
    )
    return (state, moves, previous)


@dataclass(frozen=True)
class Config:
    current: int
    movement: int
    width: int = 128
    dropout: float = 0.035


class Motion(nn.Module):
    def forward(self, state, moves, previous):
        a = ((state - self.mean) / self.scale).clamp(-6.0, 6.0)
        b = ((moves - self.m) / self.s).clamp(-6.0, 6.0)
        h = self.current(a)[:, None] + self.query((b[:, None] * self.causal).flatten(2)) + self.time
        return previous[:, None] + self.path(h + self.net(h)) * self.level * self.period
