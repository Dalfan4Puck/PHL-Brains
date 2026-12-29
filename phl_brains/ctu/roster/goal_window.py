from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

import phl_brains.ctu.roster.flight as flight

HZ = 30

LAG = 3


def visible(x):
    """Recover goalie position and velocity from the existing 108 inputs.

    Width is in the same team and handedness convention as strike.launch.
    Depth is positive out from the line. Velocity is positive towards it.
    """
    state = flight.line(x, x[:, -12:-10] * 2.0)
    vel = flight.line(x, x[:, -10:-8] * 5.0)
    return torch.cat([state[:, :1], -state[:, 1:], vel, x[:, -2:]], 1)


def geometry(x, include=True):
    ox, depth, w, h, speed, fwd, delay, gx, gd, vx, vz, slide, extension = x.unbind(-1)
    depth = depth.clamp(2.9, 27.0)
    speed = speed.clamp(10.0, 56.0)
    fwd = fwd.clamp(8.0, 50.0)
    h = h.clamp(0.0, 3.5)
    eta = depth / fwd
    flight_time = (depth - gd).clamp_min(0.0) / fwd
    time = flight_time + (delay.clamp(1.0, 12.0) + LAG) / HZ
    at = w + (ox - w) * (gd / depth).clamp(0.0, 1.0)
    drift = gx + vx * (0.32 * (1.0 - torch.exp(-time / 0.32)))
    lane = at - gx
    moving = at - drift
    common = torch.stack(
        [
            w.abs() - 0.75,
            2.0 * (w.abs() - 1.34).relu(),
            h - 0.69,
            (h - 0.71).abs(),
            2.0 * (h - 1.4).relu(),
            (speed - 29.0) / 9.0,
            (fwd - 23.0) / 9.0,
            3.0 * (fwd / speed - 0.81),
            (depth - 10.0) / 7.0,
            eta - 0.45,
            ox.abs() / 6.0,
            ox * w / 8.0,
            (ox - w).abs() / depth,
        ],
        -1,
    )
    player = torch.stack(
        [
            gx.abs(),
            (gd - 0.9) * 0.5,
            vx.abs() / 4.0,
            vz / 4.0,
            slide,
            extension,
            lane.abs(),
            moving.abs(),
            w * gx,
            vx * lane / 4.0,
            torch.exp(-0.5 * (moving / 0.63).square()),
            torch.exp(-0.5 * (lane / 0.63).square()),
            (gx - ox).abs() / 7.0,
            time - 0.55,
        ],
        -1,
    )
    if not include:
        player = torch.zeros_like(player)
    return torch.cat([common, player], -1).clamp(-4.0, 4.0)


@dataclass(frozen=True)
class Config:
    keeper: bool = True
    width: int = 16
    dropout: float = 0.16


class Chance(nn.Module):
    def forward(self, x):
        if x.shape[-1] != 13:
            raise ValueError("Expected shot geometry and observed goalie")
        z = geometry(x, self.cfg.keeper)
        return (self.direct(z) + self.model(z)).squeeze(-1)
