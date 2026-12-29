from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

BLOCK = 4

DT = 0.13333333333333333

N = 36

STEPS = 9


def turn(v, c, s):
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


@dataclass
class Config:
    width: int = 80


class Ice(nn.Module):
    def forward(self, now, buttons):
        v = now[:, :2]
        omega = now[:, 2] * 3.0
        charge = now[:, 3]
        prev = now[:, 4:9]
        p = torch.zeros_like(v)
        yaw = torch.zeros_like(omega)
        path = []
        for k in range(STEPS):
            u = buttons[:, k]
            obs = torch.cat([v, omega[:, None] / 3.0, charge[:, None], prev, u.flatten(1)], 1)
            a = self.predict(obs) * self.scale
            w = (omega + a[:, 2]).clamp(-5.5, 5.5)
            angle = (omega + w) * (0.5 * DT) + a[:, 3]
            v1 = v + a[:, :2]
            step = (v + v1) * (DT * 4.0) + a[:, 4:]
            p = p + turn(step, torch.cos(yaw), torch.sin(yaw))
            yaw = yaw + angle
            v = turn(v1, torch.cos(angle), -torch.sin(angle))
            omega = w
            prev = u[:, -1]
            charge = (charge + (0.1 - 0.8142857 * u[:, :, 2].mean(1)) * DT).clamp(0.0, 1.0)
            path.append(torch.cat([p, yaw[:, None], v, w[:, None]], 1))
        return torch.stack(path, 1)
