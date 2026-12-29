from __future__ import annotations

import torch
import torch.nn as nn

LENGTH = 12


def geometry(now):
    x = 2.0 * now[:, 12:13] + 0.5
    z = 2.0 * now[:, 13:14] - 0.3
    pitch = torch.rad2deg(torch.acos((torch.sqrt(x * x + z * z) / 2.5).clamp(0.0, 1.0)))
    yaw = torch.rad2deg(torch.atan2(x, z)).clamp(-92.5, 92.5)
    return torch.cat([(pitch - 40.0) / 35.0, yaw / 55.0], 1)


class Transform(nn.Module):
    def base(self, x):
        now = x[:, -1]
        reference = torch.cat([now.index_select(1, self.indices), geometry(now)], 1)
        t = self.ticks
        r = t * torch.exp(-t / 0.133)
        theta = now[:, None, 2:3] * 3.0 * r
        q = now[:, None, 12:14] + now[:, None, 16:18] * (5.0 * r)
        a = q[:, :, 0:1] * torch.cos(theta) - q[:, :, 1:2] * torch.sin(theta)
        b = q[:, :, 0:1] * torch.sin(theta) + q[:, :, 1:2] * torch.cos(theta)
        h = now[:, None, 14:15] + 20.0 * r * now[:, None, 18:19]
        rep = reference[:, None].expand(-1, LENGTH, -1)
        return torch.cat([rep[:, :, :5], a, b, h, rep[:, :, 8:]], 2)

    def encode(self, actual, x):
        return (actual - self.base(x)) / self.scale

    def decode(self, delta, x):
        return self.base(x) + delta * self.scale

    def action_space(self, z):
        return torch.matmul(self.color, z)


def discretize(u):
    k = u[..., :2].round().clamp(-1.0, 1.0)
    b = (u[..., 2:5] >= 0.5).float()
    wheel = (4.0 * u[..., 8:9]).round().clamp(-4.0, 4.0) / 4.0
    pitch = u[..., 12:13].clamp(-65.0 / 35.0, 40.0 / 35.0)
    angle = u[..., 13:14].clamp(-92.5 / 55.0, 92.5 / 55.0)
    return torch.cat([k, b, u[..., 5:8], wheel, u[..., 9:12], pitch, angle], -1)
