from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from phl_brains.ctu.roster.data import blade, board, body_axes, flat

HOP = np.array([0.5, 1.0, 1.7000000476837158], dtype="<f4")

TARGET = 18


def current(b):
    side = b[..., 0:1]
    front = body_axes(b)[1]
    tip = flat(blade(b)[0] - b[..., 4:7])
    guard, normal = board(flat(b[..., 4:7]).reshape(-1, 2))
    normal = normal.reshape(front.shape)
    guard = guard.reshape(front.shape[:-1] + (1,))
    return np.concatenate(
        (
            flat(b[..., 4:7]) * side,
            flat(b[..., 11:14]) * side,
            front * side,
            b[..., [15, 17, 19, 20, 21, 36, 37, 2, 1]],
            tip * side,
            b[..., [35]],
            guard,
            normal * side,
            b[..., [3]],
        ),
        axis=-1,
    )


def desired(s, future, trend, own):
    """Build local targets (velocity, facing & blade offset) from the heads."""
    delta = (s[..., 3:5] * s[..., 0:1] - own[..., :2])[..., None, :]
    vel = (delta + future * HOP[:, None]) / (HOP[:, None] - 0.1)
    return np.concatenate((vel, trend), axis=-1).reshape(*s.shape[:-1], TARGET)


def inputs(own, wish, noise):
    n = len(own)
    q = wish.reshape(n, 3, 6)
    right = own[:, [5, 4]] * own.new_tensor([1, -1])
    front = own[:, 4:6]

    def local(v):
        return torch.stack(((v * right[:, None]).sum(-1), (v * front[:, None]).sum(-1)), -1)

    v = local(own[:, None, 2:4])
    norm = torch.linalg.vector_norm(v[:, 0], dim=-1, keepdim=True)
    b = q[:, :, :2]
    direction = q[:, :, 2:4]
    stick = q[:, :, 4:]
    if noise:
        scale = 0.08 + torch.rand(n, 1, 1).square() * 1.6
        b = b + (0.5 * torch.randn(n, 1, 2) + 0.45 * torch.randn_like(b)) * scale
        direction = direction + 0.19 * scale * torch.randn_like(direction)
        stick = stick + 0.19 * scale * torch.randn_like(stick)
    velocity = local(b)
    body = torch.cat(
        (
            v[:, 0] / 8.0,
            norm / 8,
            (norm - 7.5) / 2.0,
            own[:, 6:7] / 2.0,
            own[:, 7:8],
            own[:, 13:15],
            local(own[:, None, 15:17])[:, 0] / 2.3,
            own[:, 17:18] / 4,
            own[:, 18:19].clamp(0.0, 7.0) / 7.0,
            local(own[:, None, 19:21])[:, 0],
        ),
        -1,
    )
    target = torch.cat((velocity / 8.0, (velocity - v) / 3.0, local(direction), local(stick)), -1)
    return torch.cat((body, target.flatten(1)), -1).clamp(-5, 5)


class Stride(nn.Module):
    def forward(self, own, wish):
        h = self.first(inputs(own, wish, self.training))
        z = self.heads(h + self.block(h)).reshape(-1, 2, 25)
        return dict(drive=z[:, :, :9], buttons=z[:, :, 9:14], roll=z[:, :, 14:23], aim=z[:, :, 23:25])
