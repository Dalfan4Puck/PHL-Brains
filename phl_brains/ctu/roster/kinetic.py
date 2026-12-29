from __future__ import annotations

import torch
import torch.nn as nn

FUTURE = (1, 3, 6, 9, 12, 18, 24, 36)


def prior(now, t, axis, roll):
    a = now[:, None, :].float()
    vel = a[:, :, :2]
    v = a[:, :, 16:18] * 5.0
    pose = a[:, :, 12:14]
    yaw = a[:, :, 2:3] * 3.0

    def rot(x, r):
        return torch.cat(
            [
                x[:, :, 0:1] * torch.cos(r) + x[:, :, 1:2] * torch.sin(r),
                x[:, :, 1:2] * torch.cos(r) - x[:, :, 0:1] * torch.sin(r),
            ],
            2,
        )

    r = t * torch.exp(-t / 0.145)
    tip = rot(pose + v * r, -r * yaw) - pose
    height = 20.0 * r * a[:, :, 18:19]
    residual = torch.cat([tip, height, torch.zeros_like(height)], 2)
    theta = 0.335 * (1.0 - torch.exp(-t / 0.335)) * yaw
    travel = rot(vel, 0.45 * theta) - vel
    heading = torch.cat([torch.sin(theta), torch.cos(theta) - 1.0], 2)

    def keep(x, bins, scale):
        return ((x - bins).abs() < 0.125).float() * scale

    persistence = torch.exp(-t / 0.18)
    turn = keep(a[:, :, 5:6], axis, 3.1 * persistence)
    drive = keep(a[:, :, 6:7], axis, 3.8 * persistence + 0.34)
    button = (a[:, :, 7:10] * 2.0 - 1.0) * (3.1 * persistence)
    wheel = keep(a[:, :, 15:16] * 4.0, roll, 3.35 * persistence + 0.35)
    return torch.cat(
        [turn, drive, button, wheel, residual, travel, heading, a.new_zeros((a.shape[0], t.shape[1], 8))], 2
    )


class Kinetic(nn.Module):
    @staticmethod
    def head(d, drop, output):
        stack = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, d * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d * 2, len(FUTURE) * output),
        )
        nn.init.normal_(stack[-1].weight, 0.0, 0.013)
        nn.init.zeros_(stack[-1].bias)
        return stack

    def encode(self, x, objects):
        v = x[:, :, :42]
        diff = 2.0 * torch.diff(v, dim=1, prepend=v[:, :1]).clamp(-2.0, 2.0)
        motion = (v[:, -1] - v[:, -5]).clamp(-2.0, 2.0)
        recent = torch.cat([x[:, -1], diff[:, -1], motion], 1)
        decision = self.now(recent)
        pos = self.frame(torch.cat([x, diff], 2))
        moments = pos + self.time.to(pos.dtype)
        others = self.other(objects)
        q = decision[:, None] + self.focus.to(decision.dtype)
        out = self.blocks(torch.cat([moments, others, q], 1))
        skip = self.last(x[:, -1])
        return (out[:, -2], out[:, -1], skip)

    def forward(self, x, objects):
        return self.decode(x, *self.encode(x, objects))

    def decode(self, x, foot, arm, last):
        body = self.feet(torch.cat([foot, last], 1)).view(-1, len(FUTURE), 13)
        stick = self.hand(torch.cat([arm, last], 1)).view(-1, len(FUTURE), 13)
        events = self.events(torch.cat([arm, foot], 1)).view(-1, len(FUTURE), 8)
        residual = torch.cat([body[:, :, :9], stick, body[:, :, 9:], events], 2)
        return residual.float() + prior(x[:, -1], self.ticks, self.axis, self.roll)
