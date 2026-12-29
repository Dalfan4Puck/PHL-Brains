from __future__ import annotations

import torch
import torch.nn as nn

MOMENTS = (2, 5, 8, 11)


def rotate(d, a):
    c, s = (a.cos(), a.sin())
    return torch.stack((d[..., 0] * c + d[..., 1] * s, d[..., 1] * c - d[..., 0] * s), -1)


def clock(hand):
    return torch.arange(1, 13, dtype=hand.dtype, device=hand.device)[None, None, :, None] / 30.0


def features(obs, hand, action):
    """One observation plus legal candidate inputs in canonical hand axes."""
    n, k = action.shape[:2]
    if obs.shape != (n, 22) or hand.shape != (n, 3) or action.shape[2:] != (12, 8):
        raise ValueError("Wrong pass comparison")

    def at(x):
        return x[:, None, None]

    t = clock(hand)
    v = at(obs[:, :2]) * 7.0
    rel = at(obs[:, 16:18]) * 6.0
    velocity = v + rel
    delta = at(obs[:, 13:15]) * 0.5
    stick = at(obs[:, 7:9]) / 0.55
    puck = stick + delta
    turns = at(obs[:, 2:3]) * 2.0 * 0.34 * (1.0 - (-t / 0.34).exp())
    angles = action[..., 5:]
    original = hand[:, None, None, :]
    vec = angles[..., 1:]
    reach = vec[..., 0].deg2rad().cos() * 2.5
    r = vec[..., 1].deg2rad()
    target = torch.stack((reach * r.sin() - 0.5, reach * r.cos() + 0.3), dim=-1)
    wanted = rotate(target, turns.squeeze(-1))
    actual = stick + t * at(obs[:, 10:12]) * 8.0 * (-t / 0.09).exp()
    tentative = torch.lerp(actual, wanted, 1.0 - (-t / 0.085).exp())
    guess = puck + t * rel
    offset = tentative - guess
    step = torch.diff(tentative, dim=2, prepend=stick.expand(-1, k, 1, -1)) * 30.0 - rel
    gap = offset.norm(dim=-1, keepdim=True)
    raw = angles - angles.new_tensor([0.0, 42.0, 0.0])
    move = angles - original
    rate = torch.diff(move, dim=2, prepend=torch.zeros_like(move[:, :, :1]))
    full = torch.cat(
        (
            action[..., :5],
            raw / angles.new_tensor([3.0, 23.0, 52.0]),
            move / angles.new_tensor([2.0, 12.0, 20.0]),
            rate / angles.new_tensor([1.0, 5.0, 6.0]),
            wanted / 2.0,
            tentative / 2.0,
            offset * 2.0,
            step / 10.0,
            gap,
            torch.exp(-2.0 * gap),
            (offset * step).sum(-1, keepdim=True) / 4.0,
            step.norm(dim=-1, keepdim=True) / 12.0,
            guess.expand(-1, k, -1, -1) / 2.0,
            turns.expand(-1, k, -1, -1),
        ),
        dim=-1,
    )
    prior = torch.zeros((n, k, 12, 10), dtype=hand.dtype, device=hand.device)
    prior[..., :2] = tentative - puck + t * v
    prior[..., 2] = 0.12
    prior[..., 3:5] = t * velocity
    prior[..., 5] = 0.08
    prior[..., 6:8] = velocity
    prior[..., 9:10] = gap
    return (full.clamp(-6.0, 6.0), prior[:, :, list(MOMENTS)])


class Forecast(nn.Module):
    def forward(self, obs, hand, u):
        z, prior = features(obs, hand, u)
        n, k = u.shape[:2]
        body = self.state(obs)[:, None, None, :].expand(-1, k, 4, -1)
        motion = self.motion(z.reshape(n, k, 4, -1))
        h = (motion + body).reshape(n * k, 4, -1)
        if self.cfg["kind"] == "gru":
            h = self.sequence(h)[0]
        elif self.cfg["kind"] == "dense":
            h = self.sequence(h.flatten(1)).reshape(n * k, 4, -1)
        else:
            h = self.sequence(h + self.pos)
        logits = self.out(torch.cat([body, motion, h.reshape(n, k, 4, -1)], -1))
        return (
            logits[..., :10] * self.scale + prior,
            logits[..., 10:-2],
            logits[..., -2:].clamp(-4.0, 2.0),
        )
