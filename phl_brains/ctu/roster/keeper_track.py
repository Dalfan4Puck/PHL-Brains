from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import phl_brains.ctu.roster.flight as flight
import phl_brains.ctu.roster.goal_window as goal_window

AHEAD = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30)

D = 27

FLIP = (0, 2, 6, 8, 10, 12, 14, 16, 21, 23, 25)

HISTORY = 16

HZ = 30

LAG = 3

NET = 40.25924

STEPS = 11


def features(x):
    if x.shape[-1] != 108:
        raise ValueError("Need skater observations")
    z = x.reshape(-1, 108)
    keeper = goal_window.visible(z)
    pos = z[:, 10:12] * x.new_tensor([22.0, 46.0])

    def local(p):
        u = pos + flight.line(z, p)
        return torch.stack([u[:, 0], NET - u[:, 1]], 1)

    body = local(torch.zeros_like(pos))
    puck = local(z[:, 24:26] * 2.0)
    tip = local(z[:, 12:14] * 2.0)
    v = flight.line(z, z[:, :2] * 8.0)
    jet = flight.line(z, z[:, 30:32] * 8.0)
    stick = flight.line(z, z[:, 16:18] * 10.0) + v
    extra = z[:, [29, 14, 4]]
    facing = flight.line(z, z.new_tensor([0.0, 1.0])[None].expand(len(z), -1))
    width = puck[:, 0] * (keeper[:, 1] / puck[:, 1].clamp_min(1.0)).clamp(0.0, 1.0)
    gap = (puck - tip).norm(dim=1)
    ahead = puck[:, 0] + jet[:, 0] * 0.25
    depth = puck[:, 1] - jet[:, 1] * 0.25
    fields = torch.cat(
        [
            keeper,
            body,
            v,
            puck,
            jet,
            tip,
            stick,
            extra,
            facing,
            (width - keeper[:, 0])[:, None],
            gap[:, None],
            ahead[:, None],
            depth[:, None],
        ],
        1,
    )
    if fields.shape[1] != D:
        raise ValueError("Unexpected keeper coordinates")
    return fields.reshape(*x.shape[:-1], D)


def mirror(h, y=None):
    x = h.clone()
    x[..., list(FLIP)] *= -1.0
    if y is None:
        return x
    out = y.clone()
    out[..., [0, 2]] *= -1.0
    return (x, out)


def coast(h):
    t = h.new_tensor(AHEAD) + LAG
    delay = 0.32 * (1.0 - torch.exp(-t / (HZ * 0.32)))
    origin = h[:, -1, None, :2]
    v = h[:, -1, None, 2:4] * h.new_tensor([1.0, -1.0])
    return origin + v * delay[None, :, None]


@dataclass(frozen=True)
class Config:
    width: int = 64
    layers: int = 2
    dropout: float = 0.074
    kind: str = "transformer"


class Keeper(nn.Module):
    def transform(self, x):
        return torch.cat([x, torch.diff(x, dim=1, prepend=x[:, :1])], 2)

    def raw(self, h):
        if h.shape[1:] != (HISTORY, D):
            raise ValueError("Require delayed goalie history")
        z = self.context(((self.transform(h) - self.bias) / self.unit).clamp(-5.5, 5.5)) + self.sequential
        r = self.past(z)
        if self.config.kind == "gated":
            r = r[0]
        state = self.summary(torch.cat([r[:, -1], r[:, -4:].mean(1), r.mean(1)], 1))
        gain, bias = self.condition(state).chunk(2, 1)
        t = self.future * (1.0 + gain[:, None]) + bias[:, None]
        y = self.decode(torch.cat([state[:, None].expand(-1, STEPS, -1), t], 2))
        dt = self.period[None, :, None]
        pos = coast(h) + y[:, :, :2] * dt
        speed = h[:, -1:, 2:4] * torch.exp(-dt / 0.27) + y[:, :, 2:4] * 2.0
        sigma = 0.018 + (0.034 + 0.68 * dt) * F.softplus(y[:, :, 6:].clamp(-3.0, 4.0))
        return (pos, speed, y[:, :, 4:6], sigma)

    def forward(self, h):
        loc, speed, motion, scale = self.raw(h)
        return torch.cat([loc, speed, motion.sigmoid(), scale], -1)


def predict(model, x):
    """Make reflected inputs give reflected centre predictions."""
    n = len(x)
    q = model(torch.cat([x, mirror(x)], 0))
    a, b = (q[:n], q[n:].clone())
    b[:, :, [0, 2]] *= -1.0
    return (a + b) * 0.5


def sample(pred, delay):
    """Interpolate by time since the underlying goalie observation."""
    if pred.shape[1:] != (STEPS, 8) or delay.ndim != 2 or len(pred) != len(delay):
        raise ValueError("Need one path and a collection of times per situation")
    time = ((delay * HZ - LAG) / 3.0).clamp(0.0, STEPS - 1.0)
    base = time.floor().long().clamp_max(STEPS - 2)
    share = (time - base)[:, :, None]
    idx = torch.arange(len(pred))[:, None]
    return torch.lerp(pred[idx, base], pred[idx, base + 1], share)


def condition(paths, shots):
    """Evaluate the distribution at an estimated crossing of the goalie's depth."""
    n, k = shots.shape[:2]
    if shots.shape != (n, k, 13) or paths.shape != (n, STEPS, 8):
        raise ValueError("Need one visible context per set of attempts")
    depth = shots[:, :, 1].clamp(2.9, 27.0)
    forward = shots[:, :, 5].clamp(8.0, 50.0)
    delay = (shots[:, :, 6].clamp(1.0, 12.0) + LAG) / HZ
    eta = (depth - shots[:, :, 8]).clamp_min(0.0) / forward + delay
    query = sample(paths, eta)
    refined = delay + (depth - query[:, :, 1]).clamp_min(0.0) / forward
    return (sample(paths, refined), refined)
