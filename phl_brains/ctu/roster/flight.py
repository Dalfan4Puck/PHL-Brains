from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import phl_brains.ctu.roster.contact as contact
import phl_brains.ctu.roster.response as response

EVENTS = ("goal", "longGoal", "aimed", "released", "score", "strike", "touch", "high", "left", "right")

H = 6

REAL = ("online", "width", "height", "forward", "gain", "speed", "timing")


def index(name):
    return (EVENTS + REAL).index(name)


def line(x, v):
    """Resolve a local vector in the direction of the current attack."""
    a, b = x[:, 52:54].unbind(-1)
    a = a.view(len(x), *[1] * (v.ndim - 2))
    b = b.view(len(x), *[1] * (v.ndim - 2))
    return torch.stack([v[..., 0] * b - v[..., 1] * a, v[..., 0] * a + v[..., 1] * b], -1)


def flight(x, p):
    t = p.new_tensor(contact.HOPS / 30.0)[None, None, :, None]
    pk = p[..., 3:5] + x[:, None, None, :2] * 8.0 * t
    v = line(x, p[..., 6:8])
    goal = line(x, x[:, None, None, 54:56] * 8.0 - pk)
    offset = goal[..., 0] - v[..., 0] * goal[..., 1] / v[..., 1].clamp_min(6.0)
    return torch.cat(
        [
            v / 16.0,
            goal / 10.0,
            offset[..., None].clamp(-12.0, 12.0) / 4.0,
            torch.exp(-0.5 * (offset / 1.8).square())[..., None],
        ],
        -1,
    )


@torch.no_grad()
def features(history, phi, u, eta, models):
    """All angles and commands are canonical. Arm zero is unmodified."""
    n, k = u.shape[:2]
    if history.shape != (n, 7, 108) or eta.shape != (n,) or len(models) != 2:
        raise ValueError("Expected 7 prior observations and two contact predictors")
    x = history[:, -1]
    initial, changes, base = response.inputs(x, phi, u)
    preds = torch.stack([model(initial, changes, base) for model in models])
    scale = x.new_tensor(response.SCALE)
    guess = preds.mean(0)
    variation = (preds[0] - preds[1]).abs() / scale
    offset = (guess - guess[:, :1]) / scale
    proposal = u[:, :, :4, 5:8]
    delta = (proposal - proposal[:, :1]) / x.new_tensor([1.0, 4.0, 7.0])
    goal = line(x, x[:, 54:56] * 8.0 - x[:, 24:26] * 2.0)
    previous = torch.cat(
        [
            history[:, :, :40],
            history[:, :, 49:56],
            torch.diff(history[:, :, :40], dim=1, prepend=history[:, 0:1, :40]) * 4.0,
        ],
        2,
    )
    timing = F.one_hot(eta.long() - 1, 4).float()
    raw = torch.cat(
        [
            initial,
            timing,
            goal / 10.0,
            line(x, x[:, 30:32] * 8.0) / 10.0,
            line(x, x[:, 16:18] * 10.0 + x[:, :2] * 8.0) / 10.0,
            line(x, x[:, 35:37]),
            line(x, x[:, 12:14] * 2.0 - x[:, 24:26] * 2.0),
        ],
        1,
    )
    static = raw[:, None].expand(-1, k, -1)
    dest = torch.cat(
        [static, delta.flatten(2), proposal.flatten(2) / x.new_tensor([4.0, 55.0, 78.0]).repeat(4)], 2
    )
    align = eta[:, None, None, None] - u.new_tensor(contact.HOPS)[None, None, :, None]
    adjust = changes[:, :, :, 0:21] - changes[:, :1, :, 0:21]
    path = torch.cat(
        [
            changes,
            adjust,
            guess / scale,
            offset,
            variation,
            flight(x, guess),
            align.expand(-1, k, -1, -1) * 0.25,
            base[..., :5],
        ],
        3,
    )
    return tuple((v.clamp(-12.0, 12.0) for v in (previous, dest, path)))


@dataclass
class Config:
    past: int
    state: int
    inputs: int
    kind: str = "transformer"
    width: int = 80
    dropout: float = 0.075
    layers: int = 2


class Forecast(nn.Module):
    def raw(self, observed, static, path):

        def scale(a, stats):
            return ((a - stats[0]) / stats[1]).clamp(-6.0, 6.0)

        n, k = static.shape[:2]
        u = self.motion(scale(path, self.pathNorm)).flatten(0, 1)
        c = self.context(scale(static, self.staticNorm)).flatten(0, 1)
        history = self.past(scale(observed, self.pastNorm)) + self.earlier
        h = self.human(history)[1][0]
        b = self.read(torch.cat([h[:, None].expand(-1, k, -1).flatten(0, 1), c], 1))
        seq = torch.cat([c[:, None, :], b[:, None, :], u], 1) + self.time
        if self.cfg.kind == "transformer":
            enc = self.encoder(seq)
        elif self.cfg.kind == "joint":
            enc = seq + self.encoder(seq.flatten(1)).reshape_as(seq)
        else:
            enc = self.encoder(seq)[0]
        flow = enc[:, 2:]
        con = torch.cat([c, enc[:, 0], flow.mean(1), flow.amax(1)], 1)
        logit = self.out(con).reshape(n, k, -1)
        aux = self.aux(torch.cat([u, flow], 2)).reshape(n, k, H, -1)
        return (logit, aux)

    def forward(self, observed, static, path):
        y = self.raw(observed, static, path)[0]
        ne = len(EVENTS)
        return torch.cat([y[..., :ne].sigmoid(), y[..., ne:] * self.units + self.bias], -1)
