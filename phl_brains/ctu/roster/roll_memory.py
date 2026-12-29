from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

T = 4


def labels(x):
    if (
        not torch.isfinite(x).all()
        or (x.abs() > 4.0).any()
        or (not torch.allclose(x, x.round(), atol=1e-05))
    ):
        raise ValueError("Only whole roll positions are supported")
    return x.round().long() + 4


def evidence(table, initial, choice):
    """Score complete candidate sequences, with no greedy decoding."""
    n = len(choice)
    if table.shape != (n, T, 9, 9) or initial.shape != (n,) or choice.shape != (n, T):
        raise ValueError("Need four-step roll paths")
    prior = torch.cat([initial[:, None], choice[:, :-1]], 1)
    b = torch.arange(n, device=choice.device)
    t = torch.arange(T, device=choice.device)
    return table[b[:, None], t[None], prior, choice].sum(1)


def partition(table, initial):
    r = torch.arange(len(initial), device=initial.device)
    z = table[r, 0, initial]
    for step in range(1, T):
        z = torch.logsumexp(z[:, :, None] + table[:, step], 1)
    return z.logsumexp(1)


@dataclass(frozen=True)
class Config:
    width: int = 72
    layers: int = 1
    dropout: float = 0.1
    kind: str = "gated"


class Roll(nn.Module):
    def raw(self, h):
        return torch.cat([h, torch.diff(h, dim=1, prepend=h[:, :1])], 2)

    def history(self, h):
        x = ((self.raw(h) - self.bias) / self.scale).clamp(-6.0, 6.0)
        roll = self.units[labels(h[:, :, 15] * 4.0)]
        context = self.read(torch.cat([x, roll], 2)) + self.order
        if self.config.kind == "transformer":
            y = self.motion(context)
        else:
            y = self.motion(context)[0]
        return torch.cat([y[:, -1], y[:, -3:].mean(1), y.mean(1)], 1)

    def scores(self, history, delta, active):
        n = delta.shape[0]
        plan = (delta / self.unit).clamp(-6.0, 6.0)
        x = self.readout(torch.cat([history, plan.flatten(1) * active, active], 1))
        shift = self.increment(x).view(n, T, 17)[:, :, self.steps]
        pair = self.pair(x).view(n, T, 9, 9)
        target = self.target(x).view(n, T, 1, 9)
        return self.markov + shift + 0.32 * pair + 0.65 * target

    def energy(self, h, delta, roll):
        n, k = delta.shape[:2]
        state = self.history(h)
        x = state[:, None].expand(-1, k, -1).flatten(0, 1)
        t = self.scores(x, delta.flatten(0, 1), x.new_ones(len(x), 1))
        start = labels(h[:, -1, 15] * 4.0)[:, None].expand(-1, k).flatten()
        choices = labels(roll.flatten(0, 1))
        own = partition(t, start) - evidence(t, start, choices)
        base = -evidence(self.markov.expand_as(t), start, choices)
        return torch.stack([own, base], 1).reshape(n, k, 2)
