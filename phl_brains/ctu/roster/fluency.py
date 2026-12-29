from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

NEXT = 4

PAST = 13

WIDTH = 57


@dataclass(frozen=True)
class Config:
    modes: int = 18
    width: int = 64
    layers: int = 2
    dropout: float = 0.08
    kind: str = "transformer"


def start(h):
    return h[:, -1, 12:16] * h.new_tensor([2.0, 2.0, 0.5, 4.0])


def increments(h, y):
    return torch.diff(y[..., :3], dim=2, prepend=start(h)[:, None, None, :3].expand(-1, y.shape[1], 1, -1))


def notch(h, roll):
    last = start(h)[:, None, 3:4].expand(-1, roll.shape[1], -1)
    past = torch.cat([last, roll[:, :, :-1]], 2)
    return (past, (roll - past).long() + 8)


class Stroke(nn.Module):
    def raw(self, h):
        if h.shape[1:] != (PAST, WIDTH):
            raise ValueError("Need 13 consecutive observations")
        return torch.cat([h, torch.diff(h, dim=1, prepend=h[:, :1])], 2)

    def encode(self, h):
        x = self.read(((self.raw(h) - self.bias) / self.scale).clamp(-6.0, 6.0)) + self.order
        if self.config.kind == "transformer":
            context = self.memory(x)
        else:
            context = self.memory(x)[0]
        return self.state(torch.cat([context[:, -1], context[:, -3:].mean(1), context.mean(1)], 1))

    def decode(self, state):
        out = self.motion(state).view(len(state), self.config.modes, -1)
        mean = self.center + out[:, :, 1:].view(-1, self.config.modes, NEXT, 3)
        return (out[:, :, 0], mean)

    def roll(self, h, state, delta, wheel):
        n, k = wheel.shape[:2]
        previous, labels = notch(h, wheel)
        move = delta / self.unit
        path = move.cumsum(2)
        context = torch.cat([state[:, None].expand(-1, k, -1), move.flatten(2)], 2)
        before = torch.diff(previous, dim=2, prepend=previous[:, :, :1])
        times = h.new_tensor([-0.75, -0.25, 0.25, 0.75])[None, None].expand_as(previous)
        feedback = torch.stack([previous * 0.25, before, times], 3)
        features = torch.cat([context[:, :, None].expand(-1, -1, NEXT, -1), move, path, feedback], 3)
        logits = self.wheel(features)
        total = previous[:, :, :, None] + torch.arange(-8, 9, device=h.device)
        return (logits.masked_fill(total.abs() > 4.1, -1000.0), labels)

    def distance(self, mean, delta):
        err = mean[:, None] - delta[:, :, None] / self.unit
        drift = err.cumsum(3) / err.new_tensor([1.0, 1.4, 1.8, 2.2])[:, None]
        loss = (torch.sqrt(0.16 + err.square()) - 0.4).mean((3, 4))
        whole = (torch.sqrt(0.16 + drift.square()) - 0.4).mean((3, 4))
        return 10.0 * (0.57 * loss + 0.43 * whole)

    def energy(self, h, delta, roll, baseline=False):
        n, k = roll.shape[:2]
        if delta.shape != (n, k, 4, 3) or roll.shape != (n, k, 4):
            raise ValueError("Expected physical movement and roll on four ticks")
        state = self.empty.expand(n, -1) if baseline else self.encode(h)
        logit, mean = self.decode(state)
        dist = self.distance(mean, delta)
        pose = -torch.logsumexp(logit.log_softmax(1)[:, None] - dist, 2)
        logits, labels = self.roll(h, state, delta, roll)
        twist = -logits.log_softmax(3).gather(3, labels.unsqueeze(3)).squeeze(3).sum(2)
        return torch.stack([pose, twist], 2)
