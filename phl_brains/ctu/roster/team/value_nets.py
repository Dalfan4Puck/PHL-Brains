from __future__ import annotations

import torch
import torch.nn as nn


class Normalize(nn.Module):
    """Only fitted coordinates are standardized. Ignore unobserved constants."""

    def forward(self, x):
        return ((x - self.centre) * self.scale).clamp(-5, 5)


def attention(keys, mask):
    weights = keys.masked_fill(~mask, -10000.0).softmax(-1) * mask
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-06)


class Read(nn.Module):
    """Own state, pressure, teammate support and a per-teammate pass pointer."""

    def forward(self, x, tokens, valid, mates):
        q = self.skater(self.own(x))
        e = self.entities(self.other(tokens))
        rivals = valid & (tokens[..., 0] < 0.5)
        watch = self.watch(torch.tanh(e + self.query(q)[:, None]))
        support = (attention(watch[..., 0], mates)[..., None] * e).sum(1)
        pressure = (attention(watch[..., 1], rivals)[..., None] * e).sum(1)
        h = self.combined(torch.cat([q, support, pressure], 1))
        to = self.recipient(e + self.offer(h)[:, None]).squeeze(-1)
        return (self.action(h), to.masked_fill(~mates, -10000.0), self.future(h))


class Launch(nn.Module):
    """Separate reaching the goalie or scoring from converting that threat."""

    def forward(self, x):
        return self.head(self.hidden(self.norm(x)))

    @staticmethod
    def probabilities(logits):
        p = logits.sigmoid()
        return torch.cat([p[:, :1] * p[:, 1:2], p[:, 1:]], -1)
