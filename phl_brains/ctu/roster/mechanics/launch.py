from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import phl_brains.ctu.roster.mechanics.placement as pl
from phl_brains.ctu.roster.data import body_axes

D = 14


def prepare(z, u):
    s = pl.state(z)[0]
    key = pl.canonical(u, z[..., 13])
    key = np.concatenate((key, np.repeat(key[..., -1:, :], 2, -2)), axis=-2)
    keys = torch.from_numpy(key.reshape(-1, 42, 8))
    s = torch.from_numpy(s.reshape(len(keys), -1))
    x, p = pl.features(s, keys)
    return (s, x, p)


class Launch(nn.Module):
    def forward(self, s, x, p):
        body = self.state(s)
        u = self.set(x.reshape(len(s), D, -1))
        seq = u + body[:, None]
        if self.cfg["kind"] == "gru":
            seq = self.temporal(seq)[0]
        elif self.cfg["kind"] == "attention":
            seq = self.temporal(seq + self.index)
        else:
            seq = self.temporal(seq.transpose(1, 2)).transpose(1, 2) + seq
        trace = self.path(torch.cat((pl.extend(body, D), u, seq), -1))
        path = trace[..., :10] * self.scale + p
        summary = (seq * self.focus(seq).softmax(1)).sum(1)
        h = self.output(torch.cat((body, seq[:, -1], summary, trace.flatten(1)), -1))
        logits = h[:, :2]
        components = h[:, 2:].reshape(len(s), self.cfg["modes"], 15)
        w = components[..., 0]
        mu = components[..., 1:8]
        std = self.sigma0 + F.softplus(components[..., 8:] - 1.25).clamp_max(1.8)
        return (path, trace[..., 10], logits, w, mu * self.units, std * self.units)


@torch.inference_mode()
def predict(models, s, x, p):
    if not models:
        raise ValueError("Missing wrist dynamics")
    out = [m(s, x, p) for m in models]
    probability = torch.stack([d[2].sigmoid() for d in out]).mean(0)
    weights = torch.cat([d[3].softmax(-1) for d in out], -1) / len(models)
    mean = torch.cat([d[4] for d in out], -2)
    scale = torch.cat([d[5] for d in out], -2)
    return (probability, weights, mean, scale)


def restore(z, mu, std):
    """Map from handed horizontal coordinates and height into world XYZ."""
    right, front = body_axes(z[12:60])
    start = z[[4, 6]]

    def xzy(x):
        return np.stack((x[..., 0], x[..., 2], x[..., 1]), -1).astype("f")

    axes = np.eye(3, dtype="f")
    axes[0, :2] = right
    axes[1, :2] = front
    pos = mu[..., :3] @ axes
    pos[..., :2] += start
    velocity = mu[..., 3:6] @ axes
    var = std[..., 3:6] ** 2 @ axes**2
    return (xzy(pos), xzy(velocity), xzy(np.sqrt(var)))
