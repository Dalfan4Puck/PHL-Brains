from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.mechanics.handle_future as future
import phl_brains.ctu.roster.mechanics.placement as pl

AT = {
    "close": 0,
    "contact": 1,
    "nearEnd": 2,
    "supported": 3,
    "back": 4,
    "fore": 5,
    "match": 6,
    "travel": 7,
    "lateral": 8,
    "safe": 9,
    "motion": 10,
    "risk": 11,
}

KEEP = 12

PATH = 12

TICKS = 14


def encode(z, u, duration):
    if (
        u.shape != (len(z), TICKS, 8)
        or duration.shape != (len(z),)
        or (not np.isin(duration, [13, 14]).all())
    ):
        raise ValueError("Expected exactly the committed wrist movement")
    s = torch.from_numpy(pl.state(z)[0])
    phase = torch.from_numpy(pl.canonical(u, z[:, 13]))
    x, _ = pl.features(s, phase)
    active = torch.arange(TICKS)[None, :] < torch.as_tensor(duration)[:, None]
    tokens = torch.cat((x * active[..., None], active[..., None].float()), -1)
    return (s, tokens.reshape(len(z), TICKS // 2, -1))


def utility(q, motion=1.0):
    f = q[..., KEEP:]

    def at(k):
        return q[..., AT[k]]

    def after(k):
        return f[..., future.AT[k]]

    possession = (
        0.62 * at("nearEnd")
        + 0.35 * at("close")
        + 0.45 * at("supported")
        + 0.38 * at("safe")
        + 0.31 * at("match")
        - 0.6 * at("risk")
        + 0.13 * at("contact")
    )
    renewal = (
        0.62 * after("close")
        + 1.75 * after("carry")
        + 0.41 * after("safe")
        + 0.57 * after("controlled")
        + 0.16 * after("hit")
    )
    deke = (
        0.29 * at("travel")
        + 0.38 * at("lateral")
        + 0.13 * at("motion")
        + 1.38 * after("sweep")
        + 0.52 * after("two")
    )
    return possession + renewal + motion * deke


class Pulse(nn.Module):
    def forward(self, state, x):
        start = self.state(state)
        move = self.plan(x)
        h, _ = self.dynamics(move + start[:, None], start[None])
        path, pulses = self.trajectory(torch.cat((move, h), dim=-1)).split((PATH, 4), -1)
        read = torch.cat((start, h[:, -1], path.flatten(1), pulses.sigmoid().flatten(1)), -1)
        return (self.scores(read), path, pulses.reshape(len(state), TICKS, 2))
