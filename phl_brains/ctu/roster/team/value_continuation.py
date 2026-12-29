from __future__ import annotations

import numpy as np
import torch.nn as nn

import phl_brains.ctu.roster.team.value_inputs as vi
from phl_brains.ctu.roster.data import board, length, unit


def describe(p, pv, move, body, tip, drift, helpers, defenders, keeper):
    """A compact, reflection-invariant view of a controlled position."""
    row = np.arange(len(p))
    net = np.zeros_like(p)
    net[:, 1] = vi.FRONT
    toward = unit(net - p)
    distance = length(net - p)
    direction = vi.dot(move, toward)
    center = p[:, 0]
    field = length(body - p[:, None])
    blade = length(tip - p[:, None])
    nearest = vi.nearest(field, defenders)
    stick = vi.nearest(blade, defenders)
    before = vi.dot(body - p[:, None], toward[:, None]) > 0.0
    soon = length(body + 0.37 * drift - (p + 0.37 * move)[:, None])
    away = length(net[:, None] - body)
    receiving = vi.nearest(away, helpers, 40.0)
    shot = vi.line_gap(p, net[:, None], 26.0, 0.18, body, drift, defenders)[:, 0]
    hands = vi.line_gap(p, net[:, None], 26.0, 0.18, tip, drift, defenders)[:, 0]
    active = keeper.any(-1)
    gi = keeper.argmax(-1)
    loc = np.where(active[:, None], body[row, gi] - net, 0.0)
    corridor = np.abs(center * np.minimum(1.0, -loc[:, 1] / (distance + 0.2)) - loc[:, 0])
    wall = board(p)[0]
    return vi.columns(
        abs(center) / 16.0,
        p[:, 1] / 40.0,
        distance / 38.0,
        8.0 / (4.0 + distance),
        toward[:, 1],
        np.exp(-0.5 * (center / 6.0) ** 2),
        wall / 8.0,
        length(move) / 9.0,
        direction / 9.0,
        vi.dot(pv, toward) / 13.0,
        length(pv) / 13.0,
        length(pv - move) / 9.0,
        nearest / 5.0,
        stick / 5.0,
        1.0 / (1.0 + nearest),
        1.0 / (1.0 + stick),
        vi.nearest(soon, defenders) / 5.0,
        (before & defenders).sum(1) / 4.0,
        (before & helpers).sum(1) / 3.0,
        receiving / 32.0,
        shot / 5.0,
        hands / 5.0,
        (nearest - stick) / 4.0,
        corridor / 2.0,
        abs(loc[:, 0]) / 2.0,
        loc[:, 1] / 3.0,
    )


class Continuation(nn.Module):
    def forward(self, x):
        return self.net(x)
