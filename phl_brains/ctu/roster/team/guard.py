from __future__ import annotations

import numpy as np
import torch.nn as nn

from phl_brains.ctu.roster.data import blade, body_axes, flat

DASH = (7, 8)

HOLD = 1

LEFT = (2, 5, 7, 9, 11)

NAMES = (
    "up",
    "down",
    "down-left",
    "down-right",
    "wide",
    "step-left",
    "step-right",
    "dash-left",
    "dash-right",
    "up-left",
    "up-right",
    "low-left",
    "low-right",
)

NET = 40.25924

RIGHT = (3, 6, 8, 10, 12)


def action(i, b, aim):
    if not 0 <= i < len(NAMES) or not b[2]:
        raise ValueError("Unknown keeper action")
    move = int(i in RIGHT) - int(i in LEFT)
    u = np.zeros(12, "f")
    up = i in (0, 5, 6, 9, 10)
    u[3] = not up
    u[8] = i in (2, 4)
    u[9] = i in (3, 4)
    if i in DASH:
        u[11] = move
    if i in (5, 6):
        u[1] = 1
        u[10] = move
    target = np.array([48.0, -10.0 * b[1] + move * (30.0 if i in (9, 10, 11, 12) else 0.0)], "f")
    u[6:8] = aim + np.clip(target - aim, [-9.0, -14.0], [9.0, 14.0])
    return u


def observe(f, b, aim):
    """Current line-of-sight estimates. No score, collision labels or future motion."""
    sign = b[0]
    if not b[2] or abs(sign) != 1:
        raise ValueError("Missing goalie")
    pq = f[4:7]
    forward = body_axes(b)[1] * sign
    body = flat(b[4:7]) * sign
    velocity = flat(b[11:14]) * sign
    tip = flat(blade(b)[0] - b[4:7]) * sign
    puck = flat(pq) * sign
    v = flat(f[7:10]) * sign
    dz = NET + puck[1]
    dt = np.clip(dz / max(0.5, -v[1]), 0.0, 1.8)
    gap = puck - body
    time = np.clip(gap[1] / max(0.5, velocity[1] - v[1]), 0.0, 1.8)
    x = puck[0] + dt * v[0]
    height = max(0.08, pq[1] + f[8] * dt - 4.905 * dt * dt)
    y = max(0.08, pq[1] + f[8] * time - 4.905 * time * time)
    miss = gap[0] + (v[0] - velocity[0]) * time
    impact = puck[0] + v[0] * time - body[0]
    geometry = [
        puck[0] / 8.0,
        dz / 14.0,
        pq[1],
        v[0] / 20.0,
        v[1] / 20.0,
        f[8] / 6.0,
        dt,
        x / 2.0,
        height,
        gap[0] / 7.0,
        gap[1] / 9.0,
        time,
        y,
        miss,
        impact,
        np.exp(-miss * miss),
        np.exp(-impact * impact),
        np.exp(-x * x / 3.0),
    ]
    state = [
        body[0] / 2.0,
        (NET + body[1]) / 2.0,
        *velocity,
        *forward,
        b[15],
        b[17],
        *b[19:22],
        *b[42:44],
        b[1],
        *tip,
        aim[0] / 50.0,
        aim[1] / 65.0,
        b[35] / 4.0,
    ]
    return np.clip(np.array(geometry + state, "f"), -5.0, 5.0)


class Save(nn.Module):
    def forward(self, x):
        return self.score(self.look(x))
