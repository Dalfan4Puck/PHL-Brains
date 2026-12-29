from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_inputs as vi
from phl_brains.ctu.roster.data import body_axes, flat, length


def logit(a):
    q = np.clip(a, 0.0001, 0.9999)
    return np.log(q / (1.0 - q))


def context(x, intent, prediction):
    """Private own vectors plus forecasts from the same public human reader."""
    return np.concatenate((x, logit(intent), logit(prediction)), axis=-1).astype("f")


def shot_features(rows, g, puck, scored):
    """No realized launch or outcome goes into a proposal feature."""
    v, p, uncertainty = (rows[:, 2:5], rows[:, 5:8], rows[:, 8:11])
    right, forward = body_axes(g)
    rel = flat(p - puck[:, :3])
    vel = flat(v)
    return vi.columns(
        rows[:, :2],
        vi.dot(vel, right) / 25.0,
        vi.dot(vel, forward) / 25.0,
        vi.dot(rel, right) / 3.0,
        vi.dot(rel, forward) / 3.0,
        length(rel) / 4.0,
        (v[:, 1] - puck[:, 4]) / 10.0,
        length(v - puck[:, 3:]) / 30.0,
        uncertainty / 5.0,
        scored["uncertainty"],
        scored["speed"] / 26.0,
        scored["conditional"],
        scored["shotValue"],
        scored["onNet"],
        scored["reachable"],
        scored["clear"] / 5.0,
        scored["nominal"],
    )


def pass_features(moves, state, point):
    return vi.columns(moves, state[:, [5, 6, 7, 8, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]], point)
