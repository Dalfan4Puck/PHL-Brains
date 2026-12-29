from __future__ import annotations

import numpy as np

from phl_brains.ctu.roster.controller import commands

DIMENSIONS = (
    "tipX",
    "tipZ",
    "tipY",
    "puckX",
    "puckZ",
    "puckY",
    "puckVX",
    "puckVZ",
    "puckVY",
    "gap",
    "touch",
    "back",
    "fore",
    "support",
    "gain",
    "drive",
    "accuracy",
    "strike",
    "opportunity",
    "outside",
    "inside",
)

HOPS = np.array([2, 4, 6, 8, 10, 12], dtype="<i8")

N = 12


def index(key):
    return DIMENSIONS.index(key)


def variants(plan, options):
    raw = commands(plan, 1)
    if raw.shape != (N, 8):
        raise ValueError("Expected twelve planned commands")
    result = np.broadcast_to(raw, (len(options), *raw.shape)).copy()
    t = np.arange(1, N + 1, dtype="f")
    w = np.minimum(np.minimum(t / 4.0, (13.0 - t) / 6.0), 1.0)
    w = w * w * (3.0 - 2.0 * w)
    change = options[:, None, :2] * w[None, :, None]
    result[:, :, 6:8] = (raw[None, :, 6:8] + change).clip([-25.0, -92.5], [80.0, 92.5])
    wheel = raw[None, :, 5] + options[:, None, 2] * (t[None] <= 8.0)
    result[:, :, 5] = np.round(wheel).clip(-4, 4)
    return result


def physical(u, side):
    if side not in (-1, 1):
        raise ValueError("Invalid handedness")
    out = u.copy()
    out[..., 0] *= side
    out[..., 5] *= side
    out[..., 7] *= side
    return out
