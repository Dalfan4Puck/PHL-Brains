from __future__ import annotations

import numpy as np

from phl_brains.ctu.roster.controller import commands

CHOICES = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, -4.0, 0.0],
        [0.0, 7.0, 0.0],
        [0.0, -7.0, 0.0],
        [0.0, 11.0, 0.0],
        [0.0, -11.0, 0.0],
        [1.5, 0.0, 0.0],
        [-1.5, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [-3.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [-5.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [-3.0, -6.0, 0.0],
        [-3.0, -3.0, 0.0],
        [-3.0, 3.0, 0.0],
        [-3.0, 6.0, 0.0],
        [3.0, -6.0, 0.0],
        [3.0, -3.0, 0.0],
        [3.0, 3.0, 0.0],
        [3.0, 6.0, 0.0],
        [0.0, -5.0, -1.0],
        [0.0, 5.0, -1.0],
        [0.0, -5.0, 1.0],
        [0.0, 5.0, 1.0],
        [-3.0, 0.0, -1.0],
        [3.0, 0.0, -1.0],
        [-3.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
    ],
    dtype="<f4",
)


def propose(plan, choices=CHOICES):
    """The 12-tick forecast is available but only four steps are changed."""
    raw = commands(plan, 1)
    if raw.shape != (12, 8) or choices.ndim != 2 or choices.shape[1] != 3:
        raise ValueError("Need one proposed action and (pitch, yaw, roll) offsets")
    u = np.broadcast_to(raw, (len(choices), 12, 8)).copy()
    window = np.array([0.35, 0.85, 1.0, 0.72], "f")
    rot = raw[None, :4, 6:8] + window[None, :, None] * choices[:, None, :2]
    u[:, :4, 6:8] = np.clip(rot, [-25.0, -92.5], [80.0, 92.5])
    u[:, :4, 5] = np.clip(raw[None, :4, 5] + choices[:, None, 2], -4.0, 4.0)
    return u
