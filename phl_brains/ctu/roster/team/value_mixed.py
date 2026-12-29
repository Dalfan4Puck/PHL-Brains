from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_arm_data as arms

BASE = 36

EXTRA = 24


def context(stage, intent, forecast):
    """The attack lost by giving up control matters as much as completion."""
    return np.column_stack(
        [stage, arms.logit(intent[:, 3:5]), arms.logit(forecast[:, [0, 2, 4, 5, 6, 7]])]
    ).astype("f")


def descriptors(stage, move, recipient, high, projection):
    """Continuous contextual interactions. Positive progress is attack-relative."""
    under = 1.0 / (1.0 + 4.0 * stage[:, 22])
    narrowing = np.tanh(4.0 * stage[:, 22] - 5.0 * stage[:, 23])
    signed_gain = np.tanh(move[:, 12])
    forward = np.tanh(move[:, 13])
    min_gap = np.minimum(move[:, 25], move[:, 26]) * 5.0
    finish_gap = np.minimum(move[:, 27], move[:, 28]) * 5.0
    speed = move[:, 20]
    safe = np.tanh(np.minimum(min_gap, finish_gap) / 2.0)
    ordinary = np.column_stack([move, recipient, high])
    extra = np.column_stack(
        [
            projection,
            signed_gain * under,
            forward * narrowing,
            safe * forward,
            safe * under,
            safe * speed,
            under * projection[:, 3],
        ]
    )
    if ordinary.shape[1] != BASE or extra.shape[1] != EXTRA:
        raise ValueError("Outlet descriptor changed")
    return np.column_stack([ordinary, extra]).astype("f")
