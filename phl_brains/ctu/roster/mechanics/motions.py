from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.mechanics.measures as measures

LIMITS = np.array([[-4.0, -25.0, -92.5], [4.0, 80.0, 92.5]], dtype="<f4")

RATE = np.array([1.0, 6.800000190734863, 8.800000190734863], dtype="<f4")

TICKS = 30


def clock(initial, proposed, phase, n=TICKS):
    """Nominal stick and key samples on the 100 Hz physics clock."""
    if proposed.shape != (8, 8) or not np.isfinite(proposed).all() or initial.shape != (3,):
        raise ValueError("Supply the eight visible control proposals and the current grip")
    bins = measures.steps(8, phase)
    main = np.repeat(proposed, bins, axis=0)
    main = np.vstack([main, np.broadcast_to(main[-1], (n - len(main), 8))])
    earlier = np.vstack([initial, proposed[:, 5:8]])
    mark = np.r_[0, bins.cumsum()]
    times = np.arange(1, n + 1)
    for col in (6, 7):
        main[:, col] = np.interp(times, mark, earlier[:, col - 5])
    return main


def smooth(t):
    a = np.clip(t, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def grip(z):
    return z[[47, 60, 61]]
