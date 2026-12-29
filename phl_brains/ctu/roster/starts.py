from __future__ import annotations

import numpy as np


def estimate(p):
    x, z = p[:2] * 2.0 + np.array([0.5, -0.3])
    p = np.rad2deg(np.arccos(np.clip(np.hypot(x, z) / 2.5, 0.0, 1.0)))
    y = np.rad2deg(np.arctan2(x, z))
    return np.array([np.clip(p, -25, 80), np.clip(y, -92.5, 92.5)], "f")
