from __future__ import annotations

import numpy as np

PLANE = 39.846


def steps(n, offset=0):
    return np.array([3, 4, 3], np.int32)[(np.arange(n) + offset) % 3]
