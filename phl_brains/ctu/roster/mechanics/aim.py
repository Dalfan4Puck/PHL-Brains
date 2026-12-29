from __future__ import annotations

import numpy as np


def visible(f, b, aim):
    z = np.zeros(76, "f")
    z[4:10] = f[4:10]
    z[12:50] = b[:38]
    z[60:62] = aim
    return z
