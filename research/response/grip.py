"""Conditional model of puck contact, retention and displacement given a six-step stick trajectory."""

import numpy as np

from .flight import features as initial
from .flight import predict as raw


def features(o, p, u, c):
    base = initial(o, p, u, c)
    h = o[:, 10]
    rest = c[:, 3:].copy()
    rest[:, :, 0] *= h[:, None]
    rest[:, :, 2] *= h[:, None]
    extra = rest.reshape(len(c), -1)
    tip = o[:, 24:26] - o[:, 15:17]
    dv = o[:, 27:29] - o[:, 19:21]
    optional = []
    for t in (0.033, 0.07, 0.12, 0.195):
        rel = tip + t * dv
        optional.extend([rel[:, 0] * h, rel[:, 1], np.linalg.norm(rel, axis=1)])
    return np.column_stack([base, extra, *optional]).astype("f")


def predict(w, x):
    y = raw(w, x)
    y[:, :, :6] = 1.0 / (1.0 + np.exp(-y[:, :, :6].clip(-30.0, 30.0)))
    return y
