"""Policy improvement by measuring where alternative wrist commands left the puck.
Inputs use only the current body frame, the command in memory, and two current
neural wrist predictions. The replay scorer is only available at fit time.
"""

import numpy as np

from . import weights
from .wrist import angles, features


def sensory(q):
    a, ang = features(q[:, :20])
    old = q[:, 20:23]
    wrist = np.column_stack([old[:, 0], old[:, 1:3] - ang])
    raw = q[:, 26:29]
    go = np.column_stack([raw[:, 0], raw[:, 1:3] - ang])
    return np.column_stack([a, wrist, go, q[:, 29:32] - raw, old - raw]).astype("f")


def action(q):
    old = q[:, 20:23]
    cmd = q[:, 23:26]
    raw = q[:, 26:29]
    ang = angles(q[:, 3:5])
    py = np.deg2rad(cmd[:, 1:])
    v = 2.49 * np.cos(py[:, 0])
    dest = np.column_stack([v * np.sin(py[:, 1]) - 0.50, v * np.cos(py[:, 1]) + 0.30])
    puck = q[:, :2]
    now = q[:, 3:5]
    pre = puck + 0.070 * (q[:, 6:8] + q[:, 13:14] * np.column_stack([-puck[:, 1], puck[:, 0]]))
    delta = cmd - raw
    return np.column_stack(
        [
            cmd,
            cmd - old,
            delta,
            abs(delta),
            cmd[:, 1:] - ang,
            dest - now,
            dest - puck,
            dest - pre,
            np.tanh((dest - pre) / 0.19),
            np.linalg.norm(dest - pre, axis=1),
            q[:, 0] * (cmd[:, 0] / 4.0),
        ]
    ).astype("f")


def stack(q):
    return np.column_stack([sensory(q), action(q)])


class Value:
    def __init__(self, p, refit=False):
        z = weights(p, "value1.npz", refit)
        self.u, self.d = z["mean"], z["std"]
        self.layers = [
            (np.ascontiguousarray(z[f"w{i}"].transpose(0, 2, 1)), z[f"b{i}"][:, None, :]) for i in range(4)
        ]

    def judge(self, q):
        x = ((q - self.u) / self.d).clip(-5, 5)[None]
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i != 3:
                x = x / (1 + np.exp((-x).clip(-28, 28)))
        return 1 / (1 + np.exp((-x[:, :, :6]).clip(-28, 28)))

    def score(self, state, previous, goal, candidates):
        # The common part of the sensory input is computed only once.
        base = np.r_[state, previous, goal[0], goal[0], goal[1]].reshape(1, 32).astype("f")
        starts = np.repeat(sensory(base), len(candidates), axis=0)
        batch = np.repeat(base, len(candidates), axis=0)
        batch[:, 23:26] = candidates
        pred = self.judge(np.column_stack([starts, action(batch)]))
        key = pred @ np.array([0.08, 0.22, 0.36, 0.19, 0.06, 0.09], "f")
        return key.mean(0), key.std(0), pred.mean(0)
