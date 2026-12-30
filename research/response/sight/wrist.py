"""Cushion the first touch from observed puck motion and measured blade feedback.
All geometry is in the skater's frame, reflected into a common stick hand.
"""

import numpy as np

from . import weights


def angles(point):
    x, z = point[..., 0] + 0.5, point[..., 1] - 0.30
    a = np.rad2deg(np.arccos((np.hypot(x, z) / 2.50).clip(0.174, 1.0)))
    y = np.rad2deg(np.arctan2(x, z)).clip(-92.5, 92.5)
    return np.stack([a, y], -1)


def row(o, omega, keys):
    h = o[10]
    return np.array(
        [
            h * o[15],
            o[16],
            o[18],
            h * o[24],
            o[25],
            o[26],
            h * (o[19] - o[3]),
            o[20] - o[4],
            o[21],
            h * (o[27] - o[3]),
            o[28] - o[4],
            h * o[3],
            o[4],
            h * omega,
            min(o[36], 6.0),
            h * keys[0],
            *keys[1:5],
        ],
        "f",
    )


def features(state):
    q = np.atleast_2d(state)
    a, b, u, v = q[:, :2], q[:, 3:5], q[:, 6:8], q[:, 9:11]
    w = q[:, 13:14]
    turn = lambda p: w * np.stack((-p[:, 1], p[:, 0]), 1)
    puck = u + turn(a)
    tip = v + turn(b)
    gap = a - b
    slip = puck - tip
    # On a free path, when will the moving blade meet the moving puck?
    t = (-(slip * gap).sum(1) / ((slip * slip).sum(1) + 0.16)).clip(0, 0.27)[:, None]
    radius = b + [0.50, -0.30]
    normal = radius / np.linalg.norm(radius, axis=1, keepdims=True).clip(0.32)
    side = np.stack([normal[:, 1], -normal[:, 0]], axis=1)
    comp = lambda x: np.stack([(x * d).sum(1) for d in [normal, side]], axis=1)
    now = angles(b)
    elements = [
        q,
        gap,
        puck,
        tip,
        slip,
        comp(gap),
        comp(puck),
        comp(tip),
        comp(slip),
        now,
        np.tanh(gap / 0.25),
        np.tanh(slip / 4),
        np.linalg.norm(gap, axis=1),
        t,
        gap + t * slip,
        comp(gap + t * slip),
        angles(b + 0.032 * tip) - now,
    ]
    # True velocity in the local, rotating hand frame. Roll/pitch/yaw targets
    # are independent of any controller that played a particular tape.
    for dt in (0.0, 0.04, 0.10, 0.19):
        x = a + u * dt
        co, si = np.cos(w * dt), np.sin(w * dt)
        r = np.column_stack((co * x[:, :1] - si * x[:, 1:2], si * x[:, :1] + co * x[:, 1:2]))
        go = angles(r)
        elements.extend([r, go, go - now, comp(r - b), np.tanh((go - now) / [8.0, 16.0])])
    return np.column_stack(elements).astype("f"), now.astype("f")


class Nerve:
    """Wrist predictor. Three independent fits vote for the next few commands."""

    def __init__(self, path, refit=False):
        p = weights(path, "nerve1.npz", refit)
        self.mean, self.sigma, self.scale = [p[k] for k in ("mean", "sigma", "scale")]
        n = sum(k.endswith("_0.weight") for k in p)
        self.layers = []
        for j in (0, 2, 4, 6):
            w = np.stack([p[f"{i}_{j}.weight"].T for i in range(n)])
            b = np.stack([p[f"{i}_{j}.bias"] for i in range(n)])[:, None, :]
            self.layers.append((np.ascontiguousarray(w), b))

    def all(self, state):
        x, now = features(state)
        z = ((x - self.mean) / self.sigma).clip(-5.0, 5.0)[None]
        for j, (w, b) in enumerate(self.layers):
            z = z @ w + b
            if j < 3:
                z = z / (1 + np.exp((-z).clip(-30.0, 30.0)))
        out = z.reshape(len(z), len(x), 4, 3) * self.scale
        out[:, :, :, 1:] += now[None, :, None, :]
        return out
