"""A catch is also a skating decision. Infer the likely result of eight decisions
on an edge from this instant's puck, blade, board, velocity and feet alone."""

import numpy as np

from examples.flow import forecast
from research.teamplay.traffic import skating

from . import weights
from .wrist import row

actions = np.asarray(
    [
        [d, f, s, p, k]
        for f, s, p, k in [(1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (0, 0, 0, 0), (0, 0, 1, 1)]
        for d in (-1, 0, 1)
    ],
    "f",
)


def state(base, normal_r, normal_f, stamina):
    """The last three columns are shared by training and inference."""
    return np.concatenate((base, np.array([normal_r, normal_f, stamina], "f"))).astype("f")


def projected(q, old):
    if q.shape[1] != 23:
        raise ValueError("Expected the same 23 readings for practice and play")
    live = q[:, 15:20].copy()
    v = q[:, 11:13].copy()
    z = np.column_stack([v, q[:, 13], q[:, 22], old]).astype("f")
    # No simulation state. This is the same public skating prediction used by Edge.
    # At pitch & yaw extremes a fast turn can move the puck beyond the wrist.
    a = np.zeros(len(q), "f")
    move = np.zeros_like(v)
    front = q[:, :2]
    tip = q[:, 3:5]
    slip = q[:, 6:8]
    u = (v + slip).copy()
    x = [
        q[:, :20],
        q[:, 20:23],
        old,
        live - old,
        abs(live - old),
        front - tip,
        slip - q[:, 9:11],
        np.linalg.norm(slip, axis=-1),
        np.linalg.norm(front - tip, axis=-1),
        np.linalg.norm(u, axis=-1),
        np.sum(v * q[:, 20:22], axis=1),
        np.sum(u * q[:, 20:22], axis=1),
    ]
    for i, tm in enumerate((0.13, 0.27)):
        z, delta, da = forecast.update(
            skating(), z, np.full(len(z), i), np.broadcast_to(live[:, None], (len(z), 4, 5))
        )
        s, c = np.sin(a), np.cos(a)
        move[:, 0] += delta[:, 0] * c + delta[:, 1] * s
        move[:, 1] += delta[:, 1] * c - delta[:, 0] * s
        a += da
        s, c = np.sin(a), np.cos(a)
        # Expected position relative to the new orientation.
        body = front + u * ((1 - np.exp(-0.30 * tm)) / 0.30) - move
        p = body[:, 0] * c - body[:, 1] * s
        f = body[:, 1] * c + body[:, 0] * s
        radius = np.hypot(p + 0.5, f - 0.30)
        velocity = (
            np.column_stack((u[:, 0] * c - u[:, 1] * s, u[:, 1] * c + u[:, 0] * s)) * np.exp(-0.30 * tm)
            - z[:, :2]
        )
        miss = np.hypot(p + 0.25, f - 1.78)
        towall = q[:, 14] - np.sum(move * q[:, 20:22], axis=1)
        shadow = p - (tip[:, 0] + q[:, 9] * 0.04)
        x.extend(
            [
                move.copy(),
                move - tm * v,
                np.column_stack([p, f]) - front,
                z[:, :3],
                a.copy(),
                velocity,
                p,
                f,
                radius,
                miss,
                np.maximum(0.0, radius - 2.16),
                np.maximum(0.0, 0.7 - f),
                np.minimum(towall, 3.0),
                np.hypot(*velocity.T),
                shadow,
                np.hypot(shadow, f - tip[:, 1]),
                np.sum(velocity * np.column_stack((p + 0.5, f - 0.3)), axis=1),
            ]
        )
    return np.column_stack(x).astype("f")


def camera(o, heading, prev):
    h = o[10]
    spin = np.clip((heading[0] * o[14] - heading[1] * o[13]) * 30, -5.8, 5.8)
    base = row(o, spin, prev)
    x = np.repeat(state(base, h * o[37], o[38], o[5])[None], len(actions), 0)
    candidates = actions.copy()
    candidates[:, 0] *= h
    old = x[:, 15:20].copy()
    old[:, 2:] = o[6:9]
    x[:, 15:20] = actions
    return candidates, projected(x, old)


def target(s, trace):
    held = trace[:, :, 0]
    fast = trace[:, :, 0] * np.clip((trace[:, :, 2] - 1.4) * 0.4, 0.0, 1.0)
    keep = fast * np.exp(-np.maximum(0.0, trace[:, :, 3] - 0.39) * 2.6)
    return np.column_stack(
        [
            held[:, 3:24].mean(1),
            held[:, 24:52].mean(1),
            fast[:, 20:56].mean(1),
            keep[:, 33:74].mean(1),
            s[:, 2] / 80,
            s[:, 5] / 12,
            np.minimum(1.0, s[:, 8] / 8.0),
            np.minimum(1.0, s[:, 9] / 6.0),
            np.clip((s[:, 12] - 0.35) / 1.35, 0.0, 1.0),
            np.clip((s[:, 13] - 0.5) / 2.0, 0.0, 1.0),
            s[:, 19],
            np.clip(0.5 + 0.1 * s[:, 15], 0, 1),
            np.clip(0.5 + 0.07 * s[:, 16], 0, 1),
        ]
    )


importance = np.asarray([0.07, 0.10, 0.20, 0.18, 0.15, 0.09, 0.08, 0.04, 0.03, 0.04, 0.02, 0.0, 0.0], "f")


class Turn:
    def __init__(self, path, refit=False):
        z = weights(path, "turn-sync.npz", refit)
        self.u, self.s = z["u"], z["s"]
        self.layers = [
            (np.ascontiguousarray(z[f"w{l}"].transpose(0, 2, 1)), z[f"b{l}"][:, None, :]) for l in range(4)
        ]

    def raw(self, x):
        z = ((x - self.u) / self.s).clip(-5.0, 5.0)[None]
        for i, (w, b) in enumerate(self.layers):
            z = z @ w + b
            if i != 3:
                z = z / (1.0 + np.exp((-z).clip(-30, 30)))
        return 1.0 / (1.0 + np.exp((-z).clip(-30, 30)))

    def rank(self, o, heading, prev):
        candidates, x = camera(o, heading, prev)
        y = self.raw(x)
        v = y @ importance
        delta = v - v.mean(1, keepdims=True)
        return candidates, delta.mean(0), delta.std(0), y.mean(0)
