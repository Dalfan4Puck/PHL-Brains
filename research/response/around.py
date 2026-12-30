"""Blended proposals around a measured puck. The hand pivots relative to the turn, not a fixed clock."""

import numpy as np

from .recovery import hooks, propose


def flank(o):
    h = o[10]
    x = o[15] * h + 0.5
    z = o[16] - 0.30
    return ((o[24] * h + 0.50) * z - (o[25] - 0.30) * x) / max(0.3, np.hypot(x, z))


def clamp(p, orders):
    q = []
    for i in range(orders.shape[1]):
        p = np.clip(
            p + np.clip(orders[:, i] - p, [-1.0, -9.5, -16.8], [1.0, 9.5, 16.8]),
            [-4.0, -12.0, -92.5],
            [4.0, 70.0, 92.5],
        )
        q.append(p)
    ret = np.stack(q, 1).astype("f")
    ret[:, :, 0] = np.rint(ret[:, :, 0])
    return ret


def route(o, p, w, n, rng):
    h = o[10]
    x, z = o[15] * h, o[16]
    dx, dz = (o[19:21] - o[3:5]) * [h, 1.0]
    # Curve through the projected location, following a straight slide and a turning torso.
    t = np.linspace(1.0 / 30.0, 0.30, 9)[None]

    def uniform(a, b):
        return rng.uniform(a, b, (n, 1))

    slide = np.maximum(0.0, t * uniform(0.68, 1.11) + uniform(-0.03, 0.047))
    angle = w * h * slide * uniform(0.63, 1.17)
    c = np.cos(angle)
    s = np.sin(angle)
    tx = c * (x + dx * slide) - s * (z + dz * slide) + 0.50
    tz = s * (x + dx * slide) + c * (z + dz * slide) - 0.30
    R = np.maximum(0.60, np.hypot(tx, tz))
    # Draw the toe across the near or far end, or lift it over the puck.
    gap = flank(o)
    original = np.where(abs(gap) > 0.044, np.sign(gap), rng.choice([-1.0, 1.0], (n, 1)))
    sign = np.where(uniform(0.0, 1.0) < 0.88, -original, original)
    kind = uniform(0.0, 1.0)
    target = uniform(0.082, 0.214)
    length = uniform(0.066, 0.142)
    phase = np.clip(0.5 + (t - target * 0.62) / length, 0.0, 1.0)
    phase = phase**2 * (3.0 - 2.0 * phase)
    # Approach with the current blade on its measured side. No initial crossing force.
    offset = np.clip(gap, -0.43, 0.43) * (1.0 - phase) + sign * uniform(0.32, 0.66) * phase
    finish = np.clip((t - target - uniform(-0.02, 0.032)) / uniform(0.07, 0.13), 0.0, 1.0)
    offset -= sign * finish * uniform(0.11, 0.85)
    rise = np.clip((t + 0.014) / (target * 0.51), 0, 1) * np.clip(1.0 + (target - t) / (0.45 * target), 0, 1)
    offset = offset + uniform(-0.085, 0.085)
    edge = R + uniform(-0.23, 0.27)
    under = np.clip(R - uniform(0.54, 1.04), 0.84, 1.68)
    far = np.clip(R + uniform(0.54, 1.04), 1.72, 2.10)
    depth = edge * (1.0 - rise) + np.where(kind < 0.42, under, far) * rise
    pitch = np.degrees(np.arccos(np.clip(depth / 2.49, 0.342, 0.839)))
    pitch = np.where(kind > 0.66, pitch * (1.0 - rise) + uniform(13.0, 28.0) * rise, pitch)
    yaw = np.degrees(np.arctan2(tx, tz) + np.arctan2(offset, R)) * h
    roll = np.broadcast_to(rng.integers(-4, 5, size=(n, 1)), yaw.shape)
    return clamp(p, np.stack((roll, pitch, yaw), 2))


def moves(o, p, w, n, rng):
    # Include ordinary pushes and pulls as controls.
    a = propose(o, p, w, n // 4, rng)
    b = hooks(o, p, w, n // 8, rng)
    d = np.concatenate([a, b])
    d = np.concatenate([d, np.broadcast_to(d[:, -1:], (len(d), 3, 3))], axis=1)
    d[:, 6:] += np.arange(1, 4)[None, :, None] * rng.normal(size=(len(d), 1, 3)) * [0.0, 1.94, 4.27]
    d[0] = p
    return np.concatenate([clamp(p, d), route(o, p, w, n - len(d), rng)])
