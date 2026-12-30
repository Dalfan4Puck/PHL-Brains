"""Choose a target from human carries rather than the previous stick pose."""

from pathlib import Path

import numpy as np


def read(o, heading):
    # One player, both hands. Exclude the blade coordinates and old targets.
    h = o[:, 10]
    r = o[:, 15] * h
    f = o[:, 16]
    w = 30.0 * (heading[:, 0] * o[:, 14] - heading[:, 1] * o[:, 13]) * h
    u = h * o[:, 3]
    v = o[:, 4]
    vr = o[:, 19] * h - u - w * f
    vf = o[:, 20] - v + w * r
    fields = [
        r,
        f,
        vr,
        vf,
        o[:, 2],
        o[:, 5],
        o[:, 18],
        o[:, 22],
        o[:, 21],
        o[:, 23],
        u,
        v,
        w,
        o[:, 6],
        o[:, 7],
        o[:, 8],
        o[:, 30] * h,
        o[:, 31],
        o[:, 32],
        o[:, 36],
        o[:, 37] * h,
        o[:, 38],
        o[:, 39],
        o[:, 13] * h,
        o[:, 14],
        w * r,
        w * f,
        np.hypot(r + 0.5, f - 0.30),
    ]
    for dt in (0.08, 0.21, 0.34):
        x, z = r + dt * vr, f + dt * vf
        fields.extend([x, z, np.hypot(x + 0.5, z - 0.30), np.sin(np.arctan2(x + 0.5, z - 0.30))])
    return np.stack(fields, -1).astype("f")


def load(path):
    with np.load(Path(path), allow_pickle=False) as z:
        values = {k: z[k] for k in z}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid skate model")
    return values


def predict(d, x):
    z = np.clip((x - d["mean"]) / d["sd"], -5.0, 5.0)
    for j in range(4):
        z = z @ d[f"w{j}"] + d[f"b{j}"]
        if j < 3:
            z = z / (1.0 + np.exp(-z.clip(-36, 36)))
    return z.mean(0)


def choose(model, o, heading):
    # No blade pose or wrist command is supplied to the human intent model.
    x = read(o[None], heading[None])
    f = predict(model, x).reshape(9, 5)
    now = x[0, :2]
    h = o[10]
    future = f[:, 1:3]
    distance = np.linalg.norm(future - now, axis=1)
    logp = f[:, 0] - f[:, 0].max()
    origin = np.linalg.norm(future + [0.5, -0.3], axis=1)
    radius = np.maximum(0.0, origin - 2.22) + np.maximum(0.0, 0.88 - origin)
    merit = logp * 0.57 + np.minimum(1.27, distance) * 1.20
    merit -= 1.25 * radius + 0.61 * abs(future[:, 1] - 1.75) + 0.26 * abs(future[:, 0])
    # Keep the puck beyond a challenging blade in tight quarters.
    if 0.1 < o[82] < 4.6:
        blade = o[86:88] * [h, 1.0]
        danger = np.linalg.norm(future - blade, axis=1)
        merit -= 1.8 * np.exp(-0.7 * danger**2)
    merit[logp < -4.0] = -np.inf
    top = f[int(merit.argmax())]
    return top[1:3].copy()
