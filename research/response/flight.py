"""Predict the physical effect of short, relative wrist inputs at 30 Hz."""

import numpy as np


def features(o, p, u, c):
    # A mirror about the body axis makes either grip see the same dynamics.
    h = o[:, 10]
    x = o[:, 15] * h
    f = o[:, 16]
    vx = o[:, 19] * h
    vf = o[:, 20]
    br = o[:, 24] * h
    bf = o[:, 25]
    dr = vx - o[:, 27] * h
    df = vf - o[:, 28]
    dx = x - br
    dz = f - bf
    phase = np.rint(o[:, 0] * 30).astype("i4") % 3
    eta = np.choose(phase, [0.03, 0.04, 0.03])
    out = [
        x,
        f,
        o[:, 18],
        o[:, 2],
        o[:, 3] * h,
        o[:, 4],
        o[:, 5],
        o[:, 6],
        o[:, 7],
        o[:, 8],
        vx,
        vf,
        o[:, 21],
        o[:, 22],
        o[:, 23],
        br,
        bf,
        o[:, 26],
        dr,
        df,
        dx,
        dz,
        o[:, 29],
        p[:, 0] * h,
        p[:, 1],
        p[:, 2] * h,
        eta,
        phase == 0,
        phase == 1,
        phase == 2,
        u[:, 0] * h,
        *u[:, 1:].T,
        dr * dx + df * dz,
        dr * dz - df * dx,
        np.hypot(0.5 + x, f - 0.3),
        np.arctan2(x + 0.5, f - 0.30),
        o[:, 27] * h,
        o[:, 28],
        dx + dr * eta,
        dz + df * eta,
    ]
    # Resolve the velocity of the commanded blade into puck-normal and tangent directions.
    ref = p
    bx, bz = br, bf
    for i in range(3):
        row = c[:, i]
        a, b = (row[:, 1:] - ref[:, 1:]).T
        rad = np.deg2rad(row[:, 1])
        yaw = h * np.deg2rad(row[:, 2])
        reach = 2.5 * np.cos(rad)
        tx = reach * np.sin(yaw) - 0.50
        tz = reach * np.cos(yaw) + 0.30
        ux, uz = tx - bx, tz - bz
        rx, rz = x - bx, f - bz
        normal = ux * rx + uz * rz
        result = ux * rz - uz * rx
        out.extend(
            [
                *[(row[:, 0] - ref[:, 0]) * h, a, b * h],
                row[:, 0] * h,
                row[:, 1],
                row[:, 2] * h,
                ux,
                uz,
                normal,
                result,
                x - tx,
                f - tz,
                np.hypot(x - tx, f - tz),
                np.hypot(ux, uz),
                np.maximum(1.5 - 2.5 * np.sin(rad), 0.03),
            ]
        )
        bx, bz, ref = tx, tz, row
    return np.column_stack(out).astype("f")


def draw(prev, n=768):
    rng = np.random.default_rng(3753)
    p = np.broadcast_to(prev, (n, 3)).copy()
    q = []
    for i in range(3):
        draw = rng.uniform([-1.5, -13, -26.8], [1.5, 13, 26.8], (n, 3))
        if i == 0:
            draw[:, 2] = rng.uniform(2, 26.8, n) * rng.choice(
                [-1.0, 1.0], n, p=[0.8, 0.2] if prev[2] > 0 else [0.2, 0.8]
            )
        draw[:, 0] = np.rint(draw[:, 0])
        p = np.clip(p + draw, [-4, -25, -92.5], [4, 80, 92.5])
        q.append(p)
    return np.stack(q, 1).astype("f")


def load(path):
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    if not all(np.isfinite(v).all() for v in d.values()):
        raise ValueError("non-finite weights")
    return d


def predict(d, x):
    z = ((x - d["mean"]) / d["sd"]).clip(-5.0, 5.0)
    for i in range(4):
        z = z @ d["w" + str(i)] + d["b" + str(i)]
        if i != 3:
            z = z / (1 + np.exp(-z.clip(-28.0, 28.0)))
    return z * d["units"]


def sample_actions(prev, n, rng):
    # The first increment chooses a direction. Match a smooth speed change for the next two.
    delta = rng.uniform([-1.49, -13.7, -26.8], [1.49, 13.7, 26.8], (n, 3))
    trend = rng.uniform([-1.4, -12.0, -22.0], [1.4, 12.0, 22.0], (n, 3))
    component = np.arange(n) % 4
    v = rng.choice([-1.0, 1.0], n)
    power = component == 1
    delta[power, 2] = v[power] * rng.uniform(15, 26.9, power.sum())
    delta[component == 2, 2] *= 0.37
    p = prev.copy()
    stream = []
    for j in range(3):
        d = delta * (1.0 - 0.26 * j) + (0.52 * j) * trend
        d[component == 0] = rng.uniform(
            [-1.49, -13.9, -26.85], [1.49, 13.9, 26.85], ((component == 0).sum(), 3)
        )
        d[:, 0] = np.round(d[:, 0])
        p = np.clip(
            p + np.clip(d, [-1.0, -13.9, -26.9], [1.0, 13.9, 26.9]), [-4.0, -12.0, -92.5], [4.0, 70.0, 92.5]
        )
        stream.append(p)
    return np.stack(stream, 1).astype("f")
