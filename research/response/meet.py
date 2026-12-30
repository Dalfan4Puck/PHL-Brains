"""Potential puck receptions and the learned residual from free puck motion to contact."""

import numpy as np

from .around import clamp
from .course import project
from .edge import disk
from .flight import features as basic
from .together import prediction


def relation(o, heading, old, options):
    # Extrapolate the skater and puck into the same moving coordinate system.
    T, X, Z, S, C, R, F, W = project(o, heading, old, options)[:, ::2].transpose(2, 0, 1)
    px, pz, vx, vz, high, up = disk(o, T)
    h = o[10]
    dx, dz = px - X, pz - Z
    return np.stack(
        (
            T,
            h * (dx * C - dz * S),
            dx * S + dz * C,
            h * (vx * C - vz * S - R),
            vx * S + vz * C - F,
            h * W,
            R * h,
            F,
            high,
            up,
        ),
        -1,
    ).transpose(1, 0, 2)


def plans(o, p, options, paths, w, n, rng):
    """Candidate positions for a real near-side and far-side reception at different amounts of give."""
    h = o[10]
    count = n * len(options)

    def vary(a, b):
        return rng.uniform(a, b, (count, 1))

    q = paths[:, :3]
    tq = q[0, :, 0]
    t = (np.cumsum(np.where((np.arange(9) + round(o[0] * 30)) % 3 == 1, 0.04, 0.03)))[None]
    lead = vary(-0.039, 0.095)
    # Reach where the puck will pass the blade, then cushion the contact.
    T = np.maximum(0.0, t + lead)

    def loc(start, idx):
        a = np.repeat(q[:, :, idx], n, 0)
        b = start + np.minimum(1.0, T / tq[0]) * (a[:, 0:1] - start)
        for i in range(2):
            b += np.clip((T - tq[i]) / (tq[i + 1] - tq[i]), 0.0, 1.0) * (a[:, i + 1 : i + 2] - a[:, i : i + 1])
        return b

    X = loc(h * o[15], 1)
    Z = loc(o[16], 2)
    # Vary how much the blade draws the puck into the pocket after arrival.
    crossing = vary(0.055, 0.245)
    fraction = np.clip((t - crossing) / vary(0.06, 0.19), 0.0, 1.0) * vary(-0.07, 0.94)
    X = X * (1.0 - fraction) + fraction * vary(-1.12, 0.84)
    Z = Z * (1.0 - fraction) + fraction * vary(1.23, 2.09)
    normal = vary(-0.30, 0.28)
    side = vary(-0.39, 0.39) + vary(-0.48, 0.48) * np.clip((t - crossing) / 0.11, -1.0, 1.0)
    # Keep one soft direct approach and the current wrist as anchors on each line.
    side[::n] = 0.0
    normal[::n] = 0.0
    radius = np.hypot(X + 0.50, Z - 0.30).clip(0.16)
    yaw = h * np.rad2deg(np.arctan2(X + 0.50, Z - 0.30) + np.arctan2(side, radius))
    pitch = np.rad2deg(np.arccos(np.clip((radius + normal) / 2.49, 0.345, 0.835)))
    roll = np.broadcast_to(rng.integers(-4, 5, (count, 1)), pitch.shape)
    bank = np.stack([roll, pitch, yaw], 2)
    if n >= 3:
        bank[1::n] = p
    return clamp(p, bank)


def free(o, paths):
    x, z, dx, dz, w, _r, _f, _high, _up = np.moveaxis(paths[:, :3, 1:], -1, 0)
    # Relative to the skater at 0.30 s. End of the second segment is at 0.26 or 0.27 s.
    part = (0.30 - paths[:, 1, 0]) / (paths[:, 2, 0] - paths[:, 1, 0])

    def mix(q):
        return q[:, 1] + part * (q[:, 2] - q[:, 1])

    X, Z, V, F, W = mix(x), mix(z), mix(dx), mix(dz), mix(w)
    return X, Z, V, F, W, V - W * Z, F + W * X


def features(o, p, u, bank, omega, paths):
    seq = basic(o, p, u, bank)
    h = o[:, 10]
    spin = h * omega
    start = np.column_stack(
        (
            np.zeros(len(o)),
            o[:, 15] * h,
            o[:, 16],
            (o[:, 19] - o[:, 3]) * h,
            o[:, 20] - o[:, 4],
            spin,
            o[:, 3] * h,
            o[:, 4],
            o[:, 18],
            o[:, 21],
        )
    )
    step = np.concatenate((start[:, None], paths[:, :3]), axis=1)
    t = 0.0
    fields = [
        spin,
        spin * o[:, 16],
        spin * h * o[:, 15],
        o[:, 36],
        o[:, 37] * h,
        o[:, 38],
        o[:, 39],
    ]
    oldx = o[:, 24] * h
    oldz = o[:, 25]
    lastx = o[:, 15] * h
    lastz = o[:, 16]
    phase = np.rint(30 * o[:, 0]).astype("i4")
    for i in range(9):
        t = t + np.where((phase + i) % 3 == 1, 0.04, 0.03)
        k = i // 4
        a = step[:, k]
        b = step[:, k + 1]
        ratio = ((t - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None]
        at = a + (b - a) * ratio
        _, x, z, vx, vz, w, sr, sf, height, _up = at.T
        dx = vx - w * z
        dz = vz + w * x
        pitch = np.deg2rad(bank[:, i, 1])
        yaw = h * np.deg2rad(bank[:, i, 2])
        S = np.sin(yaw)
        C = np.cos(yaw)
        radius = 2.49 * np.cos(pitch)
        bx = radius * S - 0.5
        bz = radius * C + 0.30
        side = (x - bx) * C - (z - bz) * S
        radial = (x - bx) * S + (z - bz) * C
        drift = dx * C - dz * S
        slide = dx * S + dz * C
        dh = height - np.maximum(0.03, 1.35 - 2.49 * np.sin(pitch))
        # Closest point along the relative motion, also when the puck crosses in a single decision.
        qx = lastx - oldx
        qz = lastz - oldz
        qdx = x - bx - qx
        qdz = z - bz - qz
        f = np.clip(-(qx * qdx + qz * qdz) / (0.0008 + qdx * qdx + qdz * qdz), 0.0, 1.0)
        gap = np.hypot(qx + f * qdx, qz + f * qdz)
        nearby = np.exp(-4.4 * gap**2 - 13.0 * dh**2)
        cross = qdx * C - qdz * S
        plunge = qdx * S + qdz * C
        fields.extend(
            [
                side,
                radial,
                dh,
                gap,
                cross,
                plunge,
                nearby,
                nearby * cross,
                nearby * plunge,
                nearby * drift,
                nearby * slide,
            ]
        )
        if i in (2, 5, 8):
            fields.extend([bank[:, i, 0] * h, pitch, yaw, x, z, bx, bz, w, sr, sf, dx, dz])
        oldx, oldz, lastx, lastz = bx, bz, x, z
    return np.column_stack((seq, *fields)).astype("f")


def predict(w, x, o, paths):
    y = prediction(w, x)
    for j, value in zip((8, 9, 10, 11, 19, 17, 18), free(o, paths), strict=True):
        y[..., j] += value
    return y
