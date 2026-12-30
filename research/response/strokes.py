"""Wrist paths in the player’s current frame. All suggestions pass through per-step limits."""

import numpy as np

from phl_brains.ctu.geometry import NET


def travel(p, desired):
    seq = []
    prior = p
    for k in range(desired.shape[1]):
        a = prior + np.clip(desired[:, k] - prior, [-1, -13.99, -26.99], [1, 13.99, 26.99])
        a = np.clip(a, [-4, -12, -92.5], [4, 70, 92.5])
        a[:, 0] = np.rint(a[:, 0])
        seq.append(a)
        prior = a
    return np.stack(seq, 1).astype("f")


def teacher_menu(o, p, num, rng, teacher):
    """Propose scaled strokes near this relative pose. The model can also build a new one."""
    h = o[10]
    hand = np.array([h, 1.0, h])
    state = teacher["state"]
    x, y = o[15:17] * [h, 1.0]
    gx, gz = o[30:32] * [h, 1.0]
    direction = np.arctan2(gx - x, gz - y)
    a = teacher["direction"]
    diff = state[:, :8] - o[[15, 16, 19, 20, 3, 4, 24, 25]] * [h, 1.0, h, 1.0, h, 1.0, h, 1.0]
    cost = np.sum((diff / [0.60, 0.55, 5.0, 5.0, 3.0, 4.0, 0.55, 0.65]) ** 2, 1)
    cost += 4.1 * (1 - np.cos(a - direction))
    offsets = p * hand - teacher["prev"]
    cost += np.sum((offsets / [5.0, 21.0, 36.0]) ** 2, 1)
    order = np.argsort(cost)
    ix = np.resize(order[: min(len(order), 36)], num)
    offsets = offsets[ix]
    speeds = rng.uniform(0.75, 1.25, (num, 1, 1))
    frac = np.maximum(0.0, 1.0 - np.arange(12)[None, :, None] / rng.uniform(2.0, 11.0, (num, 1, 1)))
    frac[::4] = 0.0
    frac[1::4] = 1.0
    out = (teacher["plan"][ix] - teacher["prev"][ix, None]) * speeds + teacher["prev"][ix, None]
    out += frac * offsets[:, None]
    out[::4] = teacher["plan"][ix[::4]]
    return travel(p, out * hand)


def tracks(o, p, spin, n, rng):
    # Estimate a point on the path of the free puck at the contact time.
    h = o[10]
    x, z = o[15:17]
    vx, vz = o[19:21]
    sx, sz = o[3:5]
    a, b = o[13:15]
    px = o[11] + b * x - a * z
    pz = o[12] + a * x + b * z
    # Accept incoming drift. If the puck is rolling with the blade, include
    # alternatives that catch it, pull it inside and then accelerate forward.
    beat = rng.uniform(1.15, 7.7, (n, 1))
    beat[: n // 5] = rng.uniform(0.9, 2.8, (n // 5, 1))
    delay = rng.uniform(-0.012, 0.043, (n, 1))
    t = (beat + 1.0) / 30.0 + delay
    stride = rng.uniform(0.7, 1.03, (n, 1))
    xx = x + (vx - 0.14 * t * vx - sx) * t * stride
    zz = z + (vz - 0.14 * t * vz - sz) * t * stride
    w = np.clip(spin * t, -0.7, 0.7)
    ca, sa = np.cos(w), np.sin(w)
    gx = -px + rng.uniform(-1.24, 1.24, (n, 1))
    gz = NET - pz
    ax = gx * b + gz * a
    az = gz * b - gx * a
    norm = np.hypot(ax, az).clip(0.1)
    # Select a velocity relative to the skating body, adjusting for how
    # hard the puck is already sliding across the desired direction.
    amp = rng.uniform(15.0, 33.0, (n, 1))
    carry = rng.uniform(-0.12, 1.15, (n, 1))
    impulse_x = amp * ax / norm - (1.0 - carry) * sx - carry * vx
    impulse_z = amp * az / norm - (1.0 - carry) * sz - carry * vz
    yaw = np.arctan2(impulse_x, impulse_z) - w + rng.normal(0.0, 0.21, (n, 1))
    across, ahead = np.sin(yaw), np.cos(yaw)
    tix = np.arange(12)[None, :] - beat
    speed = rng.uniform(0.32, 0.87, (n, 1))
    d = np.clip(tix * speed, -rng.uniform(0.34, 1.3, (n, 1)), rng.uniform(0.31, 1.32, (n, 1)))
    d += rng.uniform(-0.32, 0.06, (n, 1))
    # A slight curve changes the part of the blade which meets the puck.
    r = rng.uniform(-0.245, 0.245, (n, 1)) + np.minimum(1.0, (tix / 2.5) ** 2) * rng.uniform(
        -0.57, 0.57, (n, 1)
    )
    X = xx * ca - zz * sa + d * across + r * ahead + 0.50 * h
    Z = zz * ca + xx * sa + d * ahead - r * across - 0.30
    reach = np.hypot(X, Z)
    angle = np.degrees(np.arctan2(X, Z))
    high = rng.uniform(0.0, 17.0, (n, 1))
    pitch = np.degrees(np.arccos(np.clip(reach / 2.49, 0.34, 0.838)))
    pitch += rng.normal(0.0, 2.0, (n, 1)) - high * np.clip((tix + 0.7) / 2.0, 0.0, 1.0)
    boost = rng.uniform(-0.45, 1.32, (n, 1))
    roll = rng.integers(-4, 5, (n, 1)) + boost * np.tanh(tix)
    return travel(p, np.stack([roll, pitch, angle], 2))
