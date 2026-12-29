"""Predict a shot after a moving exchange. No game state beyond the current sensors."""

import numpy as np
from examples.release import moving


def inputs(o, arms, spin):
    base = moving.inputs(o, arms, spin)
    # The same yaw can be a draw or a jab, depending on the moving shoulder,
    # current blade speed and rotation. Work in the eventual shot direction.
    s = np.where(o[:, 30] < o[:, 15], 1.0, -1.0).astype("f")
    dx = (o[:, 30] - o[:, 15]) * s
    dz = o[:, 31] - o[:, 16]
    phi = np.arctan2(dx, dz)
    vx = o[:, 19] * s
    vz = o[:, 20]
    depth = dx * s * o[:, 13] + dz * o[:, 14]
    toward = vx * s * o[:, 13] + vz * o[:, 14]
    az = dx * o[:, 14] - dz * o[:, 13] * s
    lat = vx * o[:, 14] - vz * o[:, 13] * s
    d = depth - 0.15 * toward
    a = az - 0.15 * lat
    half = 1.7191
    angle = np.arctan2(2 * half * d, d * d + a * a - half**2)
    v = spin * s
    px = o[:, 15] * s + 0.5 * s * o[:, 10]
    pz = o[:, 16] - 0.30
    bx = o[:, 24] * s + 0.5 * s * o[:, 10]
    bz = o[:, 25] - 0.30
    ox = px - bx
    oz = pz - bz
    ux = (o[:, 27] - o[:, 19]) * s
    uz = o[:, 28] - o[:, 20]
    bearing = np.arctan2(px, pz)
    c, sn = np.cos(bearing), np.sin(bearing)
    tclose = np.clip((ux * ox + uz * oz) / (ux * ux + uz * uz + 0.02), -0.2, 0.2)
    field = np.stack(
        [
            d,
            a,
            toward,
            lat,
            np.clip(angle, 0, 0.60),
            np.arctan2(dx - 0.15 * vx, dz - 0.15 * vz) - phi,
            vx * np.cos(phi) - vz * np.sin(phi),
            vx * np.sin(phi) + vz * np.cos(phi),
            (vx - o[:, 3] * s) * c - (vz - o[:, 4]) * sn - v * np.hypot(px, pz),
            ux * c - uz * sn,
            ux * sn + uz * c,
            tclose,
            np.hypot(ox - tclose * ux, oz - tclose * uz),
            (ox * ux + oz * uz) / np.maximum(0.1, o[:, 29]),
            np.hypot(px, pz) - np.hypot(bx, bz),
            np.hypot(bx, bz),
            np.arctan2(bx, bz) - bearing,
            o[:, 6] * o[:, 4],
            o[:, 5],
        ],
        1,
    )
    # Forecast the contact point at six instants in a rotating body frame.
    # Only the current motion request enters. No later skating labels.
    t = (np.arange(6, dtype="f") + 2.0) / 30
    turn = (0.75 * v + 0.25 * o[:, 152] * s * 1.25)[:, None] * t
    x = o[:, 15, None] * s[:, None] + (vx - o[:, 3] * s)[:, None] * t
    z = o[:, 16, None] + (vz - o[:, 4])[:, None] * t
    rx = x * np.cos(turn) - z * np.sin(turn) + 0.5 * (s * o[:, 10])[:, None]
    rz = x * np.sin(turn) + z * np.cos(turn) - 0.30
    predicted = np.arctan2(rx, rz)
    yaw = np.radians(arms[:, :, 1:7, 2] * s[:, None, None])
    contact = predicted[:, None] - yaw
    open_angle = predicted - (
        np.arctan2(dx[:, None] - t * vx[:, None], dz[:, None] - t * vz[:, None]) - turn
    )
    err = (open_angle - np.pi * 0.5)[:, None]
    close = np.exp(-0.5 * (contact / 0.25) ** 2)
    align = np.cos(contact - err)
    radius = np.hypot(rx, rz)
    hit = np.clip(np.cos(np.radians(arms[:, :, 1:7, 1])) * 2.50 - radius[:, None], -0.75, 0.75)
    pitch = np.diff(arms[:, :, :7, 1], axis=-1)
    rate = np.diff(arms[:, :, :7, 2], axis=-1) * s[:, None, None]
    feats = np.broadcast_to(field[:, None], base.shape[:2] + (field.shape[1],))
    return np.concatenate((base, feats, close * align, hit, rate * close, pitch * close), -1).astype("f")


def rank(pred, obs, paths, style=0):
    z = pred
    # Apply the same ranking penalty to consecutive large reversals at the
    # wrist. Treat contact power as useful only if the puck is on target.
    c = np.moveaxis(z, -1, 0)
    on, placed, fast = c[2:5]
    edge, up, quick, power = c[18], c[19], c[11], c[10]
    t, speed = c[22], c[23]
    val = (
        1.52 * on
        + 1.05 * placed
        + 1.40 * fast
        + 0.94 * power
        + 0.72 * quick
        + 0.6 * edge
        + 0.45 * up
        + 0.26 * c[14]
        + 0.28 * c[16]
        - 0.21 * c[17]
        - 0.19 * c[15]
        + 0.075 * np.clip(speed, -1, 1.5)
        - 0.062 * abs(t + 0.50)
        - 0.16 * np.maximum(c[26] - 1.5, 0)
    )
    if style == 1:
        val += 0.82 * power + 0.52 * placed + 0.2 * up
    if style == 2:
        val += 0.66 * fast + 0.43 * quick + 0.15 * on
    if style == 3:
        val = moving.value(z)
    score = val.mean(0) - 0.38 * val.std(0)
    prev = np.broadcast_to(obs[:, None, 159:160], paths.shape[:2] + (1,))
    yaw = np.diff(np.concatenate((prev, paths[:, :, :9, 2]), -1), axis=-1)
    change = (yaw[..., :-1] * yaw[..., 1:] < 0) * np.minimum(abs(yaw[..., :-1]), abs(yaw[..., 1:]))
    score -= 0.052 * np.maximum(change - 1.25, 0).sum(-1)
    return score


def pick(x, axes, previous, nets, style=0):
    obs = np.array([x[k] for k in moving.FIELDS], float)
    obs[157:] = previous
    spin = 30 * (axes[0] * x["attack_ahead"] - axes[1] * x["attack_right"])
    paths = moving.proposals(obs)
    r = inputs(obs[None].astype("f"), paths[None], np.array([spin], "f"))
    pred = moving.predict(r, nets)
    val = rank(pred, obs[None], paths[None], style)
    best = int(val[0].argmax())
    m = pred[:, 0, best].mean(0)
    return moving.Choice(
        best, paths[best], *map(float, (m[2], m[3], m[4], m[22] * 4 + 18, m[23] * 11 + 25))
    )
