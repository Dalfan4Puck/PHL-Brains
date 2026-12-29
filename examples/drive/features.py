"""Forecast the puck relative to a moving stick, using only the current observation.

Both handednesses and shooting directions share a canonical swing plane. The
head estimates contact, speed, time, projected placement and combinations of
those events. Training labels are separate from features used on the ice.
"""

import numpy as np
from examples.pulse import release


def signs(o):
    return np.where(o[..., 30] < o[..., 15], 1.0, -1.0).astype("f")


def ballistic(z, u, s, omega):
    # Derive moving-frame features looking ahead to contact. Body frame normalized
    # toward the attacking blade face selected by the original swing.
    h = z[:, 10] * s
    px = z[:, 15] * s + 0.50 * h
    pz = z[:, 16] - 0.30
    bx = z[:, 24] * s + 0.50 * h
    bz = z[:, 25] - 0.30
    vx = z[:, 19] * s
    vz = z[:, 20]
    speed = z[:, 22]
    rvx = (z[:, 19] - z[:, 3]) * s - omega * z[:, 16]
    rvz = z[:, 20] - z[:, 4] + omega * z[:, 15] * s
    bvx = (z[:, 27] - z[:, 3]) * s - omega * z[:, 25]
    bvz = z[:, 28] - z[:, 4] + omega * z[:, 24] * s
    gx = (z[:, 30] - z[:, 15]) * s
    gz = z[:, 31] - z[:, 16]
    pr = np.hypot(px, pz)
    br = np.hypot(bx, bz)
    aim = np.arctan2(gx, gz)
    theta = np.arctan2(px, pz)
    blade = np.arctan2(bx, bz)
    c = np.cos(theta)
    r = np.sin(theta)
    along = rvx * r + rvz * c
    lat = rvx * c - rvz * r
    db = bx - px
    dz = bz - pz
    gap = np.hypot(db, dz)
    tclose = ((px - bx) * (bvx - rvx) + (pz - bz) * (bvz - rvz)) / (
        0.05 + (bvx - rvx) ** 2 + (bvz - rvz) ** 2
    )
    key = u[:, :8].copy()
    key[:, :, 0] *= s[:, None]
    key[:, :, 2] *= s[:, None]
    a = np.deg2rad(key[:, :, 2])
    L = 2.5 * np.cos(np.deg2rad(key[:, :, 1]))
    pitch = np.rad2deg(np.arccos(np.minimum(1, br / 2.5)))
    space = np.arctan2(3.4382 * (z[:, 13] * s * gx + z[:, 14] * gz), gx**2 + gz**2 - 1.7191**2)
    val = [
        px,
        pz,
        pr,
        bx,
        bz,
        br,
        br - pr,
        db,
        dz,
        db * r + dz * c,
        db * c - dz * r,
        gap,
        np.clip(tclose, -0.20, 0.20),
        theta,
        blade,
        aim,
        theta - aim,
        blade - theta,
        blade - aim,
        space,
        z[:, 26],
        z[:, 18],
        z[:, 21],
        z[:, 29],
        h,
        z[:, 3] * s,
        z[:, 4],
        z[:, 2],
        z[:, 5],
        z[:, 13] * s,
        z[:, 14],
        z[:, 32],
        omega,
        omega * speed,
        vx,
        vz,
        speed,
        rvx,
        rvz,
        bvx,
        bvz,
        lat,
        along,
        bvx * r + bvz * c,
        bvx * c - bvz * r,
        lat / np.maximum(pr, 0.25),
        vx * np.cos(aim) - vz * np.sin(aim),
        vz * np.cos(aim) + vx * np.sin(aim),
        a[:, 1] - blade,
        a[:, 2] - blade,
        pitch,
        key[:, 1, 1] - pitch,
        key[:, 2, 1] - pitch,
        (bvx - rvx) * db + (bvz - rvz) * dz,
    ]
    axes = key[:, :7].reshape(len(z), -1)
    deriv = np.diff(key, axis=1).reshape(len(z), -1)
    val.extend([axes, deriv])
    # Ask where the puck would be relative to the command for the next five steps across requests three through seven.
    t = np.arange(1, 6, dtype="f")[None, :] / 30.0
    dt = omega[:, None] * t
    x = z[:, 15, None] * s[:, None] + (z[:, 19, None] - z[:, 3, None]) * s[:, None] * t
    f = z[:, 16, None] + (z[:, 20, None] - z[:, 4, None]) * t
    p = x * np.cos(dt) - f * np.sin(dt) + 0.5 * h[:, None]
    q = x * np.sin(dt) + f * np.cos(dt) - 0.30
    bearing = np.arctan2(p, q)
    goal = np.arctan2(gx[:, None] - vx[:, None] * t, gz[:, None] - vz[:, None] * t) - dt
    radius = np.hypot(p, q)
    yaw = a[:, 2:7]
    ax = L[:, 2:7] * np.sin(yaw)
    az = L[:, 2:7] * np.cos(yaw)
    da = ax - p
    dd = az - q
    uptake = np.cos(yaw - bearing)
    close = np.exp(
        -0.5 * np.minimum(25.0, ((yaw - bearing) / 0.31) ** 2 + ((L[:, 2:7] - radius) / 0.42) ** 2)
    )
    dy = np.diff(a[:, 1:7], axis=1)
    dl = np.diff(L[:, 1:7], axis=1)
    attack = (bearing - goal) - np.pi * 0.5
    arc = (yaw - bearing) * np.maximum(radius, 1)
    val.extend(
        [
            radius,
            arc,
            yaw - bearing,
            L[:, 2:7] - radius,
            uptake,
            da,
            dd,
            dy,
            dl,
            np.sin(attack),
            np.cos(attack),
            close,
            close * (-dy * radius + dl * np.sin(attack)),
            close * key[:, 2:7, 0],
            np.hypot(da, dd),
            da * np.sin(goal) + dd * np.cos(goal),
            da * np.cos(goal) - dd * np.sin(goal),
        ]
    )
    return np.column_stack(val).astype("f")


def features(o, arms, spin):
    n, k = arms.shape[:2]
    q = np.repeat(o, k, axis=0)
    u = arms.reshape(n * k, 13, 3)
    s = signs(q)
    omega = np.repeat(spin, k) * s
    v = ballistic(q, u, s, omega)
    current = release.inputs(o, arms, spin).reshape(n * k, -1)
    phase = np.rint(q[:, 0] * 30) % 3
    clock = np.column_stack([phase == 0, phase == 1, phase == 2, q[:, 154]])
    # Distance to the puck and the relative velocity of the blade across its path.
    step = np.arange(1, 8, dtype="f")[None]
    t = np.rint((phase[:, None] + step) * 10.0 / 3) - np.rint(phase[:, None] * 10.0 / 3)
    sec = t * 0.01
    rot = omega[:, None] * sec
    x = q[:, 15, None] + sec * (q[:, 19, None] - q[:, 3, None])
    z = q[:, 16, None] + sec * (q[:, 20, None] - q[:, 4, None])
    dx = x * s[:, None] * np.cos(rot) - z * np.sin(rot) + 0.5 * (q[:, 10] * s)[:, None]
    dz = x * s[:, None] * np.sin(rot) + z * np.cos(rot) - 0.30
    aim = (
        np.arctan2(
            (q[:, 30, None] - q[:, 15, None] - q[:, 19, None] * sec) * s[:, None],
            q[:, 31, None] - q[:, 16, None] - q[:, 20, None] * sec,
        )
        - rot
    )
    a = np.deg2rad(u[:, :7, 2]) * s[:, None]
    r = 2.50 * np.cos(np.deg2rad(u[:, :7, 1]))
    bx, bz = r * np.sin(a), r * np.cos(a)
    gx = bx - dx
    gz = bz - dz
    rel = np.hypot(gx, gz)
    forward = gx * np.sin(aim) + gz * np.cos(aim)
    lateral = gx * np.cos(aim) - gz * np.sin(aim)
    cross = forward[:, 1:] - forward[:, :-1]
    mind = np.exp(-0.5 * np.minimum(20, (rel / 0.53) ** 2))
    centered = np.column_stack(
        [
            lateral,
            forward,
            mind,
            cross,
            cross * mind[:, :-1],
            np.diff(lateral, axis=1) * mind[:, 1:],
            np.diff(r, axis=1),
            (np.arctan2(dx, dz) - aim) - np.pi * 0.5,
        ]
    )
    return np.column_stack([v, current, clock, centered]).astype("f").reshape(n, k, -1)
