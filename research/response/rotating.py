"""Predict contact, displacement and relative velocity in the rotating skater frame."""

import numpy as np

from . import flight as model
from .flight import predict as raw


def core(o, p, u, bank):
    core = model.features(o, p, u, bank)
    h = o[:, 10]
    # Quantities relative to the current shaft. For a quick sweep the travel
    # along the tangent matters much more than just the angle or the gap.
    x = o[:, 15] * h + 0.50
    z = o[:, 16] - 0.30
    y = o[:, 18]
    tip = o[:, 24] * h + 0.50
    far = o[:, 25] - 0.30
    high = o[:, 26]
    rx, vz = h * (o[:, 19] - o[:, 3]), o[:, 20] - o[:, 4]
    out = []
    phase = np.rint(30 * o[:, 0]).astype(int)
    span = 0.0
    for j in range(3):
        t = np.where((phase + j) % 3 == 1, 0.04, 0.03)
        span = span + t
        roll = bank[:, j, 0] * h
        pitch = np.deg2rad(bank[:, j, 1])
        yaw = h * np.deg2rad(bank[:, j, 2])
        radius = 2.49 * np.cos(pitch)
        X = radius * np.sin(yaw)
        Z = radius * np.cos(yaw)
        H = np.maximum(0.03, 1.35 - 2.49 * np.sin(pitch))
        r0 = np.hypot(tip, far).clip(0.2)
        nx = tip / r0
        nz = far / r0
        dx = X - tip
        dz = Z - far
        px = x + rx * (span - t) - tip
        pz = z + vz * (span - t) - far
        du = dx - rx * t
        dv = dz - vz * t
        crossing = np.clip((px * du + pz * dv) / (du**2 + dv**2 + 0.0001), 0.0, 1.0)
        lateral = px * nz - pz * nx
        radial = px * nx + pz * nz
        arc = du * nz - dv * nx
        thrust = du * nx + dv * nz
        moment = np.hypot(px - crossing * du, pz - crossing * dv)
        depth = high + (H - high) * crossing - y
        gap = np.hypot(moment, depth)
        touch = np.exp(-4.2 * moment**2 - 13.0 * depth**2)
        out.extend(
            (
                lateral,
                radial,
                arc,
                thrust,
                lateral * arc,
                radial * thrust,
                moment,
                depth,
                crossing,
                gap,
                touch,
                arc * touch,
                thrust * touch,
                arc * roll,
                arc * roll * touch,
                arc * nz * touch,
                -arc * nx * touch,
                H,
            )
        )
        tip, far, high = X, Z, H
    return np.column_stack([core, *out]).astype("f")


def features(o, p, u, bank, omega):
    seq = core(o, p, u, bank)
    h = o[:, 10]
    spin = h * omega
    x = o[:, 15] * h
    z = o[:, 16]
    vx = (o[:, 19] - o[:, 3]) * h
    vz = o[:, 20] - o[:, 4]
    tx = o[:, 24] * h
    tz = o[:, 25]
    phase = np.rint(30 * o[:, 0]).astype("i4")
    out = [spin, spin * z, spin * x, vx - z * spin, vz + x * spin]
    t = 0.0
    for j in range(bank.shape[1]):
        t = t + np.where((phase + j) % 3 == 1, 0.04, 0.03)
        a = np.clip(spin * t, -0.92, 0.92)
        ca, sa = np.cos(a), np.sin(a)
        px = ca * (x + t * vx) - sa * (z + t * vz)
        pz = sa * (x + t * vx) + ca * (z + t * vz)
        pitch = np.deg2rad(bank[:, j, 1])
        radius = 2.49 * np.cos(pitch)
        yaw = h * np.deg2rad(bank[:, j, 2])
        dx, dz = np.sin(yaw), np.cos(yaw)
        bx = radius * dx - 0.50
        bz = radius * dz + 0.30
        height = np.maximum(0.03, 1.35 - 2.49 * np.sin(pitch))
        lateral = (px - bx) * dz - (pz - bz) * dx
        normal = (px - bx) * dx + (pz - bz) * dz
        arc = (bx - tx) * dz - (bz - tz) * dx
        depth = (bx - tx) * dx + (bz - tz) * dz
        dist = np.hypot(lateral, normal)
        likely = np.exp(-5.4 * dist**2 - 14.0 * height**2)
        out.extend([px, pz, lateral, normal, dist, likely, arc * likely, depth * likely])
        if j >= 3:
            out.extend([h * bank[:, j, 0], bank[:, j, 1], h * bank[:, j, 2], arc, depth, bx, bz, height])
        tx, tz = bx, bz
    return np.column_stack([seq, *out]).astype("f")


def predict(w, x):
    y = raw(w, x)
    y[:, :, :6] = 1.0 / (1.0 + np.exp(-y[:, :, :6].clip(-30.0, 30.0)))
    y[:, :, -1] = 1.0 / (1.0 + np.exp(-y[:, :, -1].clip(-30.0, 30.0)))
    return y
