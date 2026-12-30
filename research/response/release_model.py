"""Learn the complete release, including the draw and acceleration through the puck."""

import numpy as np

from .flight import predict
from .rotating import core as early

AT = (2, 4, 6, 9, 12)


def features(o, p, u, bank, w):
    # Each path is already clipped to the actuator limits. Estimate where its
    # blade crosses a freely sliding puck and feed the motion into the ensemble.
    bank = bank.astype("f", copy=False)
    start = early(o, p, u, bank)
    h = o[:, 10]
    spin = h * w
    x, z = o[:, 15] * h, o[:, 16]
    vx, vz = o[:, 19] * h, o[:, 20]
    sx, sz = o[:, 3] * h, o[:, 4]
    bx, bz = o[:, 24] * h, o[:, 25]
    by = o[:, 26]
    phase = np.rint(o[:, 0] * 30).astype(int)
    out = [spin, spin * z, spin * x, vx - sx - spin * z, vz - sz + spin * x]
    tau = 0.0
    px, pz = x, z
    for j in range(10):
        step = np.where((phase + j) % 3 == 1, 0.04, 0.03)
        tau = tau + step
        ang = spin * tau
        a, b = np.cos(ang), np.sin(ang)
        drag = tau * (1.0 - 0.148 * tau)
        X = x + vx * drag - sx * tau
        Z = z + vz * drag - sz * tau
        tx = a * X - b * Z
        tz = b * X + a * Z
        roll = bank[:, j, 0] * h
        pitch = np.deg2rad(bank[:, j, 1])
        yaw = np.deg2rad(bank[:, j, 2]) * h
        R = 2.49 * np.cos(pitch)
        qx = R * np.sin(yaw) - 0.50
        qz = R * np.cos(yaw) + 0.30
        qy = np.maximum(0.025, 1.35 - 2.49 * np.sin(pitch))
        # Sweep of the rigid blade during this interval, not just an endpoint.
        ux, uz = qx - bx - (tx - px), qz - bz - (tz - pz)
        rx, rz = px - bx, pz - bz
        closest = np.clip((rx * ux + rz * uz) / (ux * ux + uz * uz + 0.0003), 0.0, 1.0)
        gap = np.hypot(rx - closest * ux, rz - closest * uz)
        high = by + (qy - by) * closest - o[:, 18]
        hit = np.exp(-4.7 * gap**2 - 11.0 * high**2)
        nx = np.sin(yaw)
        nz = np.cos(yaw)
        sweep = ux * nz - uz * nx
        if j > 2:
            out.extend(
                [
                    roll,
                    pitch,
                    yaw,
                    qx,
                    qz,
                    qy,
                    gap,
                    high,
                    rx * nz - rz * nx,
                    rx * nx + rz * nz,
                    sweep,
                    ux * nx + uz * nz,
                ]
            )
        out.extend([hit, ux * hit, uz * hit, sweep * roll * hit, (qy - by) * hit])
        bx, bz, by, px, pz = qx, qz, qy, tx, tz
    return np.column_stack([start, *out]).astype("f")


def infer(weights, o, p, u, bank, spin):
    def full(v):
        return np.broadcast_to(v, (len(bank), len(v)))

    x = features(full(o), full(p), full(u), bank, spin)
    y = predict(weights, x)
    return y.reshape(len(y), len(bank), len(AT), 6)


def measured(o, p, u, bank, w, k, current, last):
    # Rink directions expressed in the original torso axes, with either grip supported.
    h = o[:, 10]
    spin = w * h
    v, f, up, y, x, z = current.T
    dv, df, du, dy, dx, dz = (current - last).T
    rw = o[:, 3] * h
    fw = o[:, 4]
    br = o[:, 24] * h
    bz = o[:, 25]
    q = o[:, 15] * h
    r = o[:, 16]
    px = x + q
    pz = z + r
    phase = np.rint(30 * o[:, 0]).astype(int) % 3
    length = np.hypot(v, f).clip(0.5)
    out = [
        k,
        phase,
        h * o[:, 19],
        o[:, 20],
        o[:, 21],
        o[:, 18],
        q,
        r,
        br,
        bz,
        o[:, 26],
        o[:, 27] * h,
        o[:, 28],
        rw,
        fw,
        spin,
        o[:, 5],
        o[:, 6],
        o[:, 7],
        o[:, 8],
        p[:, 0] * h,
        p[:, 1],
        p[:, 2] * h,
        u[:, 0] * h,
        *u[:, 1:].T,
        v,
        f,
        up,
        y,
        x,
        z,
        dv,
        df,
        du,
        dy,
        dx,
        dz,
        px,
        pz,
        length,
        v / length,
        f / length,
        (dv * f - df * v) / length,
        (dv * v + df * f) / length,
    ]
    act = np.concatenate([p[:, None], bank], 1)
    a = np.arange(len(bank))
    oldx = oldz = None

    t = np.zeros_like(v)
    for j in range(6):
        t += np.where((phase + j) % 3 == 1, 0.04, 0.03) * (j < k)
    tx = px - rw * t
    tz = pz - fw * t
    rx = rw - v
    rz = fw - f

    def arm(d):
        roll, angle, yaw = d.T
        yaw = np.deg2rad(yaw) * h
        pitch = np.deg2rad(angle)
        radius = 2.49 * np.cos(pitch)
        armx = radius * np.sin(yaw) - 0.50
        armz = radius * np.cos(yaw) + 0.30
        height = np.maximum(0.023, 1.35 - 2.49 * np.sin(pitch))
        return roll * h, angle, yaw, armx, armz, height

    for j in (-2, -1, 0, 1, 2, 3, 4, 5, 6):
        a0 = act[a, (k + j).clip(0, 12)]
        roll, ang, yaw, sx, sz, high = arm(a0)
        delay = (t + j / 30.0).clip(0.0)
        b = np.cos(spin * delay)
        c = np.sin(spin * delay)
        X = tx - rx * j / 30.0
        Z = tz - rz * j / 30.0
        X, Z = b * X - c * Z, c * X + b * Z
        dr = X - sx
        df = Z - sz
        nx, nz = np.sin(yaw), np.cos(yaw)
        cross = dr * nz - df * nx
        radial = dr * nx + df * nz
        if oldx is not None:
            arc = (sx - oldx) * nz - (sz - oldz) * nx
            depth = (sx - oldx) * nx + (sz - oldz) * nz
            strike = np.exp(-4.2 * (cross**2 + radial**2) - 11.0 * (high - y) ** 2)
            out += [
                roll,
                ang,
                yaw,
                cross,
                radial,
                sx,
                sz,
                high,
                arc,
                depth,
                strike,
                arc * strike,
                depth * strike,
                roll * strike,
            ]
        oldx, oldz = sx, sz
    return np.column_stack(out).astype("f")
