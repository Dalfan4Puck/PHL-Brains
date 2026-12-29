"""Five short forecasts from state and proposed commands. Inference uses NumPy only."""

import numpy as np


def position_features(o, spin):
    speed, vr, vf, stam, sprint, ctrl, brake = o[:, 2:9].T
    px, pz, pd, ph, pr, pf = o[:, 15:21].T
    sx, sz, sh, sr, sf, gap = o[:, 24:30].T
    r, f = o[:, 13:15].T
    x, z = o[:, 11:13].T
    wr, wf = o[:, 37:39].T
    wall = o[:, 36]
    close = o[:, 39]
    gr, gf, gd = o[:, 30:33].T
    hand = o[:, 10]
    angle = np.arctan2(gr, gf)
    forward = vr * r + vf * f
    across = vr * f - vf * r
    near = 40.25924 - z
    due = vr * gr / np.maximum(gd, 0.01) + vf * gf / np.maximum(gd, 0.01)
    return np.column_stack(
        [
            speed,
            vr,
            vf,
            spin,
            stam,
            sprint,
            ctrl,
            brake,
            hand,
            px,
            pz,
            pd,
            ph,
            pr,
            pf,
            pr - vr - spin * pz,
            pf - vf + spin * px,
            sx,
            sz,
            sh,
            sr - vr - spin * sz,
            sf - vf + spin * sx,
            gap,
            px - sx,
            pz - sz,
            np.hypot(pr - vr, pf - vf),
            angle,
            np.cos(angle),
            np.sin(angle),
            gr,
            gf,
            gd,
            wall,
            wr,
            wf,
            close,
            np.clip(wall - 0.6 * close, -5, 10),
            np.clip(wall - 1.20 * close, -5, 10),
            np.minimum(wall, 4),
            x,
            z,
            r,
            f,
            forward,
            across,
            due,
            near,
            np.minimum(near, 12.0),
            np.sign(x) * across,
            np.hypot(x, near - 6.0),
            np.arctan2(x, near),
            np.arctan2(gr - r * 7.0, gf - f * 7.0),
            np.clip(heading(angle, spin), -1.8, 1.8),
            np.hypot(x + across, near - forward),
            np.abs(spin),
            o[:, 40],
        ]
    ).astype("f")


def heading(a, w):
    return np.arctan2(np.sin(a - 0.4 * w), np.cos(a - 0.4 * w))


def likely_paths(d, x):
    a = np.clip((x - d["mu"]) / d["sd"], -5.0, 5.0)
    for j in (0, 2, 4):
        a = a @ d[f"{j}.weight"].T + d[f"{j}.bias"]
        if j < 4:
            a *= 1.0 / (1.0 + np.exp(-np.clip(a, -35, 35)))
    return a


def encode(q, buttons, phase):
    # q is lateral and forward speed, spin rate, charge, last five buttons.
    p = phase.astype(int) % 3
    late = buttons[:, 1:] - buttons[:, :-1]
    transitions = buttons[:, 0] - q[:, 4:]
    return np.column_stack(
        [
            q,
            np.eye(3, dtype="f")[p],
            buttons.reshape(len(q), 20),
            np.abs(q[:, 0]),
            np.abs(q[:, 2]),
            np.hypot(q[:, 0], q[:, 1]),
            q[:, 0] * q[:, 2],
            q[:, 1] * q[:, 2],
            q[:, 2] * q[:, 6],
            buttons.mean(1),
            transitions,
            late.sum(1),
            q[:, 2, None] * buttons[:, 0, [0, 2, 3]],
            q[:, 0, None] * buttons[:, 0, [0, 3]],
        ]
    ).astype("f")


def velocity_change(nets, x):
    pred = []
    for d in nets:
        z = np.clip((x - d["mu"]) / d["sd"], -6.0, 6.0)
        for i in [0, 2, 4]:
            z = z @ d[f"{i}.weight"].T + d[f"{i}.bias"]
            if i < 4:
                z *= 1.0 / (1.0 + np.exp(-z.clip(-30.0, 30.0)))
        pred.append(z * d["scale"])
    return np.stack(pred)


def update(nets, q, p, u):
    y = velocity_change(nets, encode(q, u, p)).mean(0)
    dt = np.where(p % 3 == 1, 0.14, 0.13).astype("f")
    a = q[:, 2] * dt + y[:, 3] * 0.1
    delta = q[:, :2] * dt[:, None] + 0.10 * y[:, 4:6]
    s, c = np.sin(a), np.cos(a)
    vr = q[:, 0] + y[:, 0]
    vf = q[:, 1] + y[:, 1]
    now = np.column_stack(
        [
            vr * c - vf * s,
            vf * c + vr * s,
            (q[:, 2] + y[:, 2]).clip(-5.6, 5.6),
            (q[:, 3] + y[:, 6]).clip(0, 1),
            u[:, -1],
        ]
    ).astype("f")
    return now, delta, a


def factors(o, spin, old, keys):
    # Same local frame on both sides. Normalize the stick hand.
    h = o[:, 10]
    f = o[:, 3] * h
    speed = o[:, 4]
    px = o[:, 15] * h
    pz = o[:, 16]
    sx = o[:, 24] * h
    sz = o[:, 25]
    turn = spin * h
    heading = np.arctan2(o[:, 30] * h, o[:, 31])
    vr = o[:, 19] * h
    vf = o[:, 20]
    dx = vr - f - turn * pz
    dz = vf - speed + turn * px
    a = keys.copy()
    a[:, :, 0] *= h[:, None]
    change = a[:, 1:] - a[:, :-1]
    front = a[:, :4].mean(1)
    mid = a[:, 4:8].mean(1)
    tail = a[:, 8:].mean(1)
    prev = old.copy()
    prev[:, 0] *= h
    prev[:, 5] *= h
    prev[:, 7] *= h
    pivot = np.column_stack([np.mean(a[:, k : k + 3, 0], axis=1) for k in range(0, 12, 3)])
    base = [
        o[:, 2],
        f,
        speed,
        turn,
        abs(turn),
        prev,
        o[:, 5:9],
        px,
        pz,
        sx,
        sz,
        o[:, 18],
        o[:, 21],
        o[:, 26],
        o[:, 29],
        vr,
        vf,
        vr - f,
        vf - speed,
        dx,
        dz,
        o[:, 27] * h - f - turn * sz,
        o[:, 28] - speed + turn * sx,
        px - sx,
        pz - sz,
        np.hypot(dx, dz),
        np.hypot(px + 0.50, pz - 0.30),
        np.hypot(sx + 0.5, sz - 0.30),
        np.arctan2(px + 0.5, pz - 0.30),
        np.arctan2(sx + 0.5, sz - 0.30),
        px * turn,
        pz * turn,
        dx * px,
        dz * pz,
        np.minimum(o[:, 36], 7.0),
        o[:, 37] * h,
        o[:, 38],
        o[:, 39],
        np.minimum(o[:, 36] - 0.4 * o[:, 39], 5.0),
        o[:, 40],
        front,
        mid,
        tail,
        a[:, 0],
        change.sum(1),
        abs(change).sum(1),
        pivot,
        (front[:, 0] - turn * 0.4),
        front[:, 0] * dx,
        front[:, 0] * px,
        mid[:, 0] * px,
        mid[:, 0] * dx,
        front[:, 0] * turn,
        (front[:, 0] * pz),
        front[:, 0] * speed,
        front[:, 1] * dz,
        front[:, 1] * pz,
        front[:, 2] * dz,
        np.cos(heading),
        np.sin(heading),
        np.minimum(o[:, 32], 24),
    ]
    for t in [0.12, 0.28]:
        xx = px + dx * t
        zz = pz + dz * t
        base.extend([xx, zz, np.hypot(xx + 0.5, zz - 0.3), np.arctan2(xx + 0.5, zz - 0.3)])
    return np.column_stack(base).astype("f")


def retention(nets, x):
    outputs = []
    for d in nets:
        z = np.clip((x - d["mu"]) / d["sd"], -5.0, 5.0)
        for i in (0, 2, 4, 6):
            z = z @ d[f"{i}.weight"].T + d[f"{i}.bias"]
            if i < 6:
                z *= 1 / (1 + np.exp(-np.clip(z, -30.0, 30.0)))
        z[:, :10] = 1 / (1 + np.exp(-np.clip(z[:, :10], -30.0, 30.0)))
        outputs.append(z)
    return np.stack(outputs)


def consequences(nets, x):
    out = []
    for d in nets:
        a = np.clip((x - d["mu"]) / d["sd"], -6.0, 6.0)
        for j in [0, 2, 4, 6]:
            a = a @ d[f"{j}.weight"].T + d[f"{j}.bias"]
            if j < 6:
                a /= 1 + np.exp(-a.clip(-33.0, 33.0))
        a[:, :16] = 1.0 / (1.0 + np.exp(-a[:, :16].clip(-33.0, 33.0)))
        out.append(a)
    return np.stack(out)
