"""Predict the next wrist request from a destination and the observed movement."""

import math
import numpy as np
from phl_brains import FIELDS
from examples.craft import hands
from examples.craft.forward import bound
from . import weights


def inputs(x, goal, steps):
    t = np.asarray(steps, dtype="f")
    px = x[:, 14]
    pz = x[:, 15]
    bx = x[:, 16]
    bz = x[:, 17]
    qx, qz, ex, ez = goal.T
    dx = qx - px
    dz = qz - pz
    ux = 30 * dx / t
    uz = 30 * dz / t
    hx = bx - px
    hz = bz - pz
    fx = ex - qx
    fz = ez - qz
    r = np.hypot(qx, qz)
    end = np.hypot(ex, ez)
    target = np.arctan2(qx, qz)
    tip = np.arctan2(ex, ez)
    rel = target - x[:, 21]
    brel = tip - x[:, 20]
    reach = r - x[:, 19]
    roll = np.arctan2(x[:, 50], x[:, 51])
    radius = np.maximum(x[:, 19], 0.26)
    forward = (dx * px + dz * pz) / radius
    side = (dx * pz - dz * px) / radius
    n = np.maximum(0.35, np.hypot(dx, dz))
    return np.column_stack(
        [
            x,
            goal,
            t,
            dx,
            dz,
            ux,
            uz,
            ex - bx,
            ez - bz,
            fx,
            fz,
            r,
            end,
            target,
            tip,
            rel,
            brel,
            reach,
            end - x[:, 18],
            tip - target,
            ux - x[:, 28],
            uz - x[:, 29],
            ux - x[:, 30],
            uz - x[:, 31],
            np.hypot(dx, dz),
            np.hypot(fx, fz),
            forward,
            side,
            30.0 * side / t,
            30.0 * forward / t,
            (hx * dx + hz * dz) / n,
            (hx * dz - hz * dx) / n,
            (fx * dx + fz * dz) / n,
            (fx * dz - fz * dx) / n,
            x[:, 2] * side,
            x[:, 2] * reach,
            roll * side,
            x[:, 1] * forward,
            x[:, 1] * side,
            ux * hx,
            uz * hz,
            x[:, 13] * side,
            x[:, 9] * side,
            target - roll,
            px * qz - pz * qx,
            ex * qz - ez * qx,
        ]
    ).astype("f")


def forecast(nets, x):
    out = []
    for d in nets:
        a = np.clip((x - d["mu"]) / d["sd"], -5.0, 5.0)
        for j in [0, 2, 4, 6]:
            a = a @ d[f"{j}.weight"].T + d[f"{j}.bias"]
            if j < 6:
                a *= 1.0 / (1.0 + np.exp(-np.clip(a, -35, 35)))
        out.append(a)
    return np.stack(out)


def destination(x, side, remain, features):
    """Place the receiving face behind the puck near the end of a loaded stroke."""
    h = x["hand"]
    t = np.clip(remain / 30.0, 0.17, 0.46)
    angle = math.atan2(
        h * (x["goal.right"] - x["puck.right"] - t * x["puck.vr"]),
        x["goal.ahead"] - x["puck.ahead"] - t * x["puck.vf"],
    )
    spin = features[2]
    turn = float(np.clip((0.58 * spin + 0.42 * features[9] * 1.28) * t, -0.42, 0.42))
    target = float(np.clip((angle - turn) + side * 1.48, -1.18, 1.17))
    if target * side < 0.21:
        target = side * 0.21
    orient = float(np.clip(target + side * 0.17, -1.37, 1.37))
    rad = 1.84
    blade = rad + 0.065
    return np.array(
        [
            [
                rad * math.sin(target),
                rad * math.cos(target),
                blade * math.sin(orient),
                blade * math.cos(orient),
            ]
        ],
        "f",
    )


class Load:
    def __init__(self):
        self.nets = weights("load")

    def step(self, x, h, move, signed, remain):
        z = np.array([[x[k] for k in FIELDS[:41]]], "f")
        v, geo = hands.inputs(z, np.array([h[:2]], "f"), np.array([h[7]], "f"), np.array([move[:5]], "f"))
        target = destination(x, signed, remain, v[0])
        q = inputs(v, target, np.asarray([max(6, remain)], "f"))
        a = forecast(self.nets, q).mean(0)[0]
        angles = a[:2] * [5.0, 7.0]
        cmd = geo[0] + angles + 0.22 * (a[2:4] * [7.0, 10.0] - angles)
        p = hands.softmax(a[None, 31:])[0]
        inc = p[2] - p[0] + 0.22 * a[9] + 0.09 * a[10]
        r = h[7] + x["hand"] * np.sign(inc) * (abs(inc) > 0.34)
        return bound(np.array([h[7], h[3], h[4]]), np.asarray([r, cmd[0], x["hand"] * cmd[1]]))
