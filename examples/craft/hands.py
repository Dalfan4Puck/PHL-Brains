"""Read a carry in the skater's frame. Move one step of a human stroke."""

import numpy as np
from phl_brains import FIELDS
from . import weights


def inputs(z, pre, roll, keys):
    # Physical lengths, tangential speeds and target offsets in the player's moving frame.
    h = z[:, 10]
    r = z[:, 13]
    f = z[:, 14]
    omega = 30 * (pre[:, 0] * f - pre[:, 1] * r) * h
    a = z[:, 15] * h + 0.50
    b = z[:, 16] - 0.30
    c = z[:, 24] * h + 0.50
    d = z[:, 25] - 0.30
    u = z[:, 3] * h
    v = z[:, 4]
    px = (z[:, 19] - z[:, 3]) * h - omega * z[:, 16]
    pz = z[:, 20] - v + omega * z[:, 15] * h
    sx = (z[:, 27] - z[:, 3]) * h - omega * z[:, 25]
    sz = z[:, 28] - v + omega * z[:, 24] * h
    blade = np.arctan2(c, d)
    puck = np.arctan2(a, b)
    sl = np.hypot(c, d)
    pl = np.hypot(a, b)
    angle = np.degrees(blade)
    pitch = np.degrees(np.arccos(np.clip(sl / 2.5, 0, 1)))
    geo = np.stack([pitch, angle], 1)
    turn = keys[:, 0] * h
    stride = keys[:, 1]
    phi = np.arctan2(z[:, 30] * h, z[:, 31])
    # Intent classifier and hand motion share only present physical measurements.
    feat = [
        u,
        v,
        omega,
        omega * v,
        z[:, 2],
        z[:, 5],
        z[:, 6],
        z[:, 7],
        z[:, 8],
        turn,
        stride,
        keys[:, 2],
        keys[:, 3],
        keys[:, 4],
        a,
        b,
        c,
        d,
        sl,
        pl,
        blade,
        puck,
        angle,
        pitch,
        z[:, 26],
        z[:, 18],
        z[:, 21],
        z[:, 29],
        px,
        pz,
        sx,
        sz,
        px - sx,
        pz - sz,
        z[:, 19] * h,
        z[:, 20],
        z[:, 27] * h,
        z[:, 28],
        roll * h,
        c - a,
        d - b,
        sl - pl,
        np.sin(blade - puck),
        np.cos(blade - puck),
        np.hypot(px, pz),
        (a * px + b * pz) / np.maximum(pl, 0.35),
        (b * px - a * pz) / np.maximum(pl, 0.35),
        (c * sx + d * sz) / np.maximum(sl, 0.35),
        (d * sx - c * sz) / np.maximum(sl, 0.35),
        ((a - c) * (px - sx) + (b - d) * (pz - sz)) / np.maximum(0.1, z[:, 29]),
        np.sin(phi),
        np.cos(phi),
        np.minimum(z[:, 32], 25.0),
        np.minimum(z[:, 36], 5.0),
        z[:, 39],
        z[:, 37] * h,
        z[:, 38],
    ]
    for dt in (0.042, 0.11):
        pa, pb = a + dt * px, b + dt * pz
        ca, cb = c + dt * sx, d + dt * sz
        feat.extend(
            [
                np.hypot(pa, pb),
                np.arctan2(pa, pb) - blade,
                np.hypot(pa - ca, pb - cb),
                np.arctan2(pa, pb) - np.arctan2(ca, cb),
                np.hypot(ca, cb),
            ]
        )
    return np.column_stack(feat).astype("f"), geo.astype("f")


def predict(nets, x):
    out = []
    for d in nets:
        y = np.clip((x - d["mu"]) / d["sd"], -5, 5)
        for i in (0, 2, 4, 6):
            y = y @ d[f"{i}.weight"].T + d[f"{i}.bias"]
            if i < 6:
                y *= 1 / (1 + np.exp(-np.clip(y, -36, 36)))
        out.append(y.reshape(len(x), -1, 22))
    return np.stack(out)


def softmax(x):
    e = np.exp((x - x.max(-1, keepdims=True)).clip(-35.0, 0))
    return e / e.sum(-1, keepdims=True)


def value(pred, mode):
    logit = pred[..., 0]
    p = softmax(logit)
    change = pred[..., 12]  # puck displacement at 12 samples
    arc = pred[..., 16]  # measured lateral travel of puck
    if "sweep" in mode:
        logit = logit + 1.5 * np.abs(change) + 1.3 * arc
    if "wide" in mode:
        logit = logit + 2.25 * np.abs(change) + 2.1 * arc
    if "lively" in mode:
        logit = logit + 0.85 * np.abs(change) + 0.65 * arc
    return logit, p


def decide(pred, o, geo, prev, old, mode):
    # Three intents use the same actuation bounds. Blend only plausible adjacent
    # commands when uncertain, without toggling repeatedly between sides.
    logit, p = value(pred, mode)
    select = logit.argmax(1)
    valid = (old >= 0) & (old < logit.shape[1])
    i = np.arange(len(p))
    valid &= p[i, old.clip(0, logit.shape[1] - 1)] > 0.047
    select = np.where(valid, old, select)
    q = pred[i, select]
    mean = (pred * p[:, :, None]).sum(1)
    mix = 1.0 if "mean" in mode else 0.04 if "hard" in mode else 0.24
    q = (1 - mix) * q + mix * mean
    d = q[:, 1:3] * np.array([5.5, 7.5])
    future = q[:, 3:5] * np.array([9.0, 13.0])
    lead = 0.24 if "lead" in mode else 0.08 if "edge" in mode else 0.0
    boost = 1.11 if "snap" in mode else 1.0
    angles = geo + boost * (d + lead * (future - d))
    h = o[:, 10]
    probs = softmax(q[:, -3:])
    # Changes are sparse in the human traces. Include intent over ~100 ms when
    # deciding whether a measured roll tendency is strong enough to change now.
    r0 = prev[:, 0] * h
    seek = (probs[:, 2] - probs[:, 0]) + 0.23 * q[:, 7] + 0.085 * q[:, 8] + 0.05 * (q[:, 9] - r0 / 4)
    threshold = 0.13 if "roll" in mode else 0.32 if "calm" in mode else 0.204
    roll = prev[:, 0] + h * np.sign(seek) * (abs(seek) > threshold)
    target = np.column_stack([roll, angles[:, 0], angles[:, 1] * h])
    step = np.array([1.0, 11.5, 17.0])
    out = np.clip(prev + np.clip(target - prev, -step, step), [-4, -12, -92.5], [4, 70, 92.5])
    out[:, 0] = np.rint(out[:, 0])
    return out, select


class Hands:
    def __init__(self, mode="reach-lively-edge-calm"):
        self.mode = mode.split("-") if isinstance(mode, str) else mode
        self.nets = weights("reach")
        self.hold = 1 if "look" in self.mode else 11 if "full" in self.mode else 6

    def step(self, x, old, move, memory):
        z = np.array([[x[k] for k in FIELDS[:41]]], "f")
        roll = np.array([old[7]], "f")
        prev = np.array([[old[7], old[3], old[4]]])
        a, geo = inputs(z, np.array([old[:2]], "f"), roll, np.array([move[:5]], "f"))
        p = predict(self.nets, a).mean(0)
        i, age = map(int, memory)
        now = -1 if age <= 0 else i
        controls, index = decide(p, z, geo, prev, np.array([now]), self.mode)
        left = self.hold - 1 if age <= 0 or index[0] != i else age - 1
        return controls[0], (float(index[0]), float(left))
