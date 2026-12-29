from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.league_keeper_flight as window

D = {
    "tick": 0,
    "px": 1,
    "py": 2,
    "pz": 3,
    "vx": 4,
    "vy": 5,
    "vz": 6,
    "x": 7,
    "y": 8,
    "z": 9,
    "speedX": 10,
    "speedZ": 11,
    "yaw": 12,
    "faceX": 13,
    "faceZ": 14,
    "disabled": 15,
    "stamina": 16,
    "slide": 17,
    "side": 18,
    "stickX": 19,
    "stickY": 20,
    "stickZ": 21,
    "bladeX": 22,
    "bladeY": 23,
    "bladeZ": 24,
    "eta": 25,
    "slope": 26,
    "gate": 27,
    "height": 28,
    "error": 29,
    "orthogonal": 30,
    "orientation": 31,
    "transition": 32,
    "line": 33,
    "urgent": 34,
    "ordinary": 35,
    "away": 36,
    "close": 37,
    "climb": 38,
    "across": 39,
}

DIM = 104

LAG = 10

MODES = {
    "edge": (0.0, 0.0),
    "steadier": (0.035, 0.28),
    "safer": (0.05, 0.65),
    "narrow": (0.12, 0.43),
    "clear": (0.15, 0.84),
    "rare": (0.21, 1.05),
    "confident": (0.34, 1.5),
}

PULSE = (
    "present",
    "elapsed",
    "eta",
    "height",
    "orthogonal",
    "slope",
    "gate",
    "close",
    "vy",
    "drift",
    "vx",
    "forward",
    "deltaGate",
    "deltaError",
    "deltaHeight",
)

R = np.array([1, 4, 7, 10, 12, 13, 18, 19, 22, 26, 27, 29, 30, 39], dtype="<i8")

S = np.array(
    [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        35,
        36,
        37,
        38,
        39,
    ],
    dtype="<i8",
)

W = 4


def encode(history, controls):
    if not len(history):
        raise ValueError("Missing present puck")
    seq = np.asarray(history[-W:], "f").copy()
    if (
        seq.shape[1:] != (len(D),)
        or not np.isfinite(seq).all()
        or np.any(np.diff(seq[:, D["tick"]]) <= 0)
        or (controls.shape != (12,))
        or (abs(controls[11]) != 1)
        or (not np.isfinite(controls).all())
    ):
        raise ValueError("Expected dash")
    sign = controls[11]
    seq[:, R] *= sign
    now = seq[-1]
    q = lambda k: now[D[k]]
    if q("urgent") != 1 or not np.isclose(q("ordinary"), controls[3]):
        raise ValueError("Saved action changed")
    clock = q("tick")
    eta = min(q("eta"), 1.4)
    drift = eta * q("across")
    gap = q("orthogonal")
    arm = controls[8:10]
    if sign < 0:
        arm = arm[::-1]
    columns = [
        gap - drift,
        gap - 0.1 * q("across"),
        gap - 0.2 * q("across"),
        drift,
        abs(q("gate")),
        q("height") - q("py"),
        gap / max(0.12, eta),
        q("faceX") + q("slope") * q("faceZ"),
        q("x") + q("speedX") * eta,
        q("x") - q("gate"),
        q("error") - q("stickX"),
        q("vx") * q("speedX"),
        controls[1],
        controls[2],
        controls[4],
        controls[3],
        controls[0] * sign,
        *arm,
        controls[5] * sign,
        controls[10] * sign,
    ]
    earlier = np.zeros((W - 1, len(PULSE)), "f")
    for i, x in enumerate(seq[:-1][::-1]):
        h = lambda k: x[D[k]]
        age = clock - h("tick")
        if age > LAG:
            break
        earlier[i] = [
            1.0,
            age / 10.0,
            h("eta"),
            h("height"),
            h("orthogonal"),
            h("slope"),
            h("gate"),
            h("close"),
            h("vy"),
            h("across"),
            h("vx"),
            h("vz"),
            h("gate") - q("gate"),
            h("orthogonal") - gap,
            h("height") - q("height"),
        ]
    v = np.concatenate((now[S], np.asarray(columns, "f"), earlier.reshape(-1)))
    if v.shape != (DIM,) or not np.isfinite(v).all():
        raise ValueError("Unknown information")
    return v


class Brain(nn.Module):
    def forward(self, x):
        u = ((x - self.offset) / self.span).clamp(-4.0, 4.0) * self.mask
        return self.read(u) + self.skip(u)


@torch.inference_mode()
def predict(nets, x):
    if not nets or x.ndim != 2 or x.shape[1] != DIM:
        raise ValueError("Missing decision")
    v = torch.from_numpy(x)
    return np.stack([m(v).softmax(-1).numpy() for m in nets])


def select(p, mode):
    if (
        p.ndim != 3
        or p.shape[-1] != 4
        or (not np.isfinite(p).all())
        or np.any(p < 0)
        or (not np.allclose(p.sum(-1), 1.0, atol=1e-05))
    ):
        raise ValueError("Not a probability")
    benefit = p[:, :, 2] - p[:, :, 1]
    gain = benefit.mean(0)
    spread = benefit.std(0)
    if mode == "original":
        return (np.zeros_like(gain, bool), gain, spread)
    minimum, risk = MODES[mode]
    return (gain > minimum + risk * spread, gain, spread)


class Screen:
    """First eligible dash only. One instance per goalie."""

    def __init__(self, policy=None):
        self.policy = policy
        self.reset()

    def reset(self):
        self.history = deque(maxlen=W)
        self.done = False
        self.tick = -1
        self.record = None

    def decide(self, frame, k, u, t):
        if self.tick >= t or frame.b[k, 2] != 1 or u.shape != (12,):
            raise ValueError("One keeper per clock")
        self.tick = t
        if self.done:
            return u
        f, b = (frame.f, frame.b[k])
        if not window.relevant(f, b):
            return u
        seen = window.senses(f[None], b[None], u[None], np.array([t]))[0]
        self.history.append(seen)
        if not u[11]:
            return u
        self.done = True
        x = encode(list(self.history), u)
        release, score, deviation = (False, 0.0, 0.0) if self.policy is None else self.policy(x)
        self.record = (t, int(u[11]), bool(release), float(score), float(deviation), x)
        if not release:
            return u
        out = u.copy()
        out[11] = 0.0
        return out
