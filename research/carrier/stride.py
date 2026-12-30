"""Imitate short human skating decisions that lead to a moving reception."""

from pathlib import Path
import numpy as np


def actions():
    i = np.arange(72, dtype="i4")
    return np.stack([i // 24 - 1, i // 8 % 3 - 1, i // 4 % 2, i // 2 % 2, i % 2], axis=1).astype("f")


MOTORS = actions()


def encode(u):
    a, b, c, d, e = u.T.astype("i4")
    return ((a + 1) * 3 + b + 1) * 8 + c * 4 + d * 2 + e


def features(o, heading):
    """All lateral quantities reflected to the blade hand, including spin and wall."""
    hand = o[:, 10]
    r = o[:, 15] * hand
    z = o[:, 16]
    vr = o[:, 3] * hand
    vz = o[:, 4]
    du = o[:, 19] * hand - vr
    dv = o[:, 20] - vz
    spin = (heading[:, 0] * o[:, 14] - heading[:, 1] * o[:, 13]) * 30 * hand
    x = [
        o[:, 2],
        vr,
        vz,
        spin,
        o[:, 5],
        *o[:, 6:9].T,
        r,
        z,
        o[:, 17],
        o[:, 18],
        du,
        dv,
        o[:, 22],
        o[:, 23],
        o[:, 24] * hand,
        o[:, 25],
        o[:, 26],
        o[:, 29],
        o[:, 30] * hand,
        o[:, 31],
        o[:, 32],
        o[:, 13] * hand,
        o[:, 14],
        o[:, 11] * hand,
        o[:, 12],
        o[:, 36],
        o[:, 37] * hand,
        o[:, 38],
        o[:, 39],
        o[:, 40],
        np.exp(-o[:, 32] / 7),
        np.exp(-o[:, 35] / 7),
        np.exp(-o[:, 36] / 4),
    ]
    for t in (0.0, 0.10, 0.25, 0.48):
        px = r + t * du
        pz = z + t * dv
        s = np.sin(t * spin)
        c = np.cos(t * spin)
        a, b = px * c - pz * s + 0.50, px * s + pz * c - 0.30
        den = np.maximum(0.18, np.hypot(a, b))
        x.extend((a, b, a / den, b / den, den))
        x.append(o[:, 36] - t * o[:, 39])
    return np.column_stack(x).astype("f")


def load(path):
    with np.load(Path(path), allow_pickle=False) as z:
        values = {k: z[k] for k in z}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid skate model")
    return values


def predict(d, x):
    z = np.clip((x - d["mean"]) / d["sd"], -5.0, 5.0)
    for j in range(4):
        z = z @ d[f"w{j}"] + d[f"b{j}"]
        if j < 3:
            z = z / (1.0 + np.exp(-z.clip(-36, 36)))
    return z.mean(0)


class Stride:
    """Consider human recovery actions while keeping the original route as an option."""

    def __init__(self, path):
        self.model = load(path)
        self.reset()

    def reset(self):
        self.age = 0
        self.prior = None
        self.last = None
        self.heading = None
        self.changes = 0

    def step(self, o, action, release):
        heading = self.heading
        self.heading = o[13:15].copy()
        if heading is None or release or o[9] or o[18] > 0.6 or o[17] > 5.0 or o[2] > 5.8:
            self.age = 0
            self.last = action[:5].copy()
            return
        # Human windows are four decisions long. Revisit safety every time.
        if self.age <= 0:
            self.prior = self.rank(o, heading, action)
            self.age = 4
        self.age -= 1
        if self.prior is not None and not (o[36] < 0.83 and o[39] > 0.45):
            self.changes += int(not np.array_equal(action[:5], self.prior))
            action[:5] = self.prior
        self.last = action[:5].copy()

    def rank(self, o, heading, action):
        v = predict(self.model, features(o[None], heading[None]))[0].reshape(5, 72)
        logit, held, moving, pace, territory = v
        h = o[10]
        choices = MOTORS.copy()
        choices[:, 0] *= h
        base = np.flatnonzero(np.all(choices == action[:5], axis=1))[0]
        from .meet import evaluate, project

        paths = project(o, heading, self.last, choices)
        future = evaluate(o, paths)
        human = (logit - logit.max()).clip(-6.0, 0.0)
        # The dominant human decision is often another frame of the same stop.
        # Use that as a weak prior and compare the measured alternatives in motion.
        confidence = np.exp(np.minimum(human * 0.45, 0.0))
        learned = (0.5 * held + 0.65 * moving + 0.18 * pace + 0.12 * territory).clip(-0.1, 1.5)
        score = future + 0.095 * human + 0.45 * confidence * learned
        if self.last is not None:
            score -= np.abs(choices - self.last) @ np.array([0.045, 0.05, 0.02, 0.03, 0.03])
        score[base] += 0.21
        chosen = int(np.argmax(score))
        return None if chosen == base else choices[chosen]
