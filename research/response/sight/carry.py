"""Limit a human skating prior to established carries with room to turn."""

import numpy as np
from . import weights
from .race import Guard
from .touch import Pressure
from ..recovery import velocity
from .pace import eye


class Intent:
    def __init__(self, file, refit=False):
        z = weights(file, "pace1.npz", refit)
        self.mu, self.sd, self.scale = z["mu"], z["sd"], z["scale"]
        self.layers = [(z[f"w{i}"].copy(), z[f"b{i}"][:, None, :]) for i in range(4)]

    def __call__(self, o, spin):
        a = ((eye(o, spin) - self.mu) / self.sd).clip(-5.0, 5.0)
        for i, (w, b) in enumerate(self.layers):
            a = a @ w + b
            if i < 3:
                a /= 1 + np.exp((-a).clip(-20.0, 20.0))
        logits = a.reshape(-1, 15, 30).mean(0)
        p = np.exp((logits[:, 0] - logits[:, 0].max()) * 0.91)
        p = p / p.sum()
        release = 1 / (1 + np.exp(-logits[:, -1].clip(-18.0, 18.0)))
        trajectory = (logits[:, 1:-1] * self.scale).reshape(15, 4, 7)
        return p, trajectory, release


def compare(o, path, net, spin):
    t, x, z, s, c, r, f, w = path
    h = o[10]
    p, pose, shot = net(o, spin)
    turn = h * np.arctan2(s, c)
    vr = h * (c * r + s * f - o[3])
    vf = c * f - s * r - o[4]
    possible = np.stack([turn, vr, vf], 2).transpose(1, 0, 2)
    e = (possible[:, None] - pose[None, :, :, :3]) / np.array(
        [[0.079, 0.68, 0.85], [0.149, 0.89, 1.14], [0.20, 1.07, 1.45], [0.245, 1.32, 1.7]]
    )
    dist = (np.sqrt(1.0 + e**2) - 1.0).sum(3) @ np.array([0.31, 0.33, 0.24, 0.12])
    p = p * (1.0 + shot * 1.45)
    prob = p[None] * np.exp(-1.67 * dist)
    fit = np.log(np.sum(prob, 1) + 1e-6)
    return fit - fit.max()


class Follow(Guard):
    delay = 16

    def __init__(self, base, w, refit=False):
        super().__init__(base, w, refit)
        self.intent = Intent(w / "pace1.npz", refit)
        self.clear_carry()

    def clear_carry(self):
        self.reading = np.zeros(6)
        self.track = []
        self.age = 0
        self.since = 10

    def reset(self):
        super().reset()
        self.clear_carry()

    def observe_control(self, o):
        # Learn a route on an established carry, keeping the approach and first catch intact.
        now, _, last, expected, other, rival = self.reading
        self.since = 0 if now > 0.5 or last > 0.53 else self.since + 1
        if self.since >= 3 or o[29] > 1.1 or other > 0.50 or o[18] > 0.35:
            self.age = 0
        elif now > 0.5 or last > 0.53:
            self.age += 1

    def choose(self, o, heading, old, u, logits):
        self.spin = velocity(o, heading)
        self.observe_control(o)
        super().choose(o, heading, old, u, logits)

    def approach(self, o, carrier, merit, risk, path, flight):
        score = super().approach(o, carrier, merit, risk, path, flight)
        own, hit, recent, future, them, rival = self.reading
        if self.age < self.delay or o[32] > 36.0 or o[31] > 0.77 * o[32] or o[2] < 2.7:
            return score
        if not carrier or recent < 0.54 or own < 0.67 or o[17] > 3.2 or o[36] < 1.65 or o[82] < 1.22:
            return score
        fit = compare(o, path, self.intent, self.spin)
        # Likelihood is a limited prior. The original collision cost and physical reach still apply.
        alpha = (
            0.76
            * np.clip((min(recent, own) - 0.44) / 0.42, 0.0, 1.0)
            * np.clip((o[36] - 1.65) / 2.6, 0.0, 1.0)
        )
        # Downweight alternatives that project a drop in speed.
        speed = np.hypot(path[5], path[6])
        loss = np.maximum(0.0, min(5.6, o[2]) - 0.35 - speed[-1])
        weight = np.clip((0.78 - o[31] / max(0.1, o[32])) / 0.6, 0.0, 1.0)
        bonus = weight * alpha * (fit.clip(-1.75, 0.0) - 0.35 * loss)
        initial = int(score.argmax())
        final = int((score + bonus).argmax())
        self.track.append(
            (
                o[0],
                o[32],
                o[29],
                own,
                initial // 2,
                final // 2,
                bonus[initial],
                bonus[final],
                fit.max() - fit.min(),
            )
        )
        return score + bonus


class Guide(Pressure):
    def update_carrier(self, estimate):
        self.pupil.base.reading = estimate
