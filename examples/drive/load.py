"""Predict three moments of a carry and choose a feasible shooting side."""

import numpy as np
from examples.craft import hands, contact
from phl_brains import FIELDS
from . import weights


def predict(nets, x):
    out = []
    for d in nets:
        y = np.clip((x - d["mu"]) / d["sd"], -5, 5)
        for i in (0, 2, 4, 6):
            y = y @ d[f"{i}.weight"].T + d[f"{i}.bias"]
            if i < 6:
                y *= 1 / (1 + np.exp(-np.clip(y, -37, 37)))
        out.append(y.reshape(len(x), -1, 40))
    return np.stack(out)


def ranking(d, z, spin):
    # Future outcomes projected over approx. 133, 267 and 400 ms.
    coords = d[..., 19:37].reshape(*d.shape[:-1], 3, 6)
    a, r, _, clean, right, left = np.moveaxis(coords, -1, 0)
    t = np.asarray([0.133, 0.267, 0.4])
    h = z[:, 10, None]
    turn = spin[:, None] * t
    gx = h * (z[:, 30, None] - z[:, 15, None] - z[:, 19, None] * t)
    gz = z[:, 31, None] - z[:, 16, None] - z[:, 20, None] * t
    goal = np.arctan2(gx, gz) - turn * 0.72
    # User-relative so that both handednesses can use forehand or backhand.
    # A useful windup has a blade behind the puck on the outer side.
    side = np.where(goal < 0, 1, -1)
    diff = (a - goal[None, :, None]) * side[None, :, None]
    behind = np.where(side[None, :, None] > 0, right, left)
    setup = np.exp(-0.5 * ((diff - 1.38) / 0.39) ** 2 - 0.5 * (r / 0.64) ** 2)
    present = setup * (0.32 + 0.34 * clean.clip(0, 1) + 0.86 * behind.clip(0, 1))
    advance = np.clip(diff, -1.0, 1.35)
    interest = (present + 0.14 * advance) * np.array([0.90, 1.0, 1.0])
    useful = 0.55 * interest.max(-1) + 0.45 * interest.mean(-1)
    shot = useful.mean(0) - 0.52 * useful.std(0)
    z0 = d.mean(0)
    p = hands.softmax(z0[..., 0])
    val = z0[..., 0] + 0.73 * np.abs(z0[..., 12]) + 1.34 * z0[..., 16] + 0.25 * z0[..., 18]
    return val + 7.8 * shot, p


class Wind:
    def __init__(self):
        self.nets = weights("draw")
        self.hold = 7

    def step(self, x, old, move, memory):
        z = np.array([[x[k] for k in FIELDS[:41]]], "f")
        a, geo = hands.inputs(z, np.array([old[:2]], "f"), np.array([old[7]], "f"), np.array([move[:5]], "f"))
        pred = predict(self.nets, a)
        i, age = map(int, memory)
        v, pr = ranking(pred, z, a[:, 2])
        m = pred.mean(0)
        q = m[..., :22].copy()
        q[..., -3:] = m[..., -3:]
        old_ok = age > 0 and pr[0, i] > 0.035
        if old_ok:
            v[0, i] += 1.58
        valid = pr > 0.017
        intent = int(np.argmax(np.where(valid, v, -1.0e8)))
        prev = np.array([[old[7], old[3], old[4]]])
        # Preserve the selected stroke over several decisions unless the observed motion changes.
        q[0, intent, 0] = max(q[0, intent, 0], q[0, :, 0].max() - 1.37)
        request, _ = hands.decide(q, z, geo, prev, np.array([intent]), ["edge", "calm", "hard", "lead"])
        life = age - 1 if old_ok and intent == i else self.hold - 1
        return request[0], (float(intent), float(life))


class Draw(contact.Assisted):
    """Keep the selected side while the puck moves into the shooting lane."""

    def __init__(self):
        super().__init__("quiet")
        self.actor = Wind()
