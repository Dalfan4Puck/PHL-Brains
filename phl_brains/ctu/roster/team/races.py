from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.navigate as navigate
from phl_brains.ctu.roster.data import body_axes, flat, length, vector

DURATION = np.array(
    [
        0.13333334028720856,
        0.2666666805744171,
        0.40000003576278687,
        0.5333333611488342,
        0.6666666865348816,
        0.8000000715255737,
        0.9333333969116211,
        1.0666667222976685,
        1.2000000476837158,
    ],
    dtype="<f4",
)


def active(front):
    return np.stack((front[..., 1], -front[..., 0]), -1)


def process(x, t):
    """Interpolate three displacements in time relative to the delayed poses."""
    a = ((t - 0.5) / 0.5).clip(0.0, 1.0)
    b = ((t - 1.0) / 0.7).clip(0.0, 1.0)
    return (
        x[:, 0, None] * (1.0 - a)[None, :, None]
        + x[:, 1, None] * (a - b)[None, :, None]
        + x[:, 2, None] * b[None, :, None]
    )


def courses(y, t=DURATION):
    s = y["s"]
    velocity = y["future"] * 8.0 * s[:, 0, None, None]
    age = t + 0.1
    return s[:, None, 3:5] + process(velocity, age) * age[None, :, None]


def flight(p, v, t):
    return p[None] + ((1.0 - np.exp(-0.3 * t)) / 0.3)[:, None] * v[None]


def absolute(x, right, front):
    return x[..., 0:1] * right[:, None, None, :] + x[..., 1:2] * front[:, None, None, :]


class Races:
    @torch.inference_mode()
    def roll(self, b, u):
        right, front = body_axes(b)
        right = active(front)
        speed = vector(flat(b[:, 11:14]), right, front)
        now = np.column_stack((speed / 8, b[:, 15] / 3, b[:, 17], b[:, [36, 37, 19, 20, 21]])).astype("f")
        base = np.broadcast_to(u[:, None, :5], (len(u), 9, 5))
        candidates = np.concatenate(
            (base[:, None], np.broadcast_to(self.actions, (len(u), *self.actions.shape))), 1
        )
        n, k = candidates.shape[:2]
        z = torch.from_numpy(candidates).reshape(n * k, 9, 1, 5).expand(-1, -1, 4, -1)
        start = torch.from_numpy(now).repeat_interleave(k, dim=0)
        outcomes = self.net(start, z).numpy().reshape(n, k, 9, 6)
        pos = flat(b[:, 4:7])[:, None, None] + absolute(outcomes[..., :2], right, front)
        angle = outcomes[..., 2] + np.arctan2(front[:, 0], front[:, 1])[:, None, None]
        face = np.stack((np.sin(angle), np.cos(angle)), -1)
        return (candidates, pos, face, outcomes[..., 3:5] * 8.0)

    def predict(self, ids, frame, y, u):
        b = frame.b[ids]
        combos, path, face, speed = self.roll(b, u[ids])
        people = courses(y)
        intended = people[ids]
        heading = process(y["trend"][:, :, :2], DURATION + 0.1)[ids] * b[:, None, 0:1]
        dt = np.maximum(0.4, DURATION)
        locerr = length(path - intended[:, None]) / dt
        turnerr = length(face - heading[:, None])
        cost = 0.54 * locerr.clip(max=5.0) + 0.92 * turnerr
        wall, net = navigate.arena(torch.from_numpy(path))
        wall = wall.numpy()
        net = net.numpy()
        risk = np.maximum(0.9 - wall, 0.0) + 1.3 * np.maximum(0.95 - net, 0.0)
        valid = (y["s"][:, 0] != 0)[None, :] & (ids[:, None] != np.arange(10)[None, :])
        diff = path[:, :, :, None, :] - people.transpose(1, 0, 2)[None, None, :, :, :]
        dist = (diff * diff).sum(-1)
        other = np.where(valid[:, None, None, :], dist, 999.0).min(-1) ** 0.5
        collisions = np.maximum(0.98 - other, 0.0)
        surface = 3.5 * risk.clip(max=3.0) + 2.4 * collisions
        velocity = length(speed)
        risk_cost = surface * (0.67 + 0.055 * velocity)
        changed = (combos[:, :, 0] != u[ids, None, :5]).astype("f")
        delta = changed @ np.array([0.048, 0.054, 0.035, 0.055, 0.07], "f")
        return (combos, path, face, speed, cost, risk_cost, delta)

    @staticmethod
    def meet(path, face, speed, b, puck, weights):
        offset = puck[None] - path
        fwd = (offset * face).sum(-1)
        across = (offset * active(face)).sum(-1)
        radius = np.hypot(across + 0.5 * b[1], fwd - 0.3)
        loss = np.maximum(0.0, 1.0 - radius) * 1.3 + np.maximum(0.0, radius - 1.85)
        loss += np.maximum(0.4 - fwd, 0.0) * 0.7
        loss += 0.13 * np.abs(radius - 1.7)
        score = loss + weights
        k = score.argmin(1)
        at = (np.arange(len(path)), k)
        return (score[at], k)

    def decide(self, frame, y, u, ids, requests=None):
        if not len(ids):
            return {}
        ids = np.asarray(ids, int)
        combos, path, face, speed, route, risk, delta = self.predict(ids, frame, y, u)
        d = (route * 0.88 + risk).mean(-1) + 0.3 * risk.max(-1) + delta
        timing = {}
        if requests:
            for i, (puck, penalty, weight) in requests.items():
                if i not in ids:
                    continue
                r = int(np.flatnonzero(ids == i)[0])
                play, eta = self.meet(path[r], face[r], speed[r], frame.b[i], puck, penalty)
                d[r] += weight * play
                timing[i] = eta
        choose = d.argmin(1)
        u[ids, :5] = combos[np.arange(len(ids)), choose, 0]
        return {
            int(i): (path[r, j], face[r, j], timing[i][j] if i in timing else -1)
            for r, (i, j) in enumerate(zip(ids, choose))
        }
