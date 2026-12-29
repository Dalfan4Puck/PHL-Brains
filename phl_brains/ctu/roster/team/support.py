from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.blade_motion as blade_motion
import phl_brains.ctu.roster.observations as observations
import phl_brains.ctu.roster.team.bench as bench
import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.races as races
import phl_brains.ctu.roster.team.serve as serve
from phl_brains.ctu.roster.data import blade, body_axes, flat, length, vector

T = np.array(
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


class Catch:
    @torch.inference_mode()
    def wrist(self, f, b, others, angle, keys, tick, meet, aim_early):
        hand = b[1]
        right, front = body_axes(b)
        unit = vector(meet - flat(b[4:7]), right, front)
        local = vector(flat(f[7:10] - b[11:14]), right, front)
        current = angle * np.array([1.0, hand], "f")
        goal = bench.aim_for(unit, np.array([0.0, 1.0], "f"), np.array(1.0, "f"))
        goal[0] = np.clip(goal[0], 41.0, 69.0)
        candidates = np.array(
            [(p, y) for p in (-8.0, 0.0, 8.0, 16.0) for y in (-26.0, -13.0, 0.0, 13.0, 26.0)], "f"
        )
        end = goal + candidates
        end[:, 0] = np.clip(end[:, 0], 38.0, 78.0)
        end[:, 1] = np.clip(end[:, 1], -92.5, 92.5)
        end = np.vstack((current, end))
        u = np.broadcast_to(keys[:8], (len(end), 4, 8)).copy()
        u[:, :, 0] *= hand
        u[:, :, 5] *= hand
        weight = np.array([0.42, 0.76, 0.94, 1.0], "f")
        bound = np.array([10.0, 14.0], "f")
        dest = (end - current)[:, None] * weight[None, :, None]
        limit = bound * np.arange(1, 5, dtype="f")[None, :, None]
        u[:, :, 6:8] = current + np.clip(dest, -limit, limit)
        obs = observations.situation(f[None], b[None], others[None])[0][0, :43]
        inp = blade_motion.inputs(
            torch.from_numpy(obs).float().expand(len(u), -1),
            torch.from_numpy(current).expand(len(u), -1),
            torch.from_numpy(u),
            torch.full((len(u),), tick),
        )
        track = self.model(*inp).numpy()
        stick = track[:, :, :2]
        actual = vector(flat(f[4:7] - b[4:7]), right, front)
        puck = actual[None] + self.horizon * local[None]
        if aim_early:
            puck = np.broadcast_to(unit, (4, 2)).copy()
        a = b[15] * hand * self.horizon[:, 0]
        c, s = (np.cos(a), np.sin(a))
        puck = np.stack((c * puck[:, 0] - s * puck[:, 1], s * puck[:, 0] + c * puck[:, 1]), -1)
        separation = length(stick - puck[None])
        height = np.abs(track[:, :, 2] - 0.11)
        contact = np.hypot(separation, 1.6 * height)
        cost = contact.min(1) + 0.34 * contact[:, -1] + 0.8 * height[:, -1]
        cost += length(end - current) * 0.0016
        choice = int(cost.argmin())
        return u[choice, 0, 6:8] * np.array([1.0, hand], "f")


class Support(serve.Distribute):
    def begin(self, play):
        super().begin(play)
        self.skates = None
        self.receiving = None

    def desire(self, frame):
        if self.pending is None:
            return None
        p = self.pending
        elapsed = self.tick - self.sent
        r = p.receiver
        b = frame.b[r]
        gap = length(blade(b)[0] - frame.f[4:7])
        if elapsed > min(74, round(p.time * 30) + 16) or (elapsed > 6 and gap < 0.51):
            self.pending = None
            return None
        early = elapsed < 6
        eta = max(0.08, p.time - elapsed / 30.0)
        velocity = flat(frame.f[7:10])
        point = flat(frame.f[4:7])
        puck = races.flight(point, velocity, T)
        if early:
            puck[:] = p.catch
            urgency = 2.6 * np.abs(T - np.clip(eta, 0.1, 1.2))
        else:
            urgency = 0.45 * T
            dist = length(puck - flat(b[4:7])[None])
            if np.min(dist - T * 9.0) > 3.4 or (
                elapsed >= 15 and np.dot(point - flat(b[4:7]), velocity) > 10.0 and (dist[0] > 4.5)
            ):
                self.pending = None
                return None
        return (r, puck, urgency, early)

    def check(self, frame, u):
        if self.pending is not None and self.contest == self.pending.receiver:
            return
        super().check(frame, u)

    def modify(self, frame, u):
        u = super().modify(frame, u)
        current = self.desire(frame)
        if self.tick % 4 == 0:
            requests = {}
            ids = np.flatnonzero((self.roles > 0) & (self.roles != game.G))
            if current is not None:
                r, puck, eta, _ = current
                requests[r] = (puck, eta, 2.35)
            if self.mode == "receive":
                ids = np.array(list(requests), int)
            else:
                ids = np.array([i for i in ids if self.plan[i, 10] == 0 or i in requests], int)
            self.paths = self.look.decide(frame, self.y, u, ids, requests)
            self.skates = {i: u[i, :5].copy() for i in ids}
        for i, choice in self.skates.items():
            if not self.plan[i, 10] or (current is not None and i == current[0]):
                u[i, :5] = choice
        if current is not None:
            r, puck, urgency, early = current
            if r not in self.paths:
                return u
            path, face, idx = self.paths[r]
            if idx < 0:
                return u
            t = int(np.clip(idx, 0, len(T) - 1))
            b = frame.b[r]
            right, front = body_axes(b)
            dx = puck[t] - path[t]
            x = dx @ races.active(face[t]) * b[1]
            z = dx @ face[t]
            stick = flat(b[4:7]) + np.clip(x, -2.0, 1.55) * right + np.clip(z, 0.5, 2.4) * front
            close = length(flat(frame.f[4:7] - b[4:7]))
            if early or close > 4.0 or t > 1:
                prep = True
            else:
                prep = False
            self.plan[r, 10] = 3
            others = np.delete(self.b[-1 - game.DELAY], r, axis=0)
            u[r, 6:8] = self.catcher.wrist(frame.f, b, others, frame.aim[r], u[r], self.tick, stick, prep)
        return u
