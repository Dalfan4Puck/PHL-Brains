from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.races as races
import phl_brains.ctu.roster.team.support as support
from phl_brains.ctu.roster.data import board, flat, length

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


def moving_puck(f, t=T):
    """Short rolling forecast, with the first possible rebound from the rounded rail."""
    point = flat(f[4:7])
    velocity = flat(f[7:10])
    path = races.flight(point, velocity, t)
    distance, normal = board(path)
    hit = np.flatnonzero(distance < 0.12)
    if len(hit):
        j = hit[0]
        path[j:] += 1.72 * (0.12 - distance[j:, None]) * normal[j]
    return path


def racers(y, f, last):
    """One potential retriever per side, from the same delayed public scene."""
    s = y["s"]
    puck = moving_puck(f)
    face = s[:, 7:9]
    future = races.courses(y)
    delta = puck[None] - future
    speed = length(s[:, 5:7])
    actors = np.flatnonzero((s[:, 0] != 0) & (s[:, 2] == 0))
    at = s[actors, 9:11] + 0.1 * s[actors, 5:7]
    nearest = length(at - flat(f[4:7]))
    if not len(actors):
        return ({}, puck)
    dist = float(nearest.min())
    holder = s[actors[int(nearest.argmin())], 0]
    touch = y["zone"][:, 2]
    urgency = 0.52 + np.clip((dist - 1.0) / 4.0, 0.0, 0.7)
    turn = np.maximum(-(delta * face[:, None]).sum(-1) / length(delta).clip(0.25), 0.0)
    missed = np.maximum(0.0, length(delta) - 1.8)
    key = (missed + 0.12 * speed[:, None] * turn + 1.65 * T).min(-1) - 1.85 * touch
    now = length(s[:, 3:5] - flat(f[4:7]))
    key += 0.15 * now
    active = {}
    for sign in (1, -1):
        ids = actors[s[actors, 0] == sign]
        if not len(ids):
            continue
        k = last.get(sign)
        if k in ids:
            key[k] -= 0.58
        i = int(ids[key[ids].argmin()])
        if holder == sign and dist < 1.42:
            continue
        w = urgency
        if dist < 1.35:
            w *= np.clip((12.0 - now[i]) / 9.0, 0.0, 0.85)
        if w > 0.09:
            active[sign] = (i, w)
    return (active, puck)


class Retrieve(races.Races):
    def begin(self):
        self.last = {}

    def decide(self, frame, y, u, ids, requests=None):
        asks = dict(requests or {})
        protect = {y["s"][k, 0] for k in asks}
        reads, puck = racers(y, frame.f, self.last)
        self.last = {}
        for sign, (j, weight) in reads.items():
            if j in ids and sign not in protect:
                asks[j] = (puck, 0.78 * T, weight * 1.8)
                self.last[sign] = j
        return super().decide(frame, y, u, ids, asks)


class Pressure(support.Support):
    """Both sides have a handler. The nearest contest no longer disables its rival."""

    def begin(self, play):
        super().begin(play)
        self.second.reset()
        if isinstance(self.look, Retrieve):
            self.look.begin()
        self.other = -1

    def opposing(self, primary):
        s = self.y["s"]
        seen = self.b[-1 - game.DELAY]
        f = self.f[-1]
        if primary < 0:
            return -1
        active = (s[:, 0] == -s[primary, 0]) & (s[:, 2] == 0)
        p = flat(f[4:7])
        vel = flat(f[7:10])
        position = flat(seen[:, 4:7])
        drift = flat(seen[:, 11:14])
        diff = position + 0.27 * drift - (p + 0.17 * vel)
        body = length(diff)
        gap = length(s[:, 9:11] + 0.1 * s[:, 5:7] - p)
        priority = 0.56 * body + 0.44 * gap
        priority -= 0.42 * self.y["zone"][:, 2]
        if self.second.last >= 0:
            priority[self.second.last] -= 0.56
        i = int(np.where(active, priority, np.inf).argmin())
        return i if active[i] and priority[i] < 4.25 else -1

    def modify(self, frame, u):
        u = super().modify(frame, u)
        on = np.flatnonzero((self.plan[:, 10] == 1) | (self.plan[:, 10] == 2))
        top = int(on[0]) if len(on) else -1
        if self.tick % 4 == 0:
            self.other = self.opposing(top)
        j = self.other
        if j >= 0 and top >= 0 and (frame.b[top, 0] != frame.b[j, 0]) and (self.plan[j, 10] == 0):
            u[j, :8] = self.second.command(j, self.f, self.b)
            self.plan[j, 10] = 5
        elif self.second.last >= 0:
            self.second.reset()
        return u
