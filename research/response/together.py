"""Estimate recoverable deep and shallow changes of face from the skater and puck together."""

import numpy as np

from . import flight, rotating, want
from .around import clamp, flank, moves
from .recovery import Gather, evaluate, velocity

PROBABILITIES = [0, 1, 2, 3, 4, 5, 21, 22, 23, 24, 29, 30, 31]


def prediction(w, x):
    y = flight.predict(w, x)
    y[:, :, PROBABILITIES] = 1.0 / (1.0 + np.exp(-y[:, :, PROBABILITIES].clip(-30.0, 30.0)))
    return y


def feet(o, u, prev):
    keys = [u[:5].copy()]
    # Keep the collision planner's choice at the wall, the crease or with another skater in reach.
    if min(o[36] + 1.0, o[35], o[32], o[82] + 1.0, o[130], o[142]) > 5.0:
        for side in [-1.0, 0.0, 1.0]:
            q = u[:5].copy()
            q[0] = side
            if side != u[0]:
                keys.append(q)
        if u[1] != 0.0 and u[4] == 0.0:
            q = u[:5].copy()
            q[1:3] = 0.0
            keys.append(q)
        if prev is not None and not any((prev == x).all() for x in keys):
            keys.append(prev)
    return np.stack(keys)


def future(y, o, current, target, facing):
    (
        hit,
        fore,
        back,
        held,
        late,
        early,
        x1,
        z1,
        x,
        z,
        vx,
        vz,
        high,
        gap,
        bx,
        bz,
        bh,
        rx,
        rz,
        w,
        bmax,
        short,
        pf,
        pb,
        firm,
        edge,
        cross,
        xc,
        zc,
        med,
        duty,
        onset,
    ) = np.moveaxis(y, -1, 0)
    # Time matters. A clean transfer may briefly have no contact.
    r = np.hypot(x + 0.50, z - 0.30)
    fx = x + 0.112 * rx
    fz = z + 0.112 * rz
    fr = np.hypot(fx + 0.50, fz - 0.30)
    later = np.maximum(0.0, fr - 2.24) + np.maximum(0.0, 0.78 - fz) + np.maximum(0.0, abs(fx + 0.21) - 1.56)
    loose = np.maximum(r - 2.20, 0.0) + np.maximum(0.73 - z, 0.0) + np.maximum(abs(x + 0.18) - 1.64, 0.0)
    speed = np.hypot(rx, rz)
    area = np.hypot(fx + 0.25, fz - 1.64)
    remain = np.hypot(x - target[0], z - target[1])
    advance = np.hypot(current[0] - target[0], current[1] - target[1]) - remain
    ready = np.exp(-0.84 * area**2 - 0.024 * speed**2)
    wide = np.maximum(0.0, abs(edge) - 0.48)
    # Estimate the chance that the distant face takes a subsequent controlled touch.
    choose = pb if facing > 0 else pf
    escape = (abs(current[0] + 0.20) - abs(x + 0.20)).clip(0, 0.8)
    openness = np.clip((abs(current[0] + 0.17) - 0.40) / 0.78, 0.0, 1.0) if abs(facing) > 0.02 else 0.0
    # Only reward useful motion back to a player, out of a challenge or toward a learned reception.
    judge = choose * firm * (0.44 + 0.42 * ready + 0.52 * openness + 0.60 * escape)
    factor = 0.90
    value = (
        0.71 * late + 0.59 * held + 0.63 * firm + 0.23 * med + 0.14 * onset + 0.24 * (pf + pb) + 0.11 * hit
    )
    value += factor * judge + 0.45 * advance + 0.50 * ready
    value -= 0.34 * area + 0.51 * loose + 0.74 * later + 0.095 * speed + 0.03 * np.hypot(vx, vz)
    value -= (
        0.33 * np.maximum(0.0, gap - 0.4)
        + 1.64 * np.maximum(0.0, high - 0.116)
        + 0.44 * np.maximum(0.0, bh - 0.16)
        + 0.33 * wide
    )
    if 0.1 < o[82] < 4.6:
        blade = (o[86:88] + 0.15 * (o[84:86] - o[3:5])) * [o[10], 1.0]
        value -= 0.58 * np.exp(-1.73 * ((x - blade[0]) ** 2 + (z - blade[1]) ** 2))
    return value.mean(0) - 0.55 * value.std(0)


class Join(Gather):
    # Optional human motion proposals. The standard Join and Read skaters
    # use the same candidates and costs as before.
    def motion_options(self, o, p, spin):
        return None

    def motion_scores(self, o, options, y, score, n):
        raise NotImplementedError

    def __init__(self, base, folder, coupled=True):
        super().__init__(base, folder)
        self.long = flight.load(folder / "turn0.npz")
        self.coupled = coupled

    def clear(self):
        super().clear()
        self.changes = 0
        self.previous = None
        self.current_face = 0.0
        self.trace = None
        self.streak = 0

    def step(self, obs, roles):
        i = int(np.flatnonzero(roles)[0])
        o = obs[i]
        d = flank(o)
        if abs(d) > 0.075 and o[29] < 0.51 and o[18] < 0.19 and o[26] < 0.18:
            self.streak = self.streak + 1 if d * self.current_face > 0 else 1
            self.current_face = d
        if o[29] > 1.10 or o[17] > 3.4 or o[9]:
            self.current_face = 0.0
            self.streak = 0
            self.trace = None
        out = super().step(obs, roles)
        self.previous = out[i, :5].copy()
        return out

    def applied(self, cmd, previous):
        if previous is not None and not np.array_equal(self.prev, cmd):
            self.trace = None
        super().applied(cmd, previous)

    def adjust(self, o, u):
        rng = np.random.default_rng(761094)
        p = self.prev.copy()
        spin = velocity(o, self.heading)
        h = o[10]
        current = o[15:17] * [h, 1.0]
        v = (o[19:21] - o[3:5]) * [h, 1.0]
        v += np.array([-current[1], current[0]]) * spin * h
        if (
            self.goal is None
            or self.watch <= 0
            or np.linalg.norm(current - self.goal) < 0.20
            or self.firm == 2
        ):
            self.goal = want.choose(self.human, o, self.heading)
            self.watch = 8
        self.watch -= 1
        desired = (self.goal - current) / max(0.18, (self.watch + 1.0) / 30.0)
        desired = desired * min(1.0, 4.65 / max(0.01, np.linalg.norm(desired)))
        direct = u[5:8].copy()
        n = 160
        choices = moves(o, p, spin, n, rng)
        paths = self.motion_options(o, p, spin)
        if paths is not None:
            choices = np.concatenate((paths[0], choices))
            n = len(choices)
        choices[-1] = direct
        choices[-2] = p
        choices[-3] = p + np.arange(1, 10)[:, None] * np.clip(self.rate, [-1, -6, -8], [1, 6, 8])
        if self.trace is not None:
            choices[-4] = self.trace[[1, 2, 3, 4, 5, 6, 7, 8, 8]]
        choices[-4:] = clamp(p, choices[-4:])
        # Allow a turn change when it puts a drifting puck back within reach.
        options = feet(o, u, self.previous)
        if not self.coupled or np.linalg.norm(v) < 1.45 or self.firm < 3:
            options = options[:1]
        size = len(options) * n
        bank = np.tile(choices, (len(options), 1, 1))

        def full(v):
            return np.broadcast_to(v, (size, len(v)))

        skates = np.repeat(options, n, axis=0)
        y = prediction(self.long, rotating.features(full(o), full(p), skates, bank, spin))
        utility = future(y, o, current, current + 0.24 * desired, self.current_face)
        short = rotating.predict(self.policy, rotating.features(full(o), full(p), skates, bank[:, :6], spin))
        # Earlier short ensemble is the fallback for new acquisitions.
        near = evaluate(short, current, desired, o)
        strength = 0.39 if self.streak < 4 and self.firm < 7 else 0.67
        score = strength * utility + (1.0 - strength) * near
        a = bank[:, 0] - p
        jerk = np.linalg.norm((a - self.rate) / [1.8, 7.0, 12.0], axis=1)
        diff = np.linalg.norm((bank[:, 0] - direct) / [2.0, 7.0, 11.0], axis=1)
        score -= 0.083 * jerk + 0.037 * diff
        score -= np.abs(skates - u[:5]) @ np.array([0.23, 0.32, 0.12, 0.22, 0.24])
        if self.previous is not None:
            score -= np.abs(skates - self.previous) @ np.array([0.065, 0.098, 0.059, 0.07, 0.102])
        score[n - 1 :: n] += 0.03
        if self.trace is not None:
            score[n - 4 :: n] += 0.135
        if paths is not None:
            self.motion_scores(o, paths, y, score, n)
        best = int(np.argmax(score))
        self.trace = bank[best].copy()
        if best >= n:
            self.changes += 1
        u[:5] = skates[best]
        u[5:8] = self.trace[0]
