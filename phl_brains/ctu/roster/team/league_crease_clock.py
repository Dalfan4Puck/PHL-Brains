from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_intercept as high
import phl_brains.ctu.roster.team.value_lawly_ready as mod_team_value_lawly_ready

KEY = np.array([0, 1, 2, 3, 4, 10], dtype="<i8")

REST = np.array([5, 6, 7, 8, 9, 11], dtype="<i8")

STEP = 10


class Pulse:
    def __init__(self):
        self.until = -1
        self.velocity = None
        self.move = None

    def filter(self, f, b, t, base, offer, mode, priority):
        velocity = f[[7, 9]]
        changed = mod_team_value_lawly_ready.turns(self.velocity, velocity)
        self.velocity = velocity.copy()
        depth = high.NET + float(b[6]) * b[0]
        abort = (
            priority
            or mode == 1
            or b[3] >= 0.5
            or base[8:10].any()
            or base[11]
            or (not np.array_equal(base[REST], offer[REST]))
            or (abs(b[4]) > 2.32)
            or (not 0.44 < depth < 3.6)
            or (high.NET + b[0] * f[6] < 0.38)
            or (np.hypot(*velocity) >= 17.0)
            or changed
        )
        if abort:
            self.until = t
            self.move = None
            return offer
        if mode not in (0, 2):
            raise ValueError("Unexpected goalie mode")
        if t >= self.until:
            active = mode == 2 and (not np.array_equal(base, offer))
            self.until = t + STEP if active or self.move is not None else t
            self.move = offer[KEY].copy() if active else None
        if self.move is None:
            return base
        value = base.copy()
        value[KEY] = self.move
        return value


class Reader:
    def __getattr__(self, k):
        return getattr(self.inner, k)

    def begin(self, play):
        self.inner.begin(play)
        self.pulse = Pulse()

    def step(self, frame, k, u, covered, saving, tick):
        other = self.inner
        v = other.step(frame, k, u, covered, saving, tick)
        protected = bool(covered or saving or k in other.brain.recovery.run)
        action = self.pulse.filter(frame.f, frame.b[k], tick, u, v, other.mode, protected)
        self.changed = not np.array_equal(u, action)
        self.mode = 2 if self.changed and (not other.mode) else other.mode
        if not np.array_equal(action[REST], v[REST]) or (
            (protected or other.mode == 1) and (not np.array_equal(action, v))
        ):
            raise ValueError("Invalid smoothing")
        return action
