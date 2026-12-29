from __future__ import annotations

import torch

import phl_brains.ctu.roster.team.goalie as goalie
import phl_brains.ctu.roster.team.guard as guard
import phl_brains.ctu.roster.team.train_guard as train_guard


class React(goalie.Goaltending):
    def begin(self, play):
        super().begin(play)
        self.since = {}
        self.attempt = {}
        self.changes = {}

    def response(self, frame, k):
        prior = self.active.get(k)
        proposed = super().response(frame, k)
        if proposed is None:
            return None
        mode, init, finish = self.active[k]
        if prior is None or init != prior[1]:
            self.since[k] = self.t
            self.attempt[k] = int(mode in guard.DASH)
            self.changes[k] = 0
            return proposed
        if self.changes[k] >= self.limit or self.t - self.since[k] < self.period:
            return proposed
        self.since[k] = self.t
        f, b, aim = (frame.f, frame.b[k], frame.aim[k])
        ahead = (f[6] - b[6]) * b[0]
        closing = -b[0] * f[9]
        if ahead < 0.16 or closing < 1.35:
            return proposed
        obs = guard.observe(f, b, aim)
        y = train_guard.forecast(self.models, torch.from_numpy(obs)[None])[0].numpy()
        if y[-1] < self.threshold:
            return proposed
        risk = y[: len(guard.NAMES)].copy()
        if self.attempt[k]:
            risk[list(guard.DASH)] = 1.1
        stay = guard.HOLD if mode in guard.DASH else mode
        move = int(risk.argmin())
        if move == stay or risk[stay] - risk[move] < self.margin:
            return proposed
        self.changes[k] += 1
        self.attempt[k] += int(move in guard.DASH)
        self.active[k] = (move, init, finish)
        self.plays.append((self.t, int(k), move, float(y[-1])))
        return (guard.action(move, b, aim), move)
