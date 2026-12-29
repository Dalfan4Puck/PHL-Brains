from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.game as game
from phl_brains.ctu.roster.data import blade, flat, length
from phl_brains.ctu.roster.team.challenge import Mixed, Routes


class OwnRoutes:
    def decide(self, frame, y, u, ids, requests=None):
        if any((frame.b[i, 0] != self.side for i in requests or {})):
            raise ValueError("Received an opposing pass call")
        actors = np.asarray(ids, dtype=int)
        return super().decide(frame, y, u, actors[frame.b[actors, 0] == self.side], requests)


class Own:
    def choose(self):
        f = self.f[-1]
        seen = self.b[-1 - game.DELAY]
        predicted = f[4:7] + 0.14 * f[7:10]
        gap = length(flat(predicted) - flat(seen[:, 4:7] + 0.24 * seen[:, 11:14]))
        tips = blade(seen)[0] + 0.1 * seen[:, 11:14]
        reach = length(flat(tips) - flat(f[4:7]))
        eta = 0.58 * gap + 0.42 * reach
        eta[(seen[:, 0] != self.side) | (self.roles == game.G)] = 10000.0
        if self.skill.last >= 0:
            eta[self.skill.last] -= 0.84
        i = int(eta.argmin())
        return i if eta[i] < 4.7 else -1

    def opposing(self, primary):
        return -1

    def check(self, frame, u):
        if self.contest >= 0 and frame.b[self.contest, 0] != self.side:
            raise ValueError("Skater on wrong bench")
        return super().check(frame, u)

    def predict(self):
        if self.cached is not None:
            return {k: v.copy() for k, v in self.cached.items()}
        return super().predict()


class Lines:
    def assign(self, side):
        if side not in (-1, 1):
            raise ValueError("Two different benches required")
        self.side = int(side)
        for chair, direction in zip(self.benches, (side, -side)):
            chair.assign(int(direction))

    def begin(self, play):
        if self.side not in (-1, 1):
            raise ValueError("First assign the benches")
        self.teams = play.b[-1, :, 0].astype(int)
        self.choose_left = self.teams == self.side
        self.count = 0
        self.validated = 0
        self.solo = not np.any((self.teams == -self.side) & (play.roles != 3))
        self.active_benches = self.benches[:1] if self.solo else self.benches
        for obj in self.active_benches:
            if not (self.teams == obj.side).any():
                raise ValueError("Missing opposing bench")
            obj.cached = None
            obj.begin(play)

    def step(self, frame):
        left, right = self.benches
        if self.solo:
            if not (self.count == left.tick == frame.f[0] and np.array_equal(self.teams, frame.b[:, 0])):
                raise ValueError("Missing practice observation")
            command = left.step(frame)
            self.plan = left.plan.copy()
            self.count += 1
            return command
        if not (
            self.count == left.tick == right.tick == frame.f[0]
            and np.array_equal(self.teams, frame.b[:, 0])
        ):
            raise ValueError("Missing observation")
        first = left.step(frame)
        if self.cache and self.count % left.stride == 0:
            right.cached = left.y
        second = right.step(frame)
        right.cached = None
        if self.count % left.stride == 0:
            if not (
                np.array_equal(left.y["s"], right.y["s"]) and np.array_equal(left.commands, right.commands)
            ):
                raise ValueError("Public formation mismatch")
            self.validated += 1
        for obj in (left, right):
            if np.any(obj.plan[self.teams != obj.side, 10] != 0):
                raise ValueError("Opposing skater assigned by wrong bench")
            if obj.pending is not None and self.teams[obj.pending.receiver] != obj.side:
                raise ValueError("Opponent read a pass announcement")
        mine = self.choose_left[:, None]
        out = np.where(mine, first, second)
        self.plan = np.where(mine, left.plan, right.plan)
        self.count += 1
        return out

    def wrists(self, frame, t, u):
        changes = {}
        for obj in self.active_benches:
            wrist = obj.wrists(frame, t, u)
            if any((i in changes or self.teams[i] != obj.side for i in wrist)):
                raise ValueError("Wrist assigned by wrong bench")
            changes.update(wrist)
        return changes


class OwnSkates(OwnRoutes, Routes):
    pass


class OwnUnit(Own, Mixed):
    pass
