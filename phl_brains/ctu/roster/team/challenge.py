from __future__ import annotations

import phl_brains.ctu.roster.team.lanes_live as lanes_live
import phl_brains.ctu.roster.team.support as support
import phl_brains.ctu.roster.team.together as together


class Moves:
    side = None

    def predict(self, ids, frame, y, u):
        if self.side != 2:
            self.protected.update((int(i) for i in ids if frame.b[i, 0] != self.side))
        return super().predict(ids, frame, y, u)


class Routes(Moves, lanes_live.Rank):
    pass


class Mixed(together.Hockey):
    def begin(self, play):
        super().begin(play)
        self.legacy_ready = 0

    def assign(self, team):
        if team not in (0, 1, -1, 2):
            raise ValueError("Unknown side")
        self.side = team
        self.look.side = team

    def active(self, s):
        return self.side == 2 or self.side == s

    def check(self, frame, u):
        i = self.contest
        if i < 0:
            return
        if self.active(frame.b[i, 0]):
            return super().check(frame, u)
        if self.side:
            self.ready = self.legacy_ready
        support.Support.check(self, frame, u)
        self.legacy_ready = self.ready
