from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_intercept as flight
import phl_brains.ctu.roster.team.value_lawly_ready as mod_team_value_lawly_ready
from phl_brains.ctu.roster.data import body_axes
from phl_brains.ctu.roster.team.value_lawly_intercept import Reading

CLEAR = 0

CORE = 0.4

EXTENDED = 2

HEIGHT = 0.52

MIN_FACING = 0.5

NET = 40.25924

PAD = 0.95

TRUNK = 1


@dataclass(frozen=True)
class Exposure:
    tick: int
    kind: int
    depth: float
    height: float
    eta: float
    miss: float
    alignment: float
    side: int
    reach: float


def check(line, b, u, tick):
    """Only the current public flight, keeper's own stance and legal command."""
    if line is None or b[2] != 1 or b[0] not in (-1.0, 1.0):
        raise ValueError("A direct shot and its assigned keeper are required")
    s = float(b[0])
    depth = NET + s * float(b[6])
    height = float(np.interp(depth, flight.DIST, line.floor))
    scale = float(np.hypot(1.0, line.vx))
    miss = float((line.at(depth) - s * b[4]) / scale)
    forward = body_axes(b)[1] * s
    alignment = float(np.clip((forward[1] - line.vx * forward[0]) / scale, -1.0, 1.0))
    side = 1 if miss >= 0.0 else -1
    pad = int(side > 0)
    ready = bool(b[20] > 0.5 and u[3] > 0.5 and (b[42 + pad] > 0.5) and (u[8 + pad] > 0.5))
    reach = CORE + (PAD * max(0.0, alignment) if ready else 0.0)
    reason = CLEAR
    if height <= HEIGHT and alignment >= MIN_FACING:
        if abs(miss) <= CORE:
            reason = TRUNK
        elif ready and abs(miss) <= reach:
            reason = EXTENDED
    return Exposure(
        int(tick), reason, depth, height, float(line.body), miss, alignment, side if ready else 0, reach
    )


class Protected:
    def begin(self, play):
        super().begin(play)
        self.reserve = None
        self.reserve_rows = []

    def step(self, frame, k, u, covered, saving, tick):
        prior = self.block
        previous = self.previous
        turn = mod_team_value_lawly_ready.turns(self.lastV, frame.f[[7, 9]])
        proposed = super().step(frame, k, u, covered, saving, tick)
        continuing = bool(previous == 1 and (not turn))
        if not continuing or self.mode != 1:
            self.reserve = None
        if self.mode != 1:
            return proposed
        if covered:
            raise ValueError("An ordinary protected response must win")
        if u[11]:
            if self.changed or not np.array_equal(proposed, u):
                raise ValueError("Unexpected replacement of a committed dash")
            self.reserve = None
            return proposed
        if not self.changed:
            return proposed
        fresh = self.reserve is None
        if fresh:
            line = flight.path(frame.f, frame.b[k], continuing)
            self.reserve = check(line, frame.b[k], u, tick)
        a = self.reserve
        protect = a.kind != CLEAR
        if self.reserve_log and (fresh or protect):
            row = (
                tick,
                k,
                fresh,
                a.tick,
                a.kind,
                a.depth,
                a.height,
                a.eta,
                a.miss,
                a.alignment,
                a.side,
                a.reach,
                self.triggered,
                protect,
            )
            self.reserve_rows.append((row, u.copy(), proposed.copy()))
        if not protect:
            return proposed
        self.key = None
        self.request = None
        self.block = prior
        self.triggered = 0
        self.changed = False
        if self.log and self.data and (self.data[-1][0] == tick):
            record = self.data[-1]
            for i in (4, 6, 12, 13):
                record[i] = 0
        return u


class CoveredFlight(Protected, Reading):
    pass
