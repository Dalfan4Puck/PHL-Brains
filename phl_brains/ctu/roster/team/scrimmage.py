from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.possession as possession
from phl_brains.ctu.roster.data import blade, flat, length

MODES = ("carry", "hold", "handle", "pass", "shoot")


def visible(f, b):
    gap = float(length(blade(b)[0] - f[4:7]))
    relative = float(length(flat(f[7:10] - b[11:14])))
    return (gap < 0.88 and f[5] < 0.46 and (relative < 14.0), gap, relative)


class Unit(possession.Actions):
    def begin(self, play):
        super().begin(play)
        self.logs = []
        self.again = np.zeros(10, int)

    def check(self, frame, u):
        i = self.contest
        if i < 0 or self.tick % 4 or self.tick < self.again[i]:
            return
        f, b = (frame.f, frame.b[i])
        ready, gap, rel = visible(f, b)
        if not ready:
            return
        if self.pending is not None and self.pending.receiver == i:
            if self.tick - self.sent < 7 or gap >= 0.51:
                return
            self.pending = None
        menu, motions, _ = self.horizon(frame, i, u)
        d = self.reader.choose(
            frame,
            self.y,
            i,
            menu,
            [m.action for m in motions],
            style=self.style,
            age=self.tick % self.stride,
        )
        action = d.action
        index = d.index
        self.handing = None
        self.personal = None
        self.packet_actor = -1
        self.perform(action, index, i, menu, motions)
        freeze = dict(shoot=19, **{"pass": 27}).get(action, self.window)
        self.again[i] = self.tick + freeze
        guesses = d.details
        intent = guesses["intent"]
        choices = guesses["indices"]
        passid = choices.get("pass")
        just = guesses["passes"][passid] if passid is not None else {}
        sid = choices.get("shoot")
        aim = guesses["shots"][sid] if sid is not None else {}
        source = -1 if sid is None else ("shot", "other", "new").index(motions[sid].source)
        candidate = -1 if sid is None else motions[sid].index
        span = np.hypot(f[4], f[6] - 39.846 * b[0])
        other = self.b[-1 - game.DELAY]
        adversary = other[other[:, 0] == -b[0]]
        closing = length(
            flat(adversary[:, 4:7] + 0.25 * adversary[:, 11:14] - f[4:7] - 0.15 * f[7:10])
        ).min(initial=120.0)
        row = (
            self.tick,
            i,
            MODES.index(action),
            index,
            just.get("receiver", -1),
            span,
            closing,
            gap,
            len(guesses["passes"]),
            len(guesses["shots"]),
            aim.get("quality", 0.0),
            aim.get("xg", 0.0),
            aim.get("onNet", 0.0),
            candidate,
            aim.get("width", 0.0),
            aim.get("height", 0.0),
            source,
            just.get("progress", 0.0),
            just.get("secure", 0.0),
            just.get("stolen", 0.0),
            rel,
            *(d.probs.get(s, 0.0) for s in MODES),
            *(d.values.get(s, 0.0) for s in MODES),
            *(intent.get(s, 0.0) for s in MODES),
        )
        self.logs.append(row)
