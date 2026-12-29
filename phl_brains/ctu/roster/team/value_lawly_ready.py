from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_cover as vote
import phl_brains.ctu.roster.team.value_lawly_reflex as reflex


def turns(prev, now):
    """True for a visible velocity jump or turn, including a stopped puck."""
    if prev is None:
        return False
    before = np.hypot(*prev)
    after = np.hypot(*now)
    closing = before * after
    return bool(
        before > 1.0
        and (after < 0.6 or prev @ now < 0.82 * closing or np.hypot(*now - prev) > max(1.7, 0.29 * before))
    )


def duration(f, b):
    s = b[0]
    eta = (reflex.NET + s * f[6]) / max(-s * f[9], 0.05)
    return int(np.clip(np.ceil(140.0 * eta + 16.0), 20, 234))


class Single:
    """One goalie's state. A new control packet cannot retrigger a dash."""

    def reset(self):
        if self.fallback is not None:
            self.fallback.reset()
        self.tick = 0
        self.last = None
        self.origin = None
        self.active = None
        self.since = self.until = 0
        self.arm = None
        self.held = False
        self.slot = None
        self.changed = False
        self.consults = 0
        self.logbook = []

    def command(self, frame, k, base, saving, tick):
        if self.slot is None:
            self.slot = k
        if self.slot != k or k not in (4, 9) or tick != self.tick:
            raise ValueError("Expected consecutive 30 Hz packets on one goalie")
        self.tick += {0: 3, 3: 4, 7: 3}[tick % 10]
        f, b = (frame.f, frame.b[k])
        v = f[[7, 9]].copy()
        s = b[0]
        jumped = turns(self.last, v)
        hard = self.last is not None and np.hypot(*self.last) > 15.0 and (not jumped)
        self.last = v
        active = self.active is not None
        self.expired = bool(
            active
            and (
                jumped
                or tick >= self.until
                or turns(self.origin, v)
                or (f[5] > 0.52)
                or (f[9] * s >= -0.5)
                or ((f[6] - b[6]) * s < -0.3)
            )
        )
        if self.expired:
            self.active = None
            self.origin = None
        eligible = vote.support(f, b)
        if not eligible or jumped:
            self.held = False
        self.consulted = False
        self.score = 0.0
        self.mode = -1
        self.read = bool(self.fallback)
        self.early = False
        proposed = base
        if self.active is None and eligible and (not self.held) and (not self.expired):
            self.held = True
            if not hard:
                verdict = self.reader.propose(frame, k, self.models)
                if verdict is None:
                    raise ValueError("Changed support for low puck")
                self.mode = verdict["action"]
                self.score = verdict["merit"]
                self.consulted = True
                self.consults += 1
                if not verdict["original"]:
                    self.active = reflex.Commit(self.mode)
                    self.origin = v
                    self.since = tick
                    self.until = tick + duration(f, b)
        if self.fallback is not None:
            if self.active is None:
                proposed = self.fallback.command(frame, k, base, saving, tick)
                self.early = self.fallback.early
            else:
                self.read = False
                self.fallback.reset()
                self.fallback.tick = self.tick
        if self.active is not None:
            self.mode = self.active.i
            proposed = self.active.issue(tick - self.since, frame, k)
        self.changed = not np.array_equal(proposed, base)
        self.exposed = self.active is not None or self.consulted or self.changed
        if self.log and (self.exposed or self.expired):
            self.logbook.append(
                (
                    tick,
                    k,
                    saving,
                    eligible,
                    self.consulted,
                    self.mode,
                    self.score,
                    self.expired,
                    self.active is not None,
                    self.changed,
                    not self.changed,
                    base[11],
                    proposed[11],
                    self.read,
                    self.early,
                )
            )
        return proposed
