from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_legal as host


def actuation(previous, u, proposed):
    if not previous.shape == u.shape == proposed.shape == (12,):
        raise ValueError("Expected 12 control fields per skater")
    if not np.array_equal(u[5:8], proposed[5:8]):
        raise ValueError("Unrequested wrist change")
    if u[11] and (not np.array_equal(u, proposed)):
        raise ValueError("Action would replace committed dash")
    if not np.isfinite(proposed).all():
        raise ValueError("Invalid command")
    if proposed[3] < 0.5 and np.any(proposed[8:10]):
        raise ValueError("Standing extension in an S5 common-input trial")
    if np.any(proposed[8:10] > u[8:10]):
        raise ValueError("Unrequested leg extension")
    if proposed[11] and (proposed[11] not in (-1.0, 1.0) or proposed[3] != 1.0):
        raise ValueError("Unsupported dash")
    return not np.array_equal(previous, proposed)


class Controller:
    """One independent low and high state, one slot, no physical context shared."""

    def begin(self, pose):
        self.low.reset()
        self.clock = 0
        if self.high is not None:
            self.high.begin(pose)

    def step(self, frame, base, saving, t):
        k = self.k
        if self.clock != t or frame.b[k, 2] != 1 or frame.b[k, 0] != (1 if k == 4 else -1):
            raise ValueError("Wrong assignment or elapsed clock")
        self.clock += {0: 3, 3: 4, 7: 3}[t % 10]
        prior = host.legal(base)
        x = self.low
        u = host.legal(x.command(frame, k, prior, bool(saving), t))
        ok = bool(x.exposed or x.early or x.expired or (x.fallback.pending.pending is not None))
        high_call = first = change = trigger = 0
        command = u
        merit = 0.0
        if self.high is not None:
            agent = self.high
            command = agent.step(frame, k, u, ok, bool(saving), t)
            high_call = agent.planned
            change = agent.changed
            trigger = agent.triggered
            first = agent.mode
            merit = agent.gain
            if change and ok:
                raise ValueError("Lower save was overwritten")
        visible = actuation(prior, u, command)
        low_change = not np.array_equal(prior, u)
        mask = (
            x.exposed,
            low_change,
            first > 0,
            high_call,
            change,
            visible,
            first if change else 0,
            trigger,
            merit,
            first,
            saving,
            ok,
        )
        self.flags = np.asarray(mask, "f")
        return command if visible else base
