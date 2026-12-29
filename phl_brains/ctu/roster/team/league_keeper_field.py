from __future__ import annotations

import phl_brains.ctu.roster.team.league_keeper_brain as net
import phl_brains.ctu.roster.team.league_keeper_flight as flight


class Watch:
    def __init__(self, policy):
        self.reset = net.Screen(policy)
        self.last = -1000
        self.request = -1000
        self.order = []
        self.clock = -1

    def decide(self, frame, k, u, t):
        if t <= self.clock:
            raise ValueError("Reversed clock")
        self.clock = t
        if not flight.relevant(frame.f, frame.b[k]):
            return u
        if self.reset.done and t - self.last >= 15 and (t - self.request >= 100):
            self.reset.reset()
        self.last = t
        finished = self.reset.done
        result = self.reset.decide(frame, k, u, t)
        if not finished and self.reset.done:
            when, sign, use, score, error, _ = self.reset.record
            self.request = t
            if when != t:
                raise ValueError("Wrong clock")
            self.order.append(dict(tick=t, k=k, sign=sign, use=use, score=score, error=error))
        return result
