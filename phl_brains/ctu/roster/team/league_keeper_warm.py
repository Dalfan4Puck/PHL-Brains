from __future__ import annotations

import phl_brains.ctu.roster.team.league_keeper_brain as net
import phl_brains.ctu.roster.team.league_keeper_field as field


class Screen(net.Screen):
    def decide(self, frame, k, u, t):
        result = super().decide(frame, k, u, t)
        if t != 0 or self.record is None:
            return result
        _, sign, _, value, sigma, x = self.record
        self.record = (0, sign, False, value, sigma, x)
        return u


class Watch(field.Watch):
    def __init__(self, policy):
        super().__init__(policy)
        self.reset = Screen(policy)
