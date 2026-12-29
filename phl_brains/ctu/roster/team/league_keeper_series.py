from __future__ import annotations

import phl_brains.ctu.roster.team.league_keeper_team as prior
from phl_brains.ctu.roster.team.crease_return import BetweenSaves
from phl_brains.ctu.roster.team.net_react import React
from phl_brains.ctu.roster.team.value_lawly_attach import Wrapper


class Match:
    def begin(self, play):
        self.guards = None
        return super().begin(play)

    def step(self, frame):
        u = super().step(frame)
        if self.guards is None:
            if frame.f[0] != 0:
                raise ValueError("First input")
            agent = self.experiment
            self.guards = {k: agent.layer.Watch(agent.policy) for k in prior.SLOTS if frame.b[k, 0]}
        return prior.apply(self.guards, frame, u)


class GoalieSeries(Match, Wrapper, BetweenSaves, React):
    pass
