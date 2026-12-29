from __future__ import annotations

import phl_brains.ctu.roster.team.league_keeper_brain as net


class Policy:
    def __call__(self, x):
        p = net.predict(self.models, x[None])
        change, gain, risk = net.select(p, self.mode)
        return (bool(change[0]), float(gain[0]), float(risk[0]))
