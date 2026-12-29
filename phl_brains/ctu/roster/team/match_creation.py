from __future__ import annotations

import phl_brains.ctu.roster.team.possession as possession


class Log:
    def choose(self, frame, y, i, menu, shots, style, age):
        if not self.outer.calls:
            self.entries = []
        d = self.policy.choose(frame, y, i, menu, shots, style, age)
        q = d.details
        indices = q["indices"]
        p = q["passes"][indices["pass"]] if "pass" in indices else {}
        s = q["shots"][indices["shoot"]] if "shoot" in indices else {}
        modes = possession.MODES
        self.entries.append(
            (
                frame.f[0],
                i,
                modes.index(q["priorAction"]),
                modes.index(d.action),
                q["priorIndex"],
                d.index,
                p.get("receiver", -1),
                q.get("shotCost", 0.0),
                q.get("continuationWeight", 1.0),
                p.get("cleanCatch", 0.0),
                p.get("teammateChance", 0.0),
                p.get("teammateShot", 0.0),
                p.get("creation", 0.0),
                p.get("value", 0.0),
                s.get("opportunity", 0.0),
                s.get("scoringForecast", 0.0),
            )
        )
        return d
