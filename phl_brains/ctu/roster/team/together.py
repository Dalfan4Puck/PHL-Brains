from __future__ import annotations

import phl_brains.ctu.roster.team.feeds as feeds
import phl_brains.ctu.roster.team.scrimmage as scrimmage
from phl_brains.ctu.roster.data import flat, length


class Wrist:
    """Keep the hold intent distinct. Only replace the active carry strategy."""

    def choose(self, *a, **kw):
        if kw.get("strategy") == "recover":
            kw["strategy"] = self.handling
        return self.wrist.choose(*a, **kw)


class Reader:
    def choose(self, frame, y, i, menu, shots, style, age):
        d = self.engine.choose(frame, y, i, menu, shots, style, age)
        proposed = menu.options if menu is not None else []
        extra = sum((hasattr(option, "high") for option in proposed))
        prefs = d.details["indices"]
        p, s = (prefs.get("pass"), prefs.get("shoot"))
        pass_ = d.details["passes"][p] if p is not None else {}
        shot = d.details["shots"][s] if s is not None else {}
        if p is not None:
            selected = proposed[p]
            diff = selected.catch - flat(frame.f[4:7])
            same = int(hasattr(selected, "high"))
            lead = frame.b[i, 0] * diff[1]
            against = frame.b[i, 0] * (y["s"][selected.receiver, 4] - frame.f[6])
            dist = length(diff)
        else:
            same, lead, against, dist = (-1, 0.0, 0.0, 0.0)
        own = frame.b[i]
        other = y["s"][(y["s"][:, 0] == -own[0]) & (y["s"][:, 2] == 0)]
        gap = length(other[:, 9:11] - flat(frame.f[4:7])).min(initial=120.0)
        rival = length(other[:, 3:5] - flat(own[4:7])).min(initial=120.0)
        self.calls.append(
            (
                len(proposed) - extra,
                extra,
                same,
                lead,
                against,
                dist,
                pass_.get("value", 0.0),
                pass_.get("delivery", 0.0),
                pass_.get("continued", 0.0),
                pass_.get("nextShot", 0.0),
                shot.get("blocked", 0.0),
                shot.get("width", 0.0),
                shot.get("height", 0.0),
                gap,
                rival,
                frame.f[0],
            )
        )
        return d


class Hockey(feeds.Extended, scrimmage.Unit):
    def begin(self, play):
        super().begin(play)
        self.reader.calls = []

    def horizon(self, frame, i, u):
        current, shots, info = super().horizon(frame, i, u)
        if self.outlets == "extend" or (self.outlets == "extra" and current is None):
            new = self.scout.menu(frame, self.y, i, u[i])
            current = feeds.combined(current, new)
        return (current, shots, info)
