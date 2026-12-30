"""What players of Puck say about scoring, held against the shots of people.

Players write the same advice again and again: shoot right after the puck has crossed the slot, high, beside the goalie, without a
wind-up, make him push again and again, pull the puck to the middle from a sharp angle, slide for hard turns, keep the puck in
front. facts() says for one shot whether each of these was done. SAYINGS says how to read the columns: 1 done, 0 not done, and not a
number where the advice does not apply. The sources are in README.md.
"""
import math

import numpy as np

from research.last_ten_metres.measure import HZ, STROKE, beside, possession, view
from research.last_ten_metres.shots import NET

LOOK = 90                               # samples: three seconds back
SIDE = .5                               # metres from the middle: the puck was clearly on that side
PUSH = .2, .3                           # the share of his tank that one push costs a goalie


def facts(clip, side, q):
    """The last three seconds before one shot, seen from the net."""
    me, n = q["actor"], len(clip.puck)
    a = max(0, q["at"] - LOOK)
    s, f = view(clip, side, me, a, min(n, q["at"] + 2)), q["at"] - a
    first = max(possession(clip.own, me, q["at"])[0] - a, 0)
    b, had = max(f - STROKE, 0), slice(max(f - 15, first, 0), f + 1)
    # The puck crossed the middle: it was half a metre on the other side, and this long ago it came over
    now = np.sign(s.x[f]) or 1.
    other = np.flatnonzero(now * s.x[:f + 1] <= -SIDE)
    over = np.flatnonzero(now * s.x[:f + 1] <= 0)
    crossed = (f - over[-1]) / HZ if len(other) else math.inf
    # How often it turned round on its way across the goal mouth, by a metre or more
    turns, low, high, way = 0, s.x[0], s.x[0], 0
    for x in s.x[:f + 1]:
        low, high = min(low, x), max(high, x)
        if way >= 0 and high - x >= 1:
            turns, way, low = turns + (way > 0), -1, x
        elif way <= 0 and x - low >= 1:
            turns, way, high = turns + (way < 0), 1, x
    drop = -np.diff(s.tank[:f + 1])
    angle = np.degrees(np.arctan2(np.abs(s.x), s.out))
    shot = clip.puck[min(q["at"] + 1, n - 1)] * side
    aim = q["aim"] if math.isfinite(q["aim"]) else math.nan
    past = beside(shot[0], NET - shot[2], s.gx[f], s.gout[f], aim) if math.isfinite(aim) else math.nan
    second = max(0, f - HZ)
    tank = float(s.tank[f]) if s.tank.any() else math.nan           # the attack recordings have neither stamina nor keys
    keys = 1. if clip.flag.any() else math.nan
    return dict(crossed=min(crossed, 9.), turns=turns, pushes=int(((drop > PUSH[0]) & (drop < PUSH[1])).sum()) + 0 * tank, tank=tank,
                down=float(s.down[f]), wind_up=float(s.gap[had].max()) if f > first else math.nan,
                sharp_before=float(angle[second]) if s.out[second] > 0 else 90., sharp=float(angle[f]), behind=float((s.out[:f + 1] < 0).any()),
                far_post=float(aim * s.x[f] < 0) if abs(s.x[f]) >= SIDE and math.isfinite(aim) else math.nan, past=abs(past),
                slid=keys * s.slide[second:b + 1].any(), slid_share=keys * s.slide[second:b + 1].mean(),
                in_front=float(((np.abs(s.side[had]) < .5) & (s.ahead[had] > 1)).mean()),
                stick=float(np.hypot(np.diff(s.blade_side[second:b + 1]), np.diff(s.blade_ahead[second:b + 1])).sum()))


def yes(mask, of=True):
    """1 where it was done, 0 where not, not a number where it does not apply."""
    return np.where(of, np.asarray(mask, float), np.nan)


SAYINGS = {
    "Shoots within half a second after the puck has crossed the middle": lambda s: yes(s["crossed"] <= .5),
    "Shoots high, 0.8 m or more at the line": lambda s: yes(s["height"] >= .8, s["on"] > 0),
    "Shoots 0.75 m or more past the middle of the goalie": lambda s: yes(s["past"] >= .75),
    "High and past the goalie": lambda s: yes((s["height"] >= .8) & (s["past"] >= .75), s["on"] > 0),
    "Through the goalie: low, within 0.25 m of his middle": lambda s: yes((s["height"] < .4) & (s["past"] < .25), s["on"] > 0),
    "No wind-up: the blade stays within 0.8 m of the puck": lambda s: yes(s["wind_up"] < .8, np.isfinite(s["wind_up"])),
    "Makes him push twice or more in the last 3 seconds": lambda s: yes(s["pushes"] >= 2, np.isfinite(s["pushes"])),
    "The goalie's tank is under a half": lambda s: yes(s["tank"] < .5, np.isfinite(s["tank"])),
    "The puck turned round across the goal mouth twice or more": lambda s: yes(s["turns"] >= 2),
    "From a sharp angle: pulls it to the middle first": lambda s: yes(s["sharp"] <= s["sharp_before"] - 15, s["sharp_before"] >= 45),
    "Far post": lambda s: yes(s["far_post"] > 0, np.isfinite(s["far_post"])),
    "Slides in the last second": lambda s: yes(s["slid"] > 0, np.isfinite(s["slid"])),
    "Puck in front of him, not beside": lambda s: yes(s["in_front"] >= .5),
    "Quiet stick: under 5 m of blade in the last second": lambda s: yes(s["stick"] < 5),
    "Comes from behind the net": lambda s: yes(s["behind"] > 0),
}
