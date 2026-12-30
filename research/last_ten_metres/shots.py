"""What we count as a shot, on target, a goal and a distance. One place, so that every study counts the same.

    from research.last_ten_metres.shots import found
    for shot in found(puck, body, touch, side, won):
        shot["metres"], shot["on"], shot["goal"]

Agreed between the studies of the last ten metres (issue 14) and of passes (issue 16):

* Hard shot: phl_brains.ctu.tracking.shots, 14 m/s or more.
* Soft shot: a skater's stick leaves the puck, its free flight from the next sample would hit the net, and there is no
  hard shot within four samples. Slow tap-ins, and quick ones from so close that the hard rule gives up.
* Moment and distance: the last sample with the puck at the stick. Distance is from the puck to the middle of the goal line.
* On target: straight free flight from the first sample after the stick ends between the posts and under the bar.
* Goal: it belongs to the last stick touch by a skater of the team that scored (research.when_to_shoot scorers).

Everything is turned so that the net attacked is at out = 0 and x runs along the goal line.
"""
import math

import numpy as np

from phl_brains.ctu.tracking import HALF, HEIGHT, shots

NET, HZ = 40.25924, 30
SKATERS = np.array([1, 1, 1, 1, 0] * 2, bool)
AT_STICK = .78                          # metres from blade to puck, the limit of tracking.shots
SAME = 4                                # samples between a stick touch and a hard shot that are the same shot
FAR = 99.                               # metres to a player who is not there


def gaps(puck, body, on=np.ones(10, bool)):
    """Metres from every blade to the puck."""
    gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=2)
    gap[:, ~on] = FAR
    return gap


def flight(p, side):
    """Where a puck in free flight passes the goal line: x and height, or None if it does not go there."""
    vz, out = side * p[5], NET - side * p[2]
    if vz <= .5 or out <= 0:
        return None
    t = out / vz
    return side * (p[0] + p[3] * t), p[1] + p[4] * t - 4.905 * t * t


def found(puck, body, touch, side, won=0, on=np.ones(10, bool), gap=None):
    """Every shot of one team in a clip at 30 Hz, in order. won: the side that scored at the end of the clip, or 0."""
    n, gap = len(puck), gaps(puck, body, on) if gap is None else gap
    team = [j for j in (range(4) if side > 0 else range(5, 9)) if on[j]]
    pace = np.linalg.norm(body[:, :, 2:4], axis=2)
    out = [dict(at=int(s["frame"]), actor=int(s["actor"]), hard=True) for s in shots(puck, gap, pace, SKATERS & on)
           if s["actor"] in team]
    left = [(int(q), team[j]) for q, j in np.argwhere(touch[:, team, 1] > 0)]           # the stick lets go of the puck
    for q, j in left:
        if q + 1 >= n or any(s["actor"] == j and abs(s["at"] - q) <= SAME for s in out):
            continue
        there = flight(puck[q + 1], side)
        if there and abs(there[0]) <= HALF and there[1] <= HEIGHT:
            close = np.flatnonzero(gap[max(0, q - 5):q + 1, j] < AT_STICK)
            out.append(dict(at=int(max(0, q - 5) + close[-1]) if len(close) else q, actor=j, hard=False))
    last = left[-1] if won == side and left else None
    for s in sorted(out, key=lambda s: s["at"]):
        t, next_ = s["at"], min(s["at"] + 1, n - 1)
        there = flight(puck[next_], side)
        s["metres"] = math.hypot(puck[t, 0], NET - side * puck[t, 2])
        s["aim"], s["height"] = there or (math.nan, math.nan)
        s["on"] = bool(there and abs(there[0]) <= HALF and there[1] <= HEIGHT)
        s["speed"] = float(np.linalg.norm(puck[next_, 3:6]))
        s["goal"] = bool(last and last[1] == s["actor"] and abs(last[0] - t) <= SAME + 1)
        s["let_go"] = min((q - t for q, j in left if j == s["actor"] and abs(q - t) <= SAME + 1), key=abs, default=math.nan)
        yield s
