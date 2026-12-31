"""Let the real 1v1 contest teach when to risk a release. Only the skater's own delayed view is used."""

import numpy as np
from phl_brains import FIELDS
from . import shooter, clearance

# Earliest start of a *fresh* evaluation. The skater still controls the puck during the wait.
DELAYS = (0, 4, 9, 18)
# Try a reach either way or a burst, separately or together. No knowledge of a rival's decision.
CHECKS = (0, 8, 9, 6, 7, 12, 13)
HORIZON = 46


def actions(defending):
    if defending:
        return clearance.ACTIONS[list(CHECKS)].copy()
    return np.column_stack([np.arange(len(DELAYS)) == 0, DELAYS, np.eye(len(DELAYS))]).astype("f")


def situation(x, old, offer, plan):
    """Include where the rival's blade is going relative to the current shot. No opponent commands."""
    o = np.array([x[k] for k in FIELDS], "f")
    puck = o[15:17]
    blade = o[24:26]
    rival = o[86:88]
    theirs = o[80:82]
    gap = rival - puck
    approach = o[84:86] - o[19:21]
    goal = o[30:32] - puck
    up = goal / max(0.1, np.linalg.norm(goal))
    right = np.array([up[1], -up[0]], "f")
    angle = old[0] * o[14] - old[1] * o[13]
    # Player velocity is only a proxy for what the stick could reach.
    path = []
    for duration in (0, 0.10, 0.20, 0.30):
        trial = gap + approach * duration
        path.extend([trial @ up, trial @ right, np.linalg.norm(trial)])
    # Power candidates include a tail. Pulse commands the first eight targets,
    # then follows the actual wrist back to its normal pose.
    wrist = np.asarray(plan).reshape(-1, 3)[:8]
    if len(wrist) != 8:
        raise ValueError("Incomplete release plan")
    return np.r_[
        o[2:10],
        o[10],
        o[13:33],
        o[36:43],
        o[80:92],
        o[128:140],
        o[152:],
        angle,
        old[7],
        old[3],
        old[4],
        gap,
        rival - blade,
        blade - puck,
        theirs - puck,
        path,
        wrist.ravel(),
        offer["finish"],
        offer["target"],
    ].astype("f")


class Timing(shooter.Release):
    """Reassess the lane at the end of a delay. Never swing from a stale plan."""

    def __init__(self, engine, select, once=False):
        self.select = select
        self.once = once
        super().__init__(engine)

    def reset(self):
        super().reset()
        self.tick = -1
        self.first = None
        self.wait = self.changes = self.key = self.rest = 0
        self.merit = 0.0
        self.detail = [0.0] * 4

    def act(self, o, one, prior, order):
        self.tick += 1
        self.key = 0
        if self.rest:
            self.rest -= 1
        if o[0, 9] or not o[0, 40]:
            self.wait = 0
        result = super().act(o, one, prior, order)
        self.detail = [self.key, self.merit, self.wait, float(self.key > 0)]
        return result

    def offer(self, x, old):
        if self.wait:
            self.wait -= 1
            return -1.0, None
        age, plan = super().offer(x, old)
        if plan is None or self.rest or (self.once and self.first is not None):
            return age, plan
        cue = situation(x, old, self.offers[-1], plan)
        if self.first is None:
            self.first = self.tick, cue.copy()
        self.key, self.merit = self.select(cue)
        if not 0 <= self.key < len(DELAYS):
            raise ValueError("Invalid timing")
        self.rest = HORIZON
        if self.key:
            self.wait = DELAYS[self.key] - 1
            self.changes += 1
            return -1.0, None
        return age, plan
