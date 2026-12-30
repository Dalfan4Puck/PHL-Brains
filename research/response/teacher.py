"""A single-seat teacher of loose-puck receptions. A call never changes the match.

Supply the same compact arrays as research.brain.house.House. The boolean
selects a lesson. Discard the order when it is false. No shot or pass picker.
"""

from collections import deque
from copy import copy
from pathlib import Path

import numpy as np

from phl_brains.ctu import protocol, skater
from research.teamplay import FEATURES, checked

from . import verify
from .course import Cover
from .incoming import Receive

SLOTS = (0, 1, 2, 3, 5, 6, 7, 8)


def _row(puck, body, flag):
    p, b, f = (np.asarray(x, dtype="f") for x in (puck, body, flag))
    if (p.shape, b.shape, f.shape) != ((6,), (10, 13), (10, 7)):
        raise ValueError("Expected puck (6,), body (10, 13), flag (10, 7)")
    if not (np.isfinite(p).all() and np.isfinite(b).all() and np.isfinite(f).all()):
        raise ValueError("Non-finite observation")
    return p.copy(), b.copy(), f.copy()


def _relative(puck, player):
    x, z = puck[0] - player[0], puck[2] - player[1]
    dx, dz = puck[3] - player[2], puck[5] - player[3]
    gap = puck[:3] - player[7:10]
    return float(x*x + z*z), float(dx*dx + dz*dz), float(gap @ gap)


def _answers(folder, n):
    from research.brain import apprentice, player

    root = verify(folder, incoming=True)
    settings = dict(style=apprentice.style("teacher"), seed=0, **apprentice.NIGHT)
    actor = player.Player(root / "pupil-b-brain.npz", **settings)
    master = Receive(Cover(actor), root)
    for _ in range(n):
        # Share read-only weights. Everything else belongs to the current rink.
        arm = copy(master)
        arm.base = Cover(player.Player(actor.brain, **settings))
        arm.reset()
        yield arm


class Incoming:
    """One skater in each of n rinks. Seats 0..3 are red and 5..8 are blue."""

    def __init__(self, seat=0, n=1, weights=Path("local/response"), settle=0):
        if not isinstance(settle, int) or not 0 <= settle <= 30:
            raise ValueError("Use 0 to 30 decisions to finish a reception")
        self.settle = settle
        if seat not in SLOTS or not isinstance(n, int) or n < 1:
            raise ValueError("Expected a skater seat and at least one rink")
        self.seat = int(seat)
        self.n = n
        self.state = [None] * n
        self.arms = list(_answers(Path(weights), n))

    def _index(self, i):
        if not isinstance(i, (int, np.integer)) or not 0 <= i < self.n:
            raise IndexError("Unknown rink")

    def begin(self, i, puck, body, flag, hand, roles, aim=None):
        """Past first and current row last. Only the most recent four are needed."""
        self._index(i)
        h, r = np.asarray(hand, "f"), np.asarray(roles)
        if h.shape != (10,) or r.shape != (10,) or not np.isin(r, [0, 1, 2, 3]).all():
            raise ValueError("Expected ten hands and roles")
        if not np.isin(h[(r == 1) | (r == 2)], [-1, 1]).all():
            raise ValueError("Skaters need a hand")
        if not len(puck) or not len(puck) == len(body) == len(flag):
            raise ValueError("Supply the same nonzero history length for each input")
        history = deque((_row(*z) for z in zip(puck[-4:], body[-4:], flag[-4:])), maxlen=4)
        while len(history) < 4:
            history.appendleft(history[0])
        side = (self.seat // 5) * 5
        order = np.arange(10)
        order[side], order[self.seat] = self.seat, side
        self.state[i] = dict(
            hand=h.copy(), roles=r.astype("i4"), order=order, side=side, history=history,
            k=0, recent=0, firm=0, active=False, prev=None, left=0,
        )
        arm = self.arms[i]
        arm.base.who.shifts = 0
        arm.reset()
        return self._ask(i, aim)

    def step(self, i, puck, body, flag, aim=None):
        """Read the next observation at 30 Hz. No orders from other players are needed."""
        self._index(i)
        state = self.state[i]
        if state is None:
            raise ValueError("Call begin before step")
        state["history"].append(_row(puck, body, flag))
        state["k"] += 1
        return self._ask(i, aim)

    def _ask(self, i, aim):
        from research.brain.house import rows

        s, seat, arm = self.state[i], self.seat, self.arms[i]
        q, b, f = s["history"][-1]
        no = np.zeros(8, "f"), False
        if s["roles"][seat] not in (1, 2):
            return no
        if aim is not None:
            aim = np.asarray(aim, "f")
            if aim.shape != (10, 2) or not np.isfinite(aim[seat]).all():
                raise ValueError("Expected the current aim, shape (10, 2)")

        # A cheap distance check rejects far players before building an observation.
        # Retain the short possession lockout even if the teacher didn't play the touch.
        d2, v2, gap2 = _relative(q, b[seat])
        old_firm, old_recent = s["firm"], s["recent"]
        ready = not f[seat, 3] and q[1] < 0.30 and gap2 < 0.96**2 and d2 < 3.13**2
        s["firm"] = old_firm + 1 if ready else 0
        close = gap2 < 0.88**2 and v2 < 8**2 and q[1] < 0.5
        at_blade = gap2 < 0.46**2 or (close and (v2 < 2.5**2 or s["firm"] >= 3))
        s["recent"] = 12 if at_blade and q[1] < 0.24 else max(0, old_recent - 1)
        follow = s["left"] > 0 and gap2 < 1.55**2 and d2 < 3.5**2 and v2 < 12**2 and q[1] < 0.31 and not f[seat, 3]
        s["left"] = s["left"] - 1 if follow else 0
        if not follow and (s["recent"] or d2 > 4.66**2 or gap2 > 2.37**2 or q[1] > 0.31
                or f[seat, 3] or v2 < 1.09**2 or v2 > 17.31**2):
            s["active"] = False
            s["prev"] = None
            return no

        k = s["k"]
        dt = np.asarray([protocol.timing(k - j) / 100 for j in range(4, 0, -1)])
        poses, _ = rows(*map(np.stack, zip(*s["history"])), s["hand"], s["roles"], dt)
        order, side = s["order"], s["side"]
        roster = s["roles"][order]
        roster[side] = 1
        sensors = skater.view(poses[-1, order], poses[0, order], q, roster, side, np.zeros(8), k, max(900, k + 1))
        obs = np.zeros((4, len(FEATURES)), "f")
        obs[0] = [sensors[key] for key in FEATURES]
        roles = np.array([1, 0, 0, 0], "i4")
        if not s["active"]:
            arm.base.who.shifts = 0
            arm.reset()
        arm.firm, arm.recent = old_firm, old_recent

        # This is an off-policy lesson. Sync to the observed wrist, not our unplayed suggestion.
        if k or aim is not None:
            last = f[seat, [4, 5, 0, 1, 2, 6]]
            wrist = protocol.angles(poses[-1])[seat] if aim is None else aim[seat]
            actual = np.concatenate([last, wrist]).astype("f")
            previous = s["prev"]
            if arm.prev is not None and not np.allclose(arm.prev, actual[5:], atol=1e-3, rtol=0):
                arm.trace = arm.early_plan = None
            old = s["history"][-2][1][seat]
            heading = np.array([-old[4], old[5]], "f") * (1 if side == 0 else -1)
            arm.heading = heading
            arm.base.heading = np.repeat(heading[None], 4, axis=0)
            arm.prev = actual[5:].copy()
            arm.previous = actual[:5].copy()
            arm.base.last = np.zeros((4, 8), "f")
            arm.base.last[0] = actual
            if previous is not None:
                arm.rate = arm.prev - previous
            s["prev"] = arm.prev.copy()

        before = arm.proposals
        answer = checked(arm.step(obs, roles), roles)
        s["active"] = True
        if arm.proposals > before:
            s["left"] = self.settle
            return answer[0].copy(), True
        return (answer[0].copy(), True) if follow else no
