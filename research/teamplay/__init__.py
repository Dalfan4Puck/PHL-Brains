"""One local controller per side for offline Puck research.

Call reset() once at the start of each leg. At each 30 Hz decision, step(obs, roles)
receives all four skater rows together. There are no hidden commands or targets.
"""

from collections import deque

import numpy as np

from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import skater

FEATURES = FIELDS[:-8]
TEAMS = (0, 5)
N = len(FEATURES)
LOW = np.array([-1, -1, 0, 0, 0, -4, -25, -92.5], "f")
HIGH = np.array([1, 1, 1, 1, 1, 4, 80, 92.5], "f")


def _roles(roles):
    a = np.asarray(roles)
    if a.shape != (4,) or not np.isin(a, [0, 1, 2]).all():
        raise ValueError("Expected four roles, 0 absent, 1 forward, 2 defence")
    return a.astype("<i4")


def _matrix(actions):
    a = np.asarray(actions)
    if a.shape != (4, len(CONTROLS)) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Need four finite rows of eight numeric controls")
    return a


def decode(scores, roles):
    """Optional head decoder with the same quantization as a single skater."""
    a = np.clip(_matrix(scores), LOW, HIGH).astype("<f4")
    a[:, 2:5] = a[:, 2:5] >= 0.5
    j = [0, 1, 5]
    a[:, j] = np.sign(a[:, j]) * np.floor(np.abs(a[:, j]) + 0.5)
    a[_roles(roles) == 0] = 0
    return a


def checked(actions, roles):
    """Strict by default. Invalid actions are reported before they can reach physics."""
    a = _matrix(actions)
    if (a < LOW).any() or (a > HIGH).any() or not np.equal(a[:, :6], np.rint(a[:, :6])).all():
        raise ValueError("Illegal discrete controls or stick angles, see teamplay.decode")
    if np.any(a[_roles(roles) == 0]):
        raise ValueError("Nonzero action in an empty skater row")
    return a.astype("<f4", copy=True)


def observe(b, previous, puck, roles, side, t, ticks):
    """Read four views. side 0 means slots 0..3, side 1 means 5..8.

    b, puck are current. previous is the original roster three decisions ago.
    Role and colour permutations affect only this call. Never move a goalie.
    """
    if side not in (0, 1) or not 0 <= t < ticks:
        raise ValueError("Invalid side or time")
    start = TEAMS[side]
    full = np.asarray(roles)
    if full.shape != (10,) or b.shape != (10, 48) or previous.shape != (10, 48) or np.shape(puck) != (6,):
        raise ValueError("Expected a full roster, its history and six puck values")
    group = _roles(full[start : start + 4])
    rows = np.zeros((4, N), "<f4")
    for j in np.flatnonzero(group):
        # Reuse the frozen perspective code. Only the observer must occupy
        # the forward socket. Other players keep their roles when reordered.
        index = np.arange(10)
        index[start], index[start + j] = start + j, start
        role = full[index]
        role[start] = 1
        x = skater.view(b[index], previous[index], puck, role, start, np.zeros(8), t, ticks)
        rows[j] = [x[k] for k in FEATURES]
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite observation")
    return rows, group


class Shift:
    """A paired local match with shared observations for a team's skaters.

    None means leave the entire side at its house settings. With entry_only
    only the first active slot of a custom side takes actions. Every other
    slot keeps all house substeps. A skater with an entry gets normal CTU
    interpolation between successive 30 Hz targets.
    """

    def __init__(self, opening, ticks, red=None, blue=None, *, entry_only=False):
        if not 1 <= ticks <= 900 or len(opening.b) <= skater.LAG:
            raise ValueError("Bad length or missing roster history")
        if red is not None and red is blue:
            raise ValueError("Construct one controller per side, including in self play")
        self.roles = opening.roles.copy()
        self.lag = deque(opening.b[-skater.LAG - 1 : -1].copy(), maxlen=skater.LAG)
        self.ticks, self.n = ticks, 0
        self.controllers = (red, blue)
        self.mask = np.zeros(10, bool)
        for side, agent in enumerate(self.controllers):
            if agent is None:
                continue
            start = TEAMS[side]
            active = _roles(self.roles[start : start + 4]) > 0
            if not active[0]:
                raise ValueError("No skater to control on this side")
            if entry_only:
                active[1:] = False
            self.mask[start : start + 4] = active
            agent.reset()

    def step(self, frame, commands, wrists, record=None):
        if self.n >= self.ticks or frame.f[0] != self.n:
            raise ValueError("Missing, duplicate or late decision")
        # Do not lend the policy writable references to the game, the other
        # team's action, the history, the goalie calls or stock commands.
        out = np.array(commands, copy=True)
        if out.shape != (10, 12) or out.dtype.kind != "f":
            raise ValueError("Bad house controls")
        path = {k: np.array(v, copy=True) for k, v in wrists.items() if not self.mask[k]}
        for side, agent in enumerate(self.controllers):
            if agent is None:
                continue
            obs, roles = observe(frame.b, self.lag[0], frame.f[4:10], self.roles, side, self.n, self.ticks)
            a = checked(agent.step(obs.copy(), roles.copy()), roles)
            if record is not None:
                record(self.n, side, obs, roles, a.copy())
            start = TEAMS[side]
            for j in np.flatnonzero(self.mask[start : start + 4]):
                out[start + j, :8] = a[j]
                out[start + j, 8:] = 0
        self.lag.append(frame.b.copy())
        self.n += 1
        return out, path
