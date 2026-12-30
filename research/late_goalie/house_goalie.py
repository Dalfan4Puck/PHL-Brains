"""The real house goalie without the game, many at once, and able to branch: same past, several futures.

His own networks decide (the public house weights that `python -m phl_brains match verify` downloads). The pond's body skates
(benchmarks/pond). Needs PyTorch and SciPy.

    from research.late_goalie.house_goalie import Live, opening, quiet_torch, settled
    with quiet_torch():
        g = Live([opening(f, b), ...])        one per rink. f is 34 x 12 and b is 34 x 2 x 48 (skater, goalie): the last 34 frames
        g.step(puck, skater)                  one decision. puck is n x 6 (place, speed), skater is n x 48. Returns his 12 commands
        g.place                               n x 4: sideways, metres out from the goal line, and both speeds, as the attacker sees them
        g.saving                              the save he has committed to (a number in guard.NAMES), or -1
        h = g.fork([0, 0, 1])                 new goalies with the same past as these rinks, to try several futures
        g = settled(puck, skater)             without a history: he stood at home, then the puck came here in a straight line

The skater attacks +z. turned() turns the other end of the rink around. What he cannot do here: touch the puck. After his first
touch in the game the two goalies are no longer comparable. How well he fits the game: python -m research.late_goalie.check
"""

import collections
import copy
import types
from contextlib import contextmanager

import numpy as np
import torch

from benchmarks.pond import bodies, ice
from benchmarks.pond.pond import quick_cross
from phl_brains.ctu import house, openings
from phl_brains.ctu.openings import Opening
from phl_brains.ctu.protocol import Frame, angles, timing
from phl_brains.ctu.roster.team import game, state

NET = 40.25924
SKATER, GOALIE = 0, 9                                       # their places among the ten players
SPIN = np.array([0, 0, 0, 1, 0, 0, 0], "f")
ROLES = np.zeros(10, "i4")
ROLES[[SKATER, GOALIE]] = 1, 3
TICK = np.cumsum([0] + [timing(k) for k in range(600)])     # steps of 10 ms before every decision
ICE = ice.load()
SPRING = np.array(ICE["SPRING"], float)


@contextmanager
def quiet_torch():
    """One thread, no gradients, and the pond's fast cross product. Everything below has to run inside."""
    torch.set_num_threads(1)
    with torch.inference_mode(), quick_cross():
        yield


def opening(f, b, name="Shot"):
    """f 34 x 12, b 34 x 2 x 48 (skater, goalie), as in research/flight/goalie.py."""
    players = np.zeros((34, 10, 48), "f")
    players[:, [SKATER, GOALIE]] = b
    return Opening(name, "shot", 0, np.array(f, "f"), players, ROLES.copy(), SPIN.copy(), "1v0-g")


# ------------------------------------------------------------------ one house team per rink, cheap to copy

def nothing(bench, frame, commands):
    """The house team also plans passes and shots of the skater. He is ours, so leave that out. The goalie's commands stay the same."""
    bench.plan[:, 9], bench.plan[:, 10:] = -1, 0
    return commands


_first = None


def first():
    """The house team as loaded from disk. Every rink gets a twin of it."""
    global _first
    if _first is None:
        _first = house.load()
        bench = _first.skating.benches[0]
        bench.modify = types.MethodType(nothing, bench)
        bench.wrists = types.MethodType(lambda *a: {}, bench)
    return _first


SHARED = (torch.nn.Module, torch.Tensor, type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, str, bytes,
          int, float, bool, type(None), np.generic, np.dtype)
BIG = 5000                                                  # tables with more numbers than this are never written to


def twin(o, memo=None):
    """A copy with its own memory that shares the networks and the big tables."""
    memo = {} if memo is None else memo
    if isinstance(o, SHARED):
        return o
    if id(o) in memo:
        return memo[id(o)][0]

    def keep(c):
        memo[id(o)] = c, o
        return c

    if isinstance(o, np.ndarray):
        return keep(o if o.size > BIG else o.copy())
    if isinstance(o, types.MethodType):
        return types.MethodType(o.__func__, twin(o.__self__, memo))
    if isinstance(o, dict):
        c = keep(copy.copy(o))
        c.clear()
        c.update((twin(k, memo), twin(v, memo)) for k, v in o.items())
        return c
    if isinstance(o, (list, collections.deque)):
        c = keep(copy.copy(o))
        c.clear()
        c.extend([twin(v, memo) for v in o])
        return c
    if isinstance(o, (tuple, set, frozenset)):
        v = [twin(q, memo) for q in o]
        return keep(type(o)(*v) if hasattr(o, "_fields") else type(o)(v))
    if not isinstance(getattr(o, "__dict__", None), dict):
        return keep(copy.copy(o))
    c = keep(type(o).__new__(type(o)))
    vars(c).update({k: twin(v, memo) for k, v in vars(o).items()})
    return c


class One:
    """What one goalie carries along: his team's memory, his body, his stick."""

    def __init__(self, team, scene):
        self.team = team
        team.skating.assign(1)
        team.begin(scene)
        self.b, self.k = scene.b[-1].copy(), 0
        self.extra = np.zeros((10, 12), "f4")
        self.extra[:, :2] = angles(self.b)
        self.man = bodies.Body(self.b[GOALIE], self.extra[GOALIE, :2])
        self.pose, self.past = self.man.pose.copy(), self.man.past.copy()

    def twin(self):
        o = object.__new__(One)
        o.team, o.man, o.k = twin(self.team), copy.deepcopy(self.man), self.k
        o.b, o.extra, o.pose, o.past = self.b.copy(), self.extra.copy(), self.pose.copy(), self.past.copy()
        return o

    def frame(self, puck, skater, aim):
        b, f, extra = self.b.copy(), np.zeros(12, "f4"), self.extra.copy()
        b[SKATER] = skater
        f[0] = f[2] = self.k
        f[4:10] = puck
        extra[SKATER, :2] = angles(b[:1])[0] if aim is None else aim
        return Frame(f, SPIN.copy(), b.astype("f4"), extra)


class Live:
    """Goalies of many rinks. The rinks may stand at different times."""

    def __init__(self, scenes):
        self.men = [One(twin(first()), scene) for scene in scenes]

    def __len__(self):
        return len(self.men)

    @property
    def place(self):
        return np.array([[o.man.x, NET - o.man.z, o.man.vx, -o.man.vz] for o in self.men])

    @property
    def rows(self):
        return np.array([o.b[GOALIE] for o in self.men])

    @property
    def saving(self):
        return np.array([o.team.active[GOALIE][0] if GOALIE in o.team.active else -1 for o in self.men])

    def fork(self, rows):
        new = object.__new__(Live)
        new.men = [self.men[i].twin() for i in rows]
        return new

    def some(self, rows):
        new = object.__new__(Live)
        new.men = [self.men[i] for i in rows]
        return new

    def look(self, frames):
        """The big network of the house team for all rinks in one go. The team asks it at every third decision."""
        bench = lambda i: self.men[i].team.skating.benches[0]
        ask = [i for i, o in enumerate(self.men) if o.k % bench(i).stride == 0]
        if not ask:
            return
        x, z = [], []
        for i in ask:
            b, f = frames[i].b.copy(), frames[i].f.copy()
            b[:, 46:] = f[10:] = 0
            past_f, past_b = list(bench(i).f) + [f], list(bench(i).b) + [b]
            seen = state.observed(np.stack(past_f[-game.HISTORY - 1:]), np.stack(past_b[-game.HISTORY - 1:]), bench(i).roles)
            x.append(seen[0])
            z.append(seen[1])
        x, z = torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(z))
        y = bench(0).model(x, z)
        for k in ("soon", "drive", "face", "threat", "recipient"):
            y[k] = y[k].softmax(-1)
        for k in ("retain", "zone"):
            y[k] = y[k].sigmoid()
        y["recipient"] *= y["mates"]
        y["threat"] *= y["rivals"]
        y["s"], y["x"] = z, x
        for j, i in enumerate(ask):
            bench(i).cached = {k: v[j].numpy() for k, v in y.items()}

    def step(self, puck, skater, aim=None, batch=True, only=None):
        """One decision. aim is the skater's last wrist aim, n x 2 (he hardly looks at it). only: the rinks that go on, the others
        stand still in time."""
        if only is not None:
            return self.some(only).step(np.asarray(puck)[only], np.asarray(skater)[only], None if aim is None else np.asarray(aim)[only], batch)
        if not self.men:
            return np.zeros((0, 12))
        frames = [o.frame(p, r, None if aim is None else aim[i]) for i, (o, p, r) in enumerate(zip(self.men, puck, skater))]
        steps = [timing(o.k) for o in self.men]
        if batch:
            self.look(frames)
        commands = []
        for o, frame in zip(self.men, frames):
            commands.append(o.team.step(frame)[GOALIE].copy())
            o.team.skating.benches[0].cached = None
        for n in (3, 4):
            self.skate([i for i, m in enumerate(steps) if m == n], commands, n)
        return np.array(commands)

    def skate(self, group, commands, n):
        """Move the bodies and sticks of these rinks by n steps of 10 ms."""
        if not group:
            return
        for i in group:
            self.men[i].man.move(commands[i], commands[i][5:8], n)
        plan = np.stack([self.men[i].man.plan(SPRING) for i in group])[:, None]
        pose, past = (np.stack([getattr(self.men[i], k) for i in group])[:, None] for k in ("pose", "past"))
        nowhere = ice.Puck(np.tile([0., .0762, 0.], (len(group), 1)), np.zeros((len(group), 3)), params=ICE)
        out = nowhere.step(plan, pose, past, np.ones((len(group), 1), bool), rink=False)
        for j, i in enumerate(group):
            o = self.men[i]
            o.man.settle(out["blades"][j, 0], past[j, 0].copy())
            o.pose, o.past = o.man.pose.copy(), past[j, 0].copy()
            o.b[GOALIE], o.extra[GOALIE, :2], o.extra[GOALIE, 11] = o.man.row, o.man.aim, o.man.lateral
            o.k += 1


# ------------------------------------------------------------------ helpers

def settled(puck, skater, seconds=1.5):
    """n goalies who have watched the puck (n x 6) come in a straight line at its present speed. They begin at home, ready."""
    with np.load(openings.__file__.replace("openings.py", "openings.npz"), allow_pickle=False) as z:
        him = z["b"][0, -1, GOALIE].astype(float)
    puck, skater, n, k = np.asarray(puck, float), np.asarray(skater, float), len(puck), 3 * round(10 * seconds)

    def before(t):
        p, b = puck.copy(), skater.copy()
        p[:, [0, 2]] -= puck[:, [3, 5]] * t
        b[:, [4, 6]] -= skater[:, [11, 13]] * t
        return p, b

    scenes = []
    for i in range(n):
        f, b = np.zeros((34, 12)), np.zeros((34, 2, 48))
        f[:, 0], b[:, 1] = np.arange(-33, 1), him
        for j in range(34):
            p, r = before((k + 33 - j) / 30)
            f[j, 4:10], b[j, 0] = p[i], r[i]
        scenes.append(opening(f, b))
    g = Live(scenes)
    for j in range(k):
        g.step(*before((TICK[k] - TICK[j]) / 100))
    return g


def turned(puck, row):
    """The same moment seen from the other end, for skaters who attack -z."""
    p, b = np.array(puck, float), np.array(row, float)
    p[:, [0, 2, 3, 5]] *= -1
    b[:, 0] = 1
    for i in (4, 11, 14, 22, 29, 32):
        b[:, [i, i + 2]] *= -1
    for i in (7, 25):
        b[:, i:i + 4] = np.stack([b[:, i + 2], b[:, i + 3], -b[:, i], -b[:, i + 1]], 1)
    return p, b
