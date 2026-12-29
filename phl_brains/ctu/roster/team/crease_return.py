from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.crease_model as skate
import phl_brains.ctu.roster.team.crease_target as anchor
import phl_brains.ctu.roster.team.game as game
from phl_brains.ctu.roster.data import body_axes, flat, length

BRAKE = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype="<f4")

COAST = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4")

H = 15

KEYS = np.array([0, 1, 2, 3, 4, 10], dtype="<i8")

MENU = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
        [-1.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
        [1.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
    ],
    dtype="<f4",
)

NET = 40.25924

SECONDS = np.array(
    [
        0.10000000149011612,
        0.20000000298023224,
        0.30000001192092896,
        0.4000000059604645,
        0.5,
        0.6000000238418579,
        0.699999988079071,
        0.800000011920929,
        0.9000000357627869,
        1.0,
        1.100000023841858,
        1.2000000476837158,
        1.3000000715255737,
        1.399999976158142,
        1.5,
    ],
    dtype="<f4",
)

WEIGHT = np.array(
    [
        0.032608695328235626,
        0.03540372475981712,
        0.03819875791668892,
        0.040993787348270416,
        0.04378882050514221,
        0.04658384993672371,
        0.049378883093595505,
        0.0521739162504673,
        0.0549689419567585,
        0.057763975113630295,
        0.06055900827050209,
        0.06335403770208359,
        0.06614907085895538,
        0.06894410401582718,
        0.28913044929504395,
    ],
    dtype="<f4",
)


def library():
    constant = np.repeat(MENU[:, None], H, axis=1)
    moves = [constant]
    for cut, finish in [(6, BRAKE), (10, COAST)]:
        u = constant.copy()
        u[:, cut:] = finish
        moves.append(u)
    short = constant.copy()
    short[:, :4] = BRAKE
    moves.append(short)
    return np.concatenate(moves)


LIB = library()


def alternatives(prior):
    if prior is None:
        return LIB
    current = np.concatenate([prior[1:], prior[-1:]], axis=0)
    q = np.broadcast_to(current, (len(MENU), H, len(KEYS))).copy()
    r = q.copy()
    q[:, :3] = MENU[:, None]
    r[:, 5:] = MENU[:, None]
    return np.concatenate([current[None], LIB, q, r])


def cage(x, z):
    dx = np.abs(x) - 1.68
    dz = np.abs(z + (40.72 - NET)) - 0.86
    return np.minimum(np.maximum(dx, dz), 0.0) + np.hypot(np.maximum(dx, 0.0), np.maximum(dz, 0.0))


def travel(x, z, g, lr):
    direct = np.hypot(x - g[:, 0], z - g[:, 1])
    edge = 2.45 * lr
    front = 1.05
    rear = -2.05
    first = np.hypot(x - edge, z - front)
    last = np.hypot(edge - g[:, 0], front - g[:, 1])
    back = np.hypot(x - edge, z - rear) + (front - rear)
    roundside = np.maximum(direct, np.where((x * lr < 2.12) & (z < -1.25), back, first) + last)
    via = np.minimum((1.22 - z) / 0.7, (2.68 - np.abs(x)) / 0.65 + (1.0 - z))
    return direct + (roundside - direct) * via.clip(0.0, 1.0)


def traffic(pos, b, k, side):
    where = anchor.relative(b[:, 4:7], side)
    delta = length(where - anchor.relative(b[k, 4:7], side))
    ii = np.flatnonzero((b[:, 0] != 0) & (np.arange(10) != k) & (delta < 9.0))
    if not len(ii):
        return 0.0
    vel = flat(b[ii, 11:14]) * side
    paths = where[ii, None] + vel[:, None] * np.minimum(0.62, SECONDS[:, None])
    dx = pos[:, None, :, 0] - paths[None, :, :, 0]
    dz = pos[:, None, :, 1] - paths[None, :, :, 1]
    impact = np.maximum(1.25 - np.sqrt(dx * dx + dz * dz), 0.0) ** 2
    return impact.max(1) * (1.5 - SECONDS * 0.72)


def path(net, frame, k, forecast, prior, seen):
    actions = alternatives(prior)
    b = frame.b[k]
    side = b[0]
    start = anchor.relative(b[4:7], side)
    lr = 1.0 if start[0] >= 0 else -1.0
    m = skate.simulate(
        net,
        np.broadcast_to(b, (len(actions), len(b))),
        np.full(len(actions), frame.extra[k, 11], "f"),
        actions,
    )
    position = m[:, :, :2] * side + np.array([0, NET], "f")
    heading = skate.axes(m[:, :, 2]) * side
    speed = length(m[:, :, 3:5])
    g = np.stack([np.interp(SECONDS, np.asarray(anchor.AT) / 30.0, col) for col in forecast.T], -1).astype(
        "f"
    )
    g[:, 2:] /= np.maximum(0.001, length(g[:, 2:])[:, None])
    g[:, 1] = np.clip(g[:, 1], 1.0, 3.0)
    x, z = (position[:, :, 0], position[:, :, 1])
    facing = (heading * g[None, :, 2:]).sum(-1)
    dist = travel(x, z, g, lr)
    risk = cage(x, z)
    tight = np.maximum(0.0, 0.62 - risk)
    near = np.exp(-0.38 * dist)
    score = (
        dist
        + (0.33 + near * 0.94) * (1.0 - facing)
        + near * (0.044 * speed**2 + 0.036 * np.abs(m[:, :, 5]))
        + 5.5 * tight**2
        + traffic(position, seen, k, side)
        + 0.025 * actions[:, :, 2]
    )
    final = (
        score @ WEIGHT
        + 0.49 * tight.max(-1)
        + 0.014 * np.abs(actions[:, 0] - np.r_[b[[36, 37, 19, 20, 21]], 0.0]).sum(-1)
    )
    if prior is not None:
        final += 0.038 * np.any(actions[:, 0] != prior[0], axis=1)
    i = int(np.argmin(final))
    return (actions[i].copy(), (*g[3], final[i], x[i, -1], z[i, -1], facing[i, -1]))


class Recovery:
    def begin(self, play):
        self.tape = list(play.f[-max(anchor.PAST) :, 4:10].copy())
        self.neighbours = list(play.b[-1 - game.DELAY : -1].copy())
        self.run = {}
        self.log = []
        self.changed = []

    def update(self, frame):
        self.neighbours = (self.neighbours + [frame.b.copy()])[-1 - game.DELAY :]
        self.tape.append(frame.f[4:10].copy())
        self.tape = self.tape[-max(anchor.PAST) - 1 :]

    def desired(self, sign):
        history = np.zeros((len(anchor.PAST), 12), "f")
        history[:, 4:10] = np.stack([self.tape[-min(len(self.tape), j + 1)] for j in anchor.PAST])
        return anchor.predict(self.position, anchor.features(history, sign)[None])[0]

    def recover(self, frame, k, u, t, saving):
        b = frame.b[k]
        if saving or b[3] > 0.5:
            self.run.pop(k, None)
            return False
        side = b[0]
        old = self.run.get(k)
        if old is None or t >= old[0] + 3:
            p = anchor.relative(b[4:7], side)
            v = flat(b[11:14]) * side
            ahead = p + 0.34 * v
            heading = body_axes(b)[1] * side
            urgency = (
                abs(p[0]) > 2.22
                or p[1] < 0.42
                or length(p) > 3.64
                or (abs(ahead[0]) > 2.52)
                or (ahead[1] < 0.17)
                or (length(ahead) > 3.99)
                or (heading[1] < -0.12 and NET + frame.f[6] * side > 3.0)
            )
            if old is None and (not urgency):
                return False
            goal = self.desired(side)
            if (
                not urgency
                and length(p - goal[1, :2]) < 0.83
                and (heading @ goal[1, 2:] > 0.84)
                and (length(v) < 1.52)
            ):
                self.run.pop(k, None)
                return False
            observed = self.neighbours[0].copy()
            observed[k] = b
            plan, detail = path(self.glide, frame, k, goal, old[1] if old is not None else None, observed)
            self.run[k] = (t, plan)
            self.log.append([t, k, side, *p, length(p), length(v), heading[1], *detail, *plan[0]])
        u[KEYS] = self.run[k][1][0]
        u[[8, 9, 11]] = 0.0
        self.changed.append([t, k, *u[KEYS]])
        return True


class BetweenSaves:
    def begin(self, play):
        super().begin(play)
        self.recovery.begin(play)

    def step(self, frame):
        u = super().step(frame)
        self.recovery.update(frame)
        for k in self.ready:
            if self.keep_which and frame.b[k, 0] != self.skating.side * self.keep_which:
                continue
            self.recovery.recover(frame, k, u[k], self.t - 1, k in self.active or self.plan[k, 10] == 4.0)
        return u
