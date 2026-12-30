"""The slow rink: every line-up from 1v0 to 5v5 with the best laws that we have. NumPy, no graphics card, no game.

    from research.brain.slow import Rink
    rink = Rink(n)
    rink.reset(range(n), starts)        starts: puck, body, flag, hand, roles of README.md, and body3, flag3 three decisions earlier
    rink.step(controls)                 n, 2, 4, 8 as in README.md. Then rink.puck, .body, .flag, .goal hold the new state

It is a yardstick, not a place to learn in: a skater costs about 10 ms for every second of play. judge.py compares it with the
game, and the fast rink (rink.py) with both. The laws are those of benchmarks/pond, and the first 20 ms of a stick that was
just put down follow a rule from research/attack_rink.

The goalies: step(controls, goalies=...) takes n, 2, 12 recorded keys. Without them they stand where they are.
Wrists slide to their new place during a decision. jump (n, 2, 4) says which of them go there at once and hold.
starts["tape"] may hold the exact last three 10 ms steps of a recording (see judge.py). Without it the lean of the bodies, the
shafts and the aims are worked out from the arrays.
"""
from math import atan2, copysign, hypot

import numpy as np

from benchmarks.pond import bodies, ice
from benchmarks.pond.pond import keepers, quick_cross
from phl_brains.ctu.geometry import blade, body_axes, rot
from phl_brains.ctu.protocol import timing
from research.more_starts.rebuild import quaternion

SEATS = [0, 1, 2, 3, 5, 6, 7, 8]
GOALIES = [4, 9]


def compact(b):
    """The 48 numbers of every player in a tape as body, flag and hand of README.md."""
    there = b[..., 0:1] != 0
    front, (tip, move) = body_axes(b)[1], blade(b)
    body = np.concatenate((b[..., [4, 6, 11, 13]], front, b[..., [17]], tip, move), -1) * there
    return body.astype("f4"), (b[..., [19, 20, 21, 3, 36, 37, 35]] * there).astype("f4"), b[..., 1].astype("f4")


def aim_of(man):
    """The wrist angles that would hold the blade where it is. The blade never lies below the ice, so low aims stay unknown."""
    x, y, z = man.axes(man.yaw, *man.lean) @ (man.tip - np.array([man.x, man.height, man.z]))
    x, z = x + man.hand * bodies.OFF, z - bodies.AHEAD
    return np.clip([np.degrees(np.arcsin(np.clip((bodies.TOP - y) / bodies.LENGTH, -1, 1))), np.degrees(np.arctan2(x, z))], bodies.LOW, bodies.HIGH)


def dress(slot, body, flag, hand, body3, seconds=.1):
    """A full row of 48 numbers and the wrist angles from the arrays of README.md."""
    x, z, vx, vz, fx, fz, bar = (float(v) for v in body[:7])
    keeper, side = slot % 5 == 4, 1. if slot < 5 else -1.
    turn = atan2(fx * body3[5] - fz * body3[4], fx * body3[4] + fz * body3[5]) / seconds
    turn = float(np.clip(turn, -3.5, 3.5))
    ahead = vx * fx + vz * fz
    a, b = bodies.LEAN[1] * ahead, bodies.LEAN[3] * ahead * turn
    man = bodies.Body.__new__(bodies.Body)                              # only to borrow its geometry
    man.yaw, man.lean, man.hand, man.keeper, man.slide = atan2(fx, fz), (a, b), float(hand), keeper, bool(flag[1])
    height = (-.27 if keeper else -.02) if flag[1] else .035
    man.x, man.z, man.height, man.tip = x, z, height, np.array(body[7:10], float)
    M, aim = man.axes(man.yaw, a, b), aim_of(man)
    shaft = man.target(*aim, M, np.array([x, height, z]))[1] @ M
    wood = bodies.carve(shaft)
    row = np.zeros(48)
    q = quaternion(np.stack([M.T, wood]))
    row[:4] = side, hand, keeper, flag[3]
    row[4:7], row[7:11] = (x, height, z), q[0]
    row[11], row[13], row[15], row[17], row[18], row[19:22] = vx, vz, turn, bar, hypot(vx, vz), flag[:3]
    row[22:25], row[25:29] = man.tip - .118 * wood[:, 1] - 1.328 * wood[:, 2], q[1]
    # the stick turns with the body, and its blade moves as the arrays say
    lever = 1.328 * shaft
    own = np.array(body[10:13], float) - [vx, 0, vz]
    row[32:35] = np.clip(np.cross(lever, own) / 1.328 ** 2 * .5 + np.array([0, turn, 0]) * .5, -22, 22)
    row[29:32] = np.array(body[10:13], float) - np.cross(row[32:35], man.tip - row[22:25])
    row[35:38] = flag[6], flag[4], flag[5]
    return row, aim


def recall(man, tape, k, i):
    """What the spring of a stick remembers, straight from the last three 10 ms steps of a recording."""
    rows, aims = tape["rows"][k, :, i].astype(float), tape["aims"][k, :, i].astype(float)
    M = [np.stack([rot(r[7:11], e) for e in np.eye(3)]) for r in rows]          # rows: right, up, front
    place, tips = rows[:, 4:7], blade(rows)[0]
    shaft = [rot(r[25:29], [0, 0, 1.]) for r in rows]
    y, z = [m @ (t - p) for m, t, p in zip(M, tips, place)], [m @ s for m, s in zip(M, shaft)]
    man.past = np.stack([*y, 0 * y[0], *z, 0 * z[0]])
    man.goals = [man.target(*aims[j], M[j], place[j]) for j in (0, 1)]
    man.since, man.lateral, man.dashed = int(tape["since"][k, i]), float(tape["lateral"][k, i]), float(tape["dashed"][k, i])


def moving(man):
    """In the middle of play a stick remembers the way it came: the same speed for the last two steps."""
    M, c = man.axes(man.yaw, *man.lean), np.array([man.x, man.height, man.z])
    back, z = man.axes(man.yaw - man.turn * .01, *man.lean), man.wood[:, 2]
    y, s = M @ (man.tip - c), M @ z
    last, before = back @ (man.tip - man.speed * .01 - c + np.array([man.vx, 0, man.vz]) * .01), back @ (z - np.cross(man.rate, z) * .01)
    man.past = np.stack([y, last, 2 * last - y, 0 * y, s, before, 2 * before - s, 0 * y])


# ---------------------------------------------------------------- laws measured on the 180 shifts of judge.py

BOARDS = 22.51, 45.75, 12.79                                            # half width, half length and corner radius of the true boards
TURN = .146                                                             # the middle of the puck turns round this far in front of them
BACK = .19                                                              # share of the speed into the boards that comes back
FAST = 20., 4.215e-4                                                    # above this speed the drag grows with the third power
PIPE, POST, BAR, DEEP = .045, 1.71, 1.675, 39.84                        # radius of posts and bar, and the places of their middles
LINE = 40.259                                                           # a puck behind this line, between the posts, is a goal
MESH = np.array([(1.71, -.42), (1.885, .22), (1.89, .45), (1.80, .80), (1.73, .95), (1.55, 1.15), (1.29, 1.34), (.95, 1.43), (0, 1.46)])
MESH = np.concatenate([MESH, MESH[-2::-1] * [-1, 1]])                   # from post to post, seen from above, on the ice. x and behind the line
LEANS = .09, .16                                                        # how much of its width and depth the mesh loses for every metre of height
ROUND, FLAT = .1494, .09                                                # radius of the puck, and half of its height (.065 flat, more when it tumbles)
CHEST = 1.5, .40, .44                                                   # players touch boards and each other this high, with this radius. Share of the closing speed each one takes
CAGE = 2.08, 39.55, 41.93                                               # the net for chests: half width, front, back


def edge(x, z):
    """Distance to the true boards and the direction towards them."""
    r = BOARDS[2]
    a, b = abs(x) - (BOARDS[0] - r), abs(z) - (BOARDS[1] - r)
    if a > 0 and b > 0:
        d = hypot(a, b)
        return r - d, copysign(a / d, x), copysign(b / d, z)
    return (r - a, copysign(1, x), 0.) if a > b else (r - b, 0., copysign(1, z))


class Disk(ice.Puck):
    """The puck of benchmarks/pond with the true drag, boards and goal."""

    def air(self):
        self.v[:, 1] -= self.p["G"] * ice.DT
        fast = np.maximum(0, ice.size(self.v) - FAST[0])
        self.v *= (1 - ice.DT * (self.p["DRAG"] + FAST[1] * fast ** 3))[:, None]
        self.w *= 1 - self.p["DRAG"] * ice.DT

    def fixed(self, q, old, i, out):
        """Boards, pipes and mesh. Returns False after a goal."""
        x, v = self.x, self.v
        for part in (1 / 3, 2 / 3, 1.):
            spot, hit = old + part * (x[q] - old), False
            clear, nx, nz = edge(spot[0], spot[2])
            if clear < TURN:
                into = v[q, 0] * nx + v[q, 2] * nz
                if into > 0:
                    v[q, 0] -= (1 + BACK) * into * nx
                    v[q, 2] -= (1 + BACK) * into * nz
                spot[0], spot[2], hit = spot[0] - (TURN - clear) * nx, spot[2] - (TURN - clear) * nz, True
            end, z = -1 if spot[2] < 0 else 1, abs(spot[2])
            if DEEP - .4 < z < LINE + 1.8 and abs(spot[0]) < 2.2 and spot[1] < BAR + .3:
                for N, deep, pipe in self.touches(spot[0], spot[1], z):
                    N = np.array([N[0], N[1], N[2] * end])
                    into = float(v[q] @ N)
                    if into < 0:
                        v[q] -= into * N
                    spot, hit = spot + deep * N, True
                    out["iron"][q, i] |= pipe
                z, before = abs(spot[2]), abs(old[2] + (part - 1 / 3) * (x[q, 2] - old[2]))
                if abs(before) < LINE <= z and abs(spot[0]) < POST and spot[1] < BAR:
                    out["goal"][q] = end
                    return False
            if hit:
                x[q] = spot + (1 - part) * v[q] * ice.DT
                x[q, 1] = max(x[q, 1], self.p["REST"])
                break
        return True

    @staticmethod
    def touches(x, y, z):
        """Where the puck is inside a pipe or the mesh: the way out, how far, and is it a pipe?"""
        d, up = z - DEEP, y - BAR
        if up < PIPE:                                                   # the posts
            a = x - copysign(POST, x)
            far = hypot(a, d)
            if far < ROUND + PIPE:
                yield (a / far, 0, d / far), ROUND + PIPE - far, True
                return
        if abs(x) < POST:                                               # the bar
            b, c = max(0, abs(d) - ROUND * .8), max(0, abs(up) - FLAT)
            far = hypot(b, c)
            if far < PIPE:
                ny, nz = (copysign(c, up) / far, copysign(b, d) / far) if far > 1e-6 else (0., copysign(1, d))
                yield (0, ny, nz), PIPE - far, True
                return
        deep = 1 - LEANS[1] * max(0, y)
        if y > BAR - .1:                                                # the roof
            if abs(x) < 1.45 and 0 < d < 1.88 * deep and abs(up) < FLAT:
                yield (0, copysign(1, up), 0), FLAT - abs(up), False
            return
        line = np.stack([MESH[:, 0] * (1 - LEANS[0] * y), (MESH[:, 1] + .42) * deep], 1)
        e = np.diff(line, axis=0)
        s = np.array([x, d]) - line[:-1]
        s = s - np.clip((s * e).sum(1) / (e * e).sum(1), 0, 1)[:, None] * e
        far = np.hypot(*s.T)
        k = far.argmin()
        if far[k] < ROUND:
            yield (s[k, 0] / max(1e-9, far[k]), 0, s[k, 1] / max(1e-9, far[k])), ROUND - far[k], False


class Man(bodies.Body):
    """A player whom boards and nets stop at his chest."""

    def _solid(self):
        x, z = self.x + CHEST[0] * self.up[0], self.z + CHEST[0] * self.up[1]
        clear, nx, nz = edge(x, z)
        self.wall = clear < CHEST[1]
        if self.wall:
            self.x += nx * (clear - CHEST[1])
            self.z += nz * (clear - CHEST[1])
            out = max(0., nx * self.vx + nz * self.vz)
            self.vx -= out * nx
            self.vz -= out * nz
        w, front, back = CAGE
        x, z = self.x + CHEST[0] * self.up[0], self.z + CHEST[0] * self.up[1]
        end = 1 if z > 0 else -1
        z *= end
        self.cage = abs(x) < w and front < z < back
        if self.cage:
            gaps = (w - abs(x), z - front, back - z)
            k = gaps.index(min(gaps))
            if k == 0:
                self.x += copysign(gaps[0], x)
                self.vx = copysign(max(0., copysign(1, x) * self.vx), x)
            else:
                way = end * (-1 if k == 1 else 1)
                self.z += way * gaps[k]
                self.vz = way * max(0., way * self.vz)


def part(a, b):
    """Two players bump with their chests."""
    dx, dz = b.x - a.x + CHEST[0] * (b.up[0] - a.up[0]), b.z - a.z + CHEST[0] * (b.up[1] - a.up[1])
    gap, need = hypot(dx, dz), 2 * CHEST[1]
    if gap >= need or gap < 1e-6:
        return
    nx, nz = dx / gap, dz / gap
    close = max(0., (a.vx - b.vx) * nx + (a.vz - b.vz) * nz)
    for p, s in ((a, -1), (b, 1)):
        p.x += s * nx * (need - gap) / 2
        p.z += s * nz * (need - gap) / 2
        p.vx += s * nx * close * CHEST[2]
        p.vz += s * nz * close * CHEST[2]


class Rink:
    def __init__(self, n, device="cpu", seed=0, noise=True, laws="new", params=None):
        """laws="old" are those of benchmarks/pond without the corrections above, for comparison."""
        self.n, self.p = n, params or ice.load()
        self.spring = np.array(self.p["SPRING"], float)
        self.make, self.bump, disk = (Man, part, Disk) if laws == "new" else (bodies.Body, bodies.apart, ice.Puck)
        self.men = [{} for _ in range(n)]
        self.t = np.zeros(n, int)
        self.x, self.v, self.w = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
        self.goal, self.roles, self.hand = np.zeros(n, int), np.zeros((n, 10), int), np.zeros((n, 10), "f4")
        self.puck, self.body, self.flag = np.zeros((n, 6), "f4"), np.zeros((n, 10, 13), "f4"), np.zeros((n, 10, 7), "f4")
        self.touch, self.pads = np.zeros((n, 10)), np.zeros((n, 2), bool)
        self.pose, self.past = np.zeros((n, 10, 9)), np.zeros((n, 10, 8, 3))
        self.disk = disk(self.x, self.v, self.w, self.p, ice.Noise([seed * 100003 + k for k in range(n)]) if noise else None)
        self.disk.side = np.zeros((n, 10))

    def reset(self, rows, starts):
        tape = starts.get("tape")
        for j, k in enumerate(rows):
            self.roles[k], self.hand[k], self.goal[k], self.t[k] = starts["roles"][j], starts["hand"][j], 0, 0
            self.disk.x[k], self.disk.v[k] = starts["puck"][j][:3], starts["puck"][j][3:]
            self.disk.w[k] = tape["spin"][j] if tape else 0
            self.disk.side[k] = 0
            men = self.men[k] = {}
            for i in np.flatnonzero(self.roles[k]):
                if tape:
                    man = men[i] = self.make(tape["rows"][j, 0, i], tape["aims"][j, 0, i])
                    recall(man, tape, j, i)
                else:
                    man = men[i] = self.make(*dress(i, starts["body"][j, i], starts["flag"][j, i], starts["hand"][j, i], starts["body3"][j, i]))
                    moving(man)
                self.pose[k, i], self.past[k, i] = man.pose, man.past
            self._write(k)

    def _write(self, k):
        self.puck[k] = *self.disk.x[k], *self.disk.v[k]
        b = np.zeros((10, 48))
        for i, man in self.men[k].items():
            b[i] = man.row
        self.body[k], self.flag[k], _ = compact(b)

    def step(self, controls, goalies=None, jump=None):
        """All rinks have the same clock. A rink with a goal stands still until it is reset."""
        live = self.goal == 0
        clock = np.unique(self.t[live])
        if len(clock) == 0:
            return
        if len(clock) > 1:
            raise ValueError("Reset all rinks together, or keep one object per clock")
        n = timing(int(clock[0]))
        controls = np.asarray(controls, float).reshape(self.n, 8, 8)
        D, here = np.zeros((self.n, 10, n, ice.DIM)), np.zeros((self.n, 10), bool)
        with quick_cross():
            for k in np.flatnonzero(live):
                men = self.men[k]
                for i, man in men.items():
                    u = np.zeros(12)
                    if i in GOALIES:
                        u[:] = goalies[k, i // 5] if goalies is not None else [0, 0, 0, man.slide, 0, man.roll, *man.aim, *man.pads, 0, 0]
                        path = u[5:8]
                    else:
                        s = SEATS.index(i)
                        u[:8] = controls[k, s]
                        path = np.repeat(u[None, 5:8], n, 0) if jump is not None and jump[k, s // 4, s % 4] else u[5:8]
                    man.move(u, path, n)
                    here[k, i] = True
                each = list(men.values())
                for a, one in enumerate(each):
                    for two in each[a + 1:]:
                        self.bump(one, two)
                for i, man in men.items():
                    D[k, i] = man.plan(self.spring)
            shifts = [type("Men", (), dict(men=m)) for m in self.men]
            out = self.disk.step(D, self.pose, self.past, here, live=live, boxes=keepers(shifts))
            for k in np.flatnonzero(live):
                for i, man in self.men[k].items():
                    man.settle(out["blades"][k, i], self.past[k, i].copy())
        self.touch = np.where(live[:, None], (out["impulse"] > ice.FEEL).sum(1), 0)
        self.pads = out["body"].any(1) & live[:, None]
        self.goal = np.where(live, out["goal"], self.goal)
        self.t[live] += 1
        for k in np.flatnonzero(live):
            self._write(k)
