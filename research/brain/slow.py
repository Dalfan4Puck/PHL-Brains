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
from math import atan2, copysign, cos, hypot, radians, sin, sqrt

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
    if not man.keeper and man.since < 50:                               # what came before the first moment is a guess
        man.boost, man.fresh, man.cap = man.since, bool(man.slide), TURNS["after"] - (0 if man.slide else .01 * man.since)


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
NEAR = .152                                                             # a puck nearer than this to a box of the goalie is stopped
PADS = ((((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23))),                       # right, up, front: the middle and half the size.
        (((0, .24, .26), (.65, .19, .30)), ((.80, .14, .22), (.27, .20, .14)), ((-.80, .14, .22), (.27, .20, .14)), ((0, 1.0, .13), (.38, .60, .24))))   # on his feet, then sliding (CLAUDE-DEKE)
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

    def goalies(self, q, old, when, boxes, out):
        """A goalie is three or four boxes that move with him. boxes: from, to (n, 2), right, front (n, 2), middle and half the size (n, 3 each), there (n)."""
        x = self.x
        for part in (.25, .5, .75, 1.):
            spot, hit = old + part * (x[q] - old), False
            for side, group in enumerate(boxes):
                for a, b, right, front, mid, half, on in group:
                    if not on[q]:
                        continue
                    d = spot[[0, 2]] - (1 - part) * a[q] - part * b[q]
                    o = np.array([d @ right[q], spot[1], d @ front[q]]) - mid[q]
                    e = o - np.clip(o, -half[q], half[q])
                    far = sqrt(e @ e)
                    if far >= NEAR:
                        continue
                    if far > 1e-6:
                        n, deep = e / far, NEAR - far
                    else:
                        n, deep = np.array([0., 0., 1.]), half[q, 2] - o[2] + NEAR
                    N = np.array([n[0] * right[q, 0] + n[2] * front[q, 0], n[1], n[0] * right[q, 1] + n[2] * front[q, 1]])
                    pace = (b[q] - a[q]) / ice.DT
                    self.v[q], self.w[q] = ice.push(self.v[q], self.w[q], N, np.array([pace[0], 0, pace[1]]), self.p["E_GOALIE"], self.p["MU_GOALIE"], self.p)
                    spot = spot + min(deep, .05) * N
                    out["body"][q, when[0], side] = hit = True
            if hit:
                old[:] = spot
                x[q] = spot + (1 - part) * self.v[q] * ice.DT
                x[q, 1] = max(x[q, 1], self.p["REST"])
                return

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


SKATE = dict(K=bodies.SKATER, slide=.165, slide_stop=2.515, turning=(2.5, 2.1))      # small corrections of benchmarks/pond/skate.json
STAND = 50., 8., .75, .5833, .15, .30                                   # what keeps a skater upright, leans him and what his stick does to him
TURNS = dict(rest=3.0, gain=(2.0, 4.2), first=1.25, against=(8.0, 16.8), over=2.25, top=(1.5, 3.15), after=2.0)
SINK = 91.2, 7.2, -.240, .031                                           # the spring that lowers him in a slide: pull, fade, and where it goes
WRIST = .75, 10.                                                        # the aim of the stick follows the wrists by this share, at most so many degrees in 10 ms

STEEP = [48, 52, 55, 57, 59, 61, 65, 69, 73, 75, 79, 90], [0, .5, 1.9, 5, 7.2, 11, 20, 28, 33, 42, 53, 60]
#                                                                         an aim steeper than 50 degrees turns the shaft out to his hand's side, by so many degrees


class Man(bodies.Body):
    """A player whom boards and nets stop at his chest. A skater turns and leans as one body, 100 times a second."""

    def __init__(self, row, aim):
        super().__init__(row, aim)
        q = np.asarray(row[7:11], float)
        self.M = [[float(v) for v in rot(q, e)] for e in np.eye(3)]     # his right, his up and his front
        self.spin = [float(v) for v in row[14:17]]                      # how he turns, in the axes of the rink
        self.fall, self.boost, self.fresh, self.cap, self.slow = 0., 99, False, TURNS["top"][0], self.aim.copy()

    def move(self, u, path, n):
        """The keys of one decision. tick() does the skating."""
        self.keys = strafe, drive, sprint, slide, stop = [int(round(float(v))) for v in u[:5]]
        on = sprint
        if not self.keeper:
            on = int(sprint and not slide and self.bar > (0 if self.sprint else .25))
        elif slide and u[11] and self.dashed > .3 and self.bar > .1:    # a dash to the side
            fx, fz = self.front
            self.vx, self.vz, self.dashed = self.vx + bodies.KEEPER["dash"] * u[11] * fz, self.vz - bodies.KEEPER["dash"] * u[11] * fx, 0.
        self.on, self.sidestep, self.start, self.down = on, float(u[10]), self.aim.copy(), self.slide
        self.bar_step, self.pads = (-.714 if on else .10) / 100, [int(self.keeper and slide and v > .5) for v in u[8:10]]
        path = np.asarray(path, float)
        self.way, self.length = (np.repeat(path[None], n, 0) if path.ndim == 1 else path), n
        self.glide = path.ndim == 1

    def tick(self, k):
        """10 ms on the ice, before boards and other players."""
        strafe, drive, _, slide, stop = self.keys
        self.old = self.x, self.z, self.vx, self.vz, self.height, [list(r) for r in self.M], list(self.spin)
        self.bar = bodies.clamp(self.bar + self.bar_step, 0., 1.)
        if self.keeper:
            self.track = []
            self._skate(bodies.KEEPER, strafe, drive, self.on, slide, stop, self.sidestep)
            turn = self.turn
            self.M, self.spin = [[float(v) for v in r] for r in self.axes(self.yaw, *self.lean)], [0., turn, 0.]
            self.height += (1 - .5 ** .3) * ((-.27 if slide else .035) - self.height)
        else:
            self._push(strafe, drive, self.on, slide, stop)
        self.sprint, self.slide, self.stop, self.strafe, self.drive = self.on, slide, stop, strafe, drive

    def _push(self, strafe, drive, sprint, slide, stop):
        K, (R, U, F), (w0, w1, w2) = SKATE["K"], self.M, self.spin
        if slide != self.slide:
            self.since = 0
            if slide:
                self.fresh = self.boost > 50                            # a new slide turns faster for a quarter of a second, but not twice in a row
                if self.fresh:
                    self.boost, self.cap = 0, TURNS["after"]
        else:
            self.since += 1
        # speed: along his front as it was before these 10 ms
        cx, cz = -R[2], R[0]
        size = hypot(cx, cz)
        fx, fz = cx / size, cz / size
        vx, vz = self.vx, self.vz
        ahead, side = vx * fx + vz * fz, vx * fz - vz * fx
        a, b = ahead, side
        if slide:
            fade = 1 - (SKATE["slide_stop"] if stop else SKATE["slide"]) * .01
            a, b = a * fade, b * fade
        else:
            b = b * (1 - K["stop"] * .01) if stop else b - bodies.clamp(b, -K["grip"] * .01, K["grip"] * .01)
            if drive * ahead < 0:
                gain = SKATE["turning"][int(ahead < -2.6)] if drive > 0 and strafe and ahead < -.5 else K["brake"]
            elif abs(ahead) >= K["top"]:
                gain = K["sprint_over"] if sprint and drive > 0 else 0
            elif sprint and drive > 0:
                gain = max(K["sprint"], K["start"][0] - K["start"][1] * ahead)
            else:
                gain = K["ahead"] if drive > 0 else K["back"][sprint]
            a += (gain * drive - (K["fade"] + K["stop"] * stop) * ahead - (.22 if ahead > 8.335 else 0)) * .01
        self.vx, self.vz = a * fx + b * fz, a * fz - b * fx
        # turning: a spring keeps him upright, speed leans him ahead and to the side, his stick pushes back, his keys turn him
        s, T = self.rate, TURNS
        up, damp, lean, tilt, sx, sy = STAND
        own = w0 * U[0] + w1 * U[1] + w2 * U[2]
        flat = hypot(F[0], F[2])
        level, size = (vx * F[0] + vz * F[2]) / flat, hypot(vx, vz)
        p = lean * (size if slide else abs(vx * F[0] + vz * F[2]))
        q = -(tilt / 2 if slide else tilt) * own * (1 if strafe else .97) * (size if slide and not strafe else level)
        d0 = -up * U[2] + damp * (U[0] * w1 - w0 * U[1]) + p * R[0] + q * F[0] - sx * float(s[0])
        d1 = p * R[1] + q * F[1] - sy * float(s[1])
        d2 = up * U[0] + damp * (U[2] * w1 - w2 * U[1]) + p * R[2] + q * F[2]
        top = T["top"][1] if slide else self.cap
        if not strafe:
            d0, d1, d2 = d0 - T["rest"] * w0, d1 - T["rest"] * w1, d2 - T["rest"] * w2
        else:
            if strafe * own < 0:
                g = T["against"][slide] * strafe
            elif abs(own) > top:
                g = -T["over"] * own
            else:
                g = T["gain"][slide] * strafe * (T["first"] if slide and self.fresh and self.boost < 26 else 1)
            d0, d1, d2 = d0 + g * U[0], d1 + g * U[1], d2 + g * U[2]
        self.boost += 1
        if not slide:                                                   # after such a slide he may turn faster for half a second
            self.cap = max(T["top"][0], self.cap - .01)
        w0, w1, w2 = w0 + d0 * .01, w1 + d1 * .01, w2 + d2 * .01
        self.spin = [w0, w1, w2]
        angle = sqrt(w0 * w0 + w1 * w1 + w2 * w2) * .01
        if angle > 1e-9:
            e0, e1, e2 = (v * .01 / angle for v in (w0, w1, w2))
            c, h = cos(angle), sin(angle)
            for r in self.M:
                x, y, z = r
                m = (1 - c) * (e0 * x + e1 * y + e2 * z)
                r[0] = x * c + (e1 * z - e2 * y) * h + e0 * m
                r[1] = y * c + (e2 * x - e0 * z) * h + e1 * m
                r[2] = z * c + (e0 * y - e1 * x) * h + e2 * m
        N = self.M[1]
        self.x += self.vx * .01 - bodies.HEART * (N[0] - self.old[5][1][0])
        self.z += self.vz * .01 - bodies.HEART * (N[2] - self.old[5][1][2])
        self.fall += (SINK[0] * ((SINK[2] if slide else SINK[3]) - self.height) - SINK[1] * self.fall) * .01
        self.height += self.fall * .01
        self._names()

    def _names(self):
        """Yaw, turn and the two leans, as the rest of the pond calls them."""
        R, U, F = self.M
        self.yaw = atan2(-R[2], R[0])
        fx, fz = sin(self.yaw), cos(self.yaw)
        self.lean, self.up = (U[0] * fx + U[2] * fz, U[0] * fz - U[2] * fx), (U[0], U[2])
        self.turn = self.spin[1]

    def plan1(self, spring, k):
        """One row of numbers for ice.py: these 10 ms with everything that boards and others did to him."""
        x, z, vx0, vz0, y0, M0, w0 = self.old
        W, M = spring, np.array(self.M)
        s = (k + 1) / self.length
        to = self.start + (self.way[k, 1:] - self.start) * s if self.glide else self.way[k, 1:]
        self.aim = np.minimum(np.maximum(self.aim + np.rint((to - self.aim) * 10) * .1, bodies.LOW), bodies.HIGH)
        go = np.clip(WRIST[0] * (self.aim - self.slow), -WRIST[1], WRIST[1])
        asked, self.slow = self.slow + go / WRIST[0], self.slow + go
        place = np.array([self.x, self.height, self.z])
        g, (g1, g2) = self.target(*asked, M, place), self.goals
        self.roll += int(bodies.clamp(int(round(float(self.way[k, 0]))) - self.roll, -1, 1))
        d, B, spin, was = np.zeros((1, ice.DIM)), np.array(M0), np.array(self.spin), np.array(w0)
        d[0, :9], d[0, 9:12] = M.ravel(), place
        d[0, 12:15], d[0, 24:27] = (g[c] * W[3] + g1[c] * W[4] + g2[c] * W[5] for c in (0, 1))
        d[0, 15:18] = B[:, 0] * (self.vx - vx0) * 100 + B[:, 2] * (self.vz - vz0) * 100
        d[0, 18:21], d[0, 21:24] = B @ was, B @ (spin - was) * 100
        d[0, 27] = radians(12.5 * self.roll)
        self.goals = [g, g1]
        self.frame = M, place
        return d

    def settle1(self, step, past):
        """step holds tip, face, shaft and speed of the blade after these 10 ms."""
        before = self.wood
        self.pose, self.tip, self.speed, self.past = step[:9].copy(), step[:3].copy(), step[9:12], past
        self.wood = bodies.carve(self.pose[6:])
        d = self.wood @ before.T
        self.rate = np.clip(np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) * 50, -22, 22)
        self.swing = float(np.array(self.M[1]) @ self.rate) - self.turn

    def target(self, pitch, yaw, M, place):
        """What an aim asks of the blade and of the shaft, in his own axes."""
        p, y = radians(pitch), radians(yaw)
        out = y + radians(self.hand * float(np.interp(pitch, *STEEP))) if pitch > STEEP[0][0] else y
        return bodies.lift(self.spot(pitch, yaw), M, place), M @ bodies.bow(np.array([cos(p) * sin(out), -sin(p), cos(p) * cos(out)]) @ M)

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


def guards(men):
    """The boxes of both goalies in every rink, for these 10 ms."""
    out = []
    for i in GOALIES:
        him = [m.get(i) for m in men]
        there = np.array([m is not None for m in him])
        old, now, front = (np.array([f(m) if m else (99, 1) for m in him], float) for f in (lambda m: (m.old[0], m.old[1]), lambda m: (m.x, m.z), lambda m: m.front))
        right, down = np.stack([front[:, 1], -front[:, 0]], -1), [int(bool(m and m.slide)) for m in him]
        group = []
        for j in range(4):
            mid, half = (np.array([PADS[k][j][c] if j < len(PADS[k]) else (0, -9, 0) for k in down], float) for c in (0, 1))
            group.append((old, now, right, front, mid, np.abs(half) * (half != -9), there & (mid[:, 1] > -5)))
        out.append(group)
    return out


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
        self.exact = laws == "new"
        self.make, self.bump, disk = (Man, part, Disk) if self.exact else (bodies.Body, bodies.apart, ice.Puck)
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

    def begin(self, k, b, f, spin, aims, roles):
        """Start rink k from a full moment of the game: rows of 48 numbers, frame, spin of the puck and the aims of the wrists."""
        self.roles[k], self.hand[k], self.goal[k], self.t[k] = roles, b[:, 1], 0, 0
        self.disk.x[k], self.disk.v[k], self.disk.w[k], self.disk.side[k] = f[4:7], f[7:10], spin[5], 0
        self.men[k] = {int(i): self.make(b[i], aims[i]) for i in np.flatnonzero(np.asarray(roles))}
        for i, man in self.men[k].items():
            self.pose[k, i], self.past[k, i] = man.pose, man.past
        self._write(k)

    def _write(self, k):
        self.puck[k] = *self.disk.x[k], *self.disk.v[k]
        b = np.zeros((10, 48))
        for i, man in self.men[k].items():
            b[i] = man.row
        self.body[k], self.flag[k], _ = compact(b)

    def step(self, controls, goalies=None, jump=None, paths=None):
        """All rinks have the same clock. A rink with a goal stands still until it is reset. paths: for every rink the wrists of some
        slots, every 10 ms. Afterwards film holds what happened in these 30 or 40 ms."""
        live = self.goal == 0
        clock = np.unique(self.t[live])
        if len(clock) == 0:
            return
        if len(clock) > 1:
            raise ValueError("Reset all rinks together, or keep one object per clock")
        n = timing(int(clock[0]))
        controls = np.asarray(controls, float).reshape(self.n, 8, 8)
        if self.exact:
            return self._exact(controls, goalies, jump, live, n, paths)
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

    def _exact(self, controls, goalies, jump, live, n, paths):
        """The same with bodies, sticks and puck side by side, 10 ms at a time."""
        here = np.zeros((self.n, 10), bool)
        for k in np.flatnonzero(live):
            for i, man in self.men[k].items():
                here[k, i] = True
                u = np.zeros(12)
                if i in GOALIES:
                    u[:] = goalies[k, i // 5] if goalies is not None else [0, 0, 0, man.slide, 0, man.roll, *man.aim, *man.pads, 0, 0]
                    path = u[5:8]
                else:
                    s = SEATS.index(i)
                    u[:8] = controls[k, s]
                    path = np.repeat(u[None, 5:8], n, 0) if jump is not None and jump[k, s // 4, s % 4] else u[5:8]
                man.move(u, path if paths is None else paths[k].get(i, path), n)
        self.touch, self.pads, now, film = np.zeros((self.n, 10)), np.zeros((self.n, 2), bool), live.copy(), []
        with quick_cross():
            for t in range(n):
                D = np.zeros((self.n, 10, 1, ice.DIM))
                for k in np.flatnonzero(now):
                    each = list(self.men[k].values())
                    for man in each:
                        man.tick(t)
                    for a, one in enumerate(each):
                        for two in each[a + 1:]:
                            if abs(one.x - two.x) < 2 and abs(one.z - two.z) < 2:
                                self.bump(one, two)
                    for man in each:
                        man._solid()
                    for i, man in self.men[k].items():
                        D[k, i] = man.plan1(self.spring, t)
                out = self.disk.step(D, self.pose, self.past, here & now[:, None], live=now, boxes=guards(self.men))
                for k in np.flatnonzero(now):
                    for i, man in self.men[k].items():
                        man.settle1(out["blades"][k, i, 0], self.past[k, i].copy())
                self.touch += np.where(now[:, None], (out["impulse"] > ice.FEEL).sum(1), 0)
                self.pads |= out["body"].any(1) & now[:, None]
                self.goal = np.where(now, out["goal"], self.goal)
                now &= self.goal == 0
                film.append(out)
            self.film = {q: np.concatenate([o[q] for o in film], 1) for q in ("path", "impulse", "body", "iron")}
            for k in np.flatnonzero(live):
                for man in self.men[k].values():
                    man.write(man.rate)
        self.t[live] += 1
        for k in np.flatnonzero(live):
            self._write(k)
