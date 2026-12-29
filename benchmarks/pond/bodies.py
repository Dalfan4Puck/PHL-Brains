"""Skaters and goalies of the pond, and the full 48-number rows that the house player reads."""
import json
from math import atan2, cos, hypot, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np

from phl_brains.challenge import motion
from phl_brains.ctu.geometry import blade, rot
from research.more_starts.rebuild import quaternion

from . import ice

HERE = Path(__file__).resolve().parent
OFF, AHEAD, TOP, LENGTH = .50, .30, 1.50, 2.50      # true stick rule: top hand and length
LOW, HIGH = np.array([-25., -92.5]), np.array([80., 92.5])                # the reach of the wrists, in degrees
FLOOR = .0286                                       # an aim into the ice is lifted to this height. The blade itself may swing lower
LEAN = .040, .01603, .0284, .01049                  # lean ahead: how fast it follows per 10 ms and size per m/s. Then to the side per m/s x turn
HEART = 1.23                                        # height of the point that moves at the player's speed. His skates swing below it
BEND = np.array([[-90, 3, 10, 20.5, 24, 28, 30, 32, 34, 36, 38, 50, 90], [-90, 3, 10, 19.4, 22.3, 25.4, 26.9, 28.3, 29.5, 30.6, 31, 31.4, 31.4]])
#                                                     how far the shaft points down, in degrees: aimed, and what the stick does
KICK = .76, 1.97                                    # after a restored start nothing brakes the stick yet: how far back its last two places seem to be
SKATER, KEEPER = (json.loads((HERE / "skate.json").read_text(encoding="utf-8"))[k] for k in ("skater", "goalie"))
BODY = .46                                          # body radius against another player. A bump takes nine tenths of the closing speed
CAGE = 2.0, 39.75, 41.65                            # half width, front and back of the net, which stops skaters and goalies


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def unit(v):
    return v / max(1e-9, sqrt(float(v @ v)))


def lift(spot, M, place):
    """An aim below the ice counts as the place on the ice above it. spot is in the body frame M."""
    low = FLOOR - (spot @ M[:, 1] + place[1])
    return spot + low * M[:, 1] if low > 0 else spot


def carve(z):
    """The three axes of a stick with the shaft z, as columns. The first stays level."""
    x = unit(np.array([z[2], 0., -z[0]]))
    return np.stack([x, np.cross(z, x), z], -1)


def bow(aim):
    """Direction of the shaft for an aimed direction in the rink frame. Over the ice it is the same. An aim into the ice only
    lays the blade down."""
    flat = np.hypot(aim[..., 0], aim[..., 2])
    down = np.radians(np.interp(np.degrees(np.arctan2(-aim[..., 1], flat)), *BEND))
    level = np.cos(down) / np.maximum(flat, 1e-6)
    return np.stack([aim[..., 0] * level, -np.sin(down), aim[..., 2] * level], -1)


class Body:
    """One player on skates with a stick. The house player and the brains only see the row this makes."""

    def __init__(self, b, aim):
        """b is the 48-number row at the start, aim the pitch and yaw of the wrists."""
        self.side, self.hand, self.keeper = float(b[0]), float(b[1]), bool(b[2])
        self.x, self.z = float(b[4]), float(b[6])
        self.vx, self.vz = float(b[11]), float(b[13])
        f = rot(b[7:11].astype(float), [0, 0, 1.])
        self.yaw, self.turn = atan2(f[0], f[2]), float(b[15])
        self.bar = float(b[17])
        self.sprint, self.slide, self.stop, self.fallen = (int(b[i] > .5) for i in (19, 20, 21, 3))
        self.roll, self.strafe, self.drive = int(round(b[35])), int(b[36]), int(b[37])
        self.pads, self.lateral, self.dashed = [0, 0], 0., 9.
        self.aim = np.array(aim, float)
        self.height = float(b[5])
        self.row = b.astype(float).copy()
        tip, speed = blade(b[None].astype(float))
        self.tip, self.speed, self.rate = tip[0], speed[0], b[32:35].astype(float)
        h = .01
        up = rot(b[7:11].astype(float), [0, 1., 0])
        fx, fz = self.front
        self.lean, self.up = (float(up[0] * fx + up[2] * fz), float(up[0] * fz - up[2] * fx)), (float(up[0]), float(up[2]))
        M, c = self.axes(self.yaw, *self.lean), np.array([self.x, self.height, self.z])
        stick = np.stack([rot(b[25:29].astype(float), e) for e in np.eye(3)], -1)
        self.wood, z = stick, stick[:, 2]
        self.since, self.swing = 99, float(M[1] @ self.rate) - self.turn
        self.goals = [self.target(*self.aim, M, c)] * 2     # where the last aims put the blade and the shaft, in the body frame
        back = self.axes(self.yaw - self.turn * h, *self.lean)
        body = np.array([self.vx, 0, self.vz]) * h
        y, last = M @ (self.tip - c), back @ (self.tip - self.speed * h - c + body)
        s, before = M @ z, back @ (z - np.cross(self.rate, z) * h)
        rush = M @ self.speed * h
        self.past = np.stack([y, last - KICK[0] * rush, 2 * last - y - KICK[1] * rush, 0 * y, s, before, 2 * before - s, 0 * y])
        self.pose = np.concatenate([self.tip, self.face(), z])

    # ---- where things are
    @property
    def front(self):
        return sin(self.yaw), cos(self.yaw)

    def local(self):
        fx, fz = self.front
        return self.vx * fz - self.vz * fx, self.vx * fx + self.vz * fz

    def axes(self, yaw, a, b):
        """Right, up and front of the leaning body, as rows. a and b are the lean ahead and to the right."""
        fx, fz = sin(yaw), cos(yaw)
        ux, uz = fx * a + fz * b, fz * a - fx * b
        uy = sqrt(max(0., 1 - ux * ux - uz * uz))
        k = fx * ux + fz * uz
        nx, ny, nz = fx - ux * k, -uy * k, fz - uz * k
        m = 1 / sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx * m, ny * m, nz * m
        return np.array([[uy * nz - uz * ny, uz * nx - ux * nz, ux * ny - uy * nx], [ux, uy, uz], [nx, ny, nz]])

    def drop(self):
        return .08 if self.keeper and self.slide else 0.

    def spot(self, pitch, yaw):
        """Where an aim puts the blade, in the body frame."""
        p, y = radians(pitch), radians(yaw)
        reach = LENGTH * cos(p)
        return np.array([reach * sin(y) - self.hand * OFF, TOP - self.drop() - LENGTH * sin(p), reach * cos(y) + AHEAD])

    def target(self, pitch, yaw, M, place):
        """What an aim asks of the blade and of the shaft, in the body frame M. Neither goes into the ice."""
        p, y = radians(pitch), radians(yaw)
        return lift(self.spot(pitch, yaw), M, place), M @ bow(np.array([cos(p) * sin(y), -sin(p), cos(p) * cos(y)]) @ M)

    def face(self):
        """Out of the face. It turns 12.5 degrees per roll step around the shaft."""
        a = radians(12.5 * self.roll)
        return self.wood[:, 0] * cos(a) + self.wood[:, 1] * sin(a)

    # ---- one decision
    def move(self, u, path, n):
        """Skate n x 10 ms under the keys u. path holds roll, pitch and yaw per 10 ms, or one aim that is reached evenly.

        plan() then gives the n rows of numbers that ice.py needs, and settle() takes the blade that comes back."""
        h = n / 100
        strafe, drive, sprint, slide, stop = (int(round(float(v))) for v in u[:5])
        old, self.track = (self.x, self.z, self.vx, self.vz, self.yaw, self.turn, self.height, *self.lean), []
        on = sprint
        if not self.keeper:
            on = int(sprint and not slide and self.bar > (0 if self.sprint else .25))
        elif slide and u[11] and self.dashed > .3 and self.bar > .1:        # a dash to the side
            fx, fz = self.front
            self.vx, self.vz, self.dashed = self.vx + KEEPER["dash"] * u[11] * fz, self.vz - KEEPER["dash"] * u[11] * fx, 0.
        for _ in range(n):
            self._skate(KEEPER if self.keeper else SKATER, strafe, drive, on, slide, stop, float(u[10]))
        self.bar = clamp(self.bar + (-.714 if on else .10) * h, 0., 1.)
        self.sprint, self.pads = on, [int(self.keeper and slide and v > .5) for v in u[8:10]]
        self.slide, self.stop, self.strafe, self.drive = slide, stop, strafe, drive
        self._solid()
        rest = -.27 if self.keeper and self.slide else -.02 if self.slide else .035
        self.height += .5 * (rest - self.height)
        self.old, self.n = old, n
        # The mouse: an aim slides evenly to its target and every change is rounded to 0.1 degree. A path sets each 10 ms.
        path, aim, aims = np.asarray(path, float), self.aim, []
        rolls = [path[0]] * n if path.ndim == 1 else path[:, 0]
        for k in range(n):
            to = self.aim + (path[1:] - self.aim) * (k + 1) / n if path.ndim == 1 else path[k, 1:]
            aim = np.minimum(np.maximum(aim + np.rint((to - aim) * 10) * .1, LOW), HIGH)
            aims.append(aim)
        self.path = aims, rolls

    def plan(self, spring):
        """The 10 ms steps between the old and the new place of the body."""
        (x, z, vx0, vz0, yaw, turn, y0, a, b), n = self.old, self.n
        (aims, rolls), W = self.path, spring
        D = np.zeros((n, ice.DIM))
        off = [p - q for p, q in zip((self.x, self.z, self.vx, self.vz), self.track[-1])]      # boards and other players came last
        M0 = self.axes(yaw, a, b)
        g1, g2 = self.goals
        for i, (x, z, vx, vz, yaw, t, a, b) in enumerate(self.track):
            s = (i + 1) / n
            vx, vz = vx + s * off[2], vz + s * off[3]
            M = self.axes(yaw, a, b)
            place = np.array([x + s * off[0], y0 + s * (self.height - y0), z + s * off[1]])
            g = self.target(*aims[i], M, place)
            self.roll += int(clamp(int(round(float(rolls[i]))) - self.roll, -1, 1))
            d = D[i]
            d[:9] = M.ravel()
            d[9:12] = place
            d[12:15], d[24:27] = (g[c] * W[3] + g1[c] * W[4] + g2[c] * W[5] for c in (0, 1))
            d[15:18] = M0[:, 0] * (vx - vx0) * 100 + M0[:, 2] * (vz - vz0) * 100
            d[18:21], d[21:24] = M0[:, 1] * turn, M0[:, 1] * (t - turn) * 100
            d[27] = radians(12.5 * self.roll)
            g1, g2, M0, turn, vx0, vz0 = g, g1, M, t, vx, vz
        self.goals = [g1, g2]
        self.aim = np.array(aims[-1], float)
        self.frame = M0, D[-1, 9:12]
        return D

    def settle(self, steps, past):
        """steps holds tip, face, shaft and speed of the blade after every 10 ms, past what the spring remembers."""
        before = self.wood
        self.pose, self.tip, self.speed, self.past = steps[-1, :9].copy(), steps[-1, :3].copy(), steps[-1, 9:12], past
        self.wood = carve(self.pose[6:])
        d = self.wood @ before.T
        rate = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / 2 * 100 / self.n
        now = np.clip(1.5 * rate - .5 * self.rate, -22, 22)
        self.write(now)
        self.rate, self.swing = rate, float(self.frame[0][1] @ now) - self.turn

    def _skate(self, K, strafe, drive, sprint, slide, stop, lean):
        """10 ms on the ice. The rule was read off the matches, all in m/s, m/s2 and per second. On his feet a player speeds up and
        brakes along one line, his front. A goalie's lean turns that line to the side. In a slide he keeps his direction and slows down."""
        T = K["turn"]
        self.since = min(self.since + 1, 99) if slide == self.slide else 0
        top = T["top"][slide] if slide else T["top"][1] + (T["top"][0] - T["top"][1]) * min(1, self.since / T["settle"])
        if strafe * self.turn < 0:
            pull = T["brake"][slide] * strafe - T["fade"] * self.turn
        elif not strafe:
            pull = -T["rest"] * self.turn
        elif abs(self.turn) > top:
            pull = -T["over"] * self.turn
        else:
            pull = T["gain"][2 if slide and self.since < 15 else slide] * strafe - T["fade"] * self.turn
        pull -= T["recoil"] * self.swing                    # a stick that swings one way turns its player the other way
        self.slide = slide
        self.turn += pull * .01
        self.yaw += self.turn * .01
        self.dashed += .01
        if self.keeper:
            self.lateral += K["lean"] * (lean * (not slide) - self.lateral)
        way = self.yaw + self.lateral * pi / 2
        dx, dz = sin(way), cos(way)
        ahead, side = self.vx * dx + self.vz * dz, self.vx * dz - self.vz * dx
        if slide:
            fade = K["slide_stop"] if stop else max(K["slide"], K["dash_fade"][0] - K["dash_fade"][1] * self.dashed) if self.keeper else K["slide"]
            ahead, side = ahead * (1 - fade * .01), side * (1 - fade * .01)
        else:
            if stop:                                        # braking skates do not hold him on his line
                side *= 1 - K["stop"] * .01
            else:
                side -= clamp(side, -K["grip"] * .01, K["grip"] * .01)
            if drive * ahead < 0:
                gain = K["brake_turning"] if drive > 0 and strafe and ahead < -.5 else K["brake"]
            elif abs(ahead) >= K["top"]:
                gain = K["sprint_over"] if sprint and drive > 0 else 0
            elif sprint and drive > 0:
                gain = max(K["sprint"], K["start"][0] - K["start"][1] * ahead)
            else:
                gain = K["ahead"] if drive > 0 else K["back"][sprint]
            ahead += (gain * drive - (K["fade"] + K["stop"] * stop) * ahead - (.22 if ahead > 8.36 else 0)) * .01
        self.vx, self.vz = ahead * dx + side * dz, ahead * dz - side * dx
        a, b = self.lean                                    # he leans into speed and turns, around a point HEART above his skates
        fx, fz = self.front
        a, b = a + LEAN[0] * (LEAN[1] * (self.vx * fx + self.vz * fz) - a), b + LEAN[2] * (LEAN[3] * (self.vx * fx + self.vz * fz) * self.turn - b)
        ux, uz = fx * a + fz * b, fz * a - fx * b
        self.x, self.z = self.x + self.vx * .01 - HEART * (ux - self.up[0]), self.z + self.vz * .01 - HEART * (uz - self.up[1])
        self.lean, self.up = (a, b), (ux, uz)
        self.track.append((self.x, self.z, self.vx, self.vz, self.yaw, self.turn, a, b))

    def _solid(self):
        clear, nx, nz = motion.boards(self.x, self.z)
        self.wall = clear < .38
        if self.wall:
            self.x += nx * (clear - .38)
            self.z += nz * (clear - .38)
            out = max(0., nx * self.vx + nz * self.vz)
            self.vx -= out * nx
            self.vz -= out * nz
        w, front, back = CAGE
        end = 1 if self.z > 0 else -1
        z = end * self.z
        self.cage = abs(self.x) < w and front < z < back
        if self.cage:
            gaps = (w - abs(self.x), z - front, back - z)
            k = gaps.index(min(gaps))
            if k == 0:
                s = 1 if self.x > 0 else -1
                self.x, self.vx = s * w, max(0., s * self.vx) * s
            elif k == 1:
                self.z, self.vz = end * front, -max(0., -end * self.vz) * end
            else:
                self.z, self.vz = end * back, max(0., end * self.vz) * end

    def write(self, rate):
        """The row that a real match would show."""
        M = self.frame[0]
        top = self.tip - .118 * self.wood[:, 1] - 1.328 * self.wood[:, 2]
        b = np.zeros(48)
        q = quaternion(np.stack([M.T, self.wood]))
        b[:4] = self.side, self.hand, self.keeper, self.fallen
        b[4:7], b[7:11] = (self.x, self.height, self.z), q[0]
        b[11], b[13], b[15] = self.vx, self.vz, self.turn
        b[17], b[18], b[19:22] = self.bar, hypot(self.vx, self.vz), (self.sprint, self.slide, self.stop)
        b[22:25], b[25:29], b[32:35] = top, q[1], rate
        b[29:32] = self.speed - np.cross(rate, self.tip - top)
        b[35:38] = self.roll, self.strafe, self.drive
        if self.keeper:
            b[42:44] = self.pads
            b[44:46] = [2 if p else 1 if self.slide else 0 for p in self.pads]
        self.row = b


def apart(a, b):
    """Two skaters cannot stand in the same place. They share the blow along the line between them."""
    dx, dz = b.x - a.x, b.z - a.z
    gap, need = hypot(dx, dz), 2 * BODY
    if gap >= need or gap < 1e-6:
        return
    nx, nz = dx / gap, dz / gap
    for p, s in ((a, -1), (b, 1)):
        p.x += s * nx * (need - gap) / 2
        p.z += s * nz * (need - gap) / 2
    close = (a.vx - b.vx) * nx + (a.vz - b.vz) * nz
    if close > 0:
        for p, s in ((a, -1), (b, 1)):
            p.vx += s * nx * close * .45
            p.vz += s * nz * close * .45
