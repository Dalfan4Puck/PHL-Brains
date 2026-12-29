"""Skaters and goalies of the pond, and the full 48-number rows that the house player reads."""
import json
from math import atan2, cos, hypot, radians, sin, sqrt
from pathlib import Path

import numpy as np

from phl_brains.challenge import motion
from phl_brains.ctu.geometry import blade, rot
from research.more_starts.rebuild import quaternion

from . import ice

HERE = Path(__file__).resolve().parent
OFF, AHEAD, TOP, LENGTH = .50, .30, 1.50, 2.50      # true stick rule: top hand and length
LOW, HIGH = np.array([-25., -92.5]), np.array([80., 92.5])                # the reach of the wrists, in degrees
FLOOR = .0286                                       # lowest place of the working point of a blade
LEAN = .040, .01603, .0284, .01049                  # lean ahead: how fast it follows per 10 ms and size per m/s. Then to the side per m/s x turn
KICK = .63                                          # in the first 10 ms after a restored start nothing brakes the stick yet
SKATE = [(np.array(l["w"]), np.array(l["b"])) for l in json.loads((HERE / "skate.json").read_text(encoding="utf-8"))["layers"]]
KEEPER = json.loads((HERE / "goalie.json").read_text(encoding="utf-8"))
BODY = .42                                          # body radius against another skater, guessed
CAGE = 2.0, 39.75, 41.65                            # half width, front and back of the solid that stops skaters


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def unit(v):
    return v / max(1e-9, sqrt(float(v @ v)))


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
        self.goals = [self.spot(*self.aim)] * 2             # where the last aims put the blade, in the body frame
        h = .01
        up = rot(b[7:11].astype(float), [0, 1., 0])
        fx, fz = self.front
        self.lean = float(up[0] * fx + up[2] * fz), float(up[0] * fz - up[2] * fx)
        M, c = self.axes(self.yaw, *self.lean), np.array([self.x, self.height, self.z])
        self.y1 = M @ (self.tip - c)
        back = self.axes(self.yaw - self.turn * h, *self.lean)
        body = np.array([self.vx, 0, self.vz]) * h
        self.y2 = back @ (self.tip - self.speed * h - c + body) - KICK * (M @ self.speed) * h
        self.pose = np.concatenate([self.tip, *self.grip(M, c, self.tip)])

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

    def grip(self, M, centre, tip):
        """Face normal and shaft for a blade at tip. The face turns 12.5 degrees per roll step."""
        top, y = np.array([-self.hand * OFF, TOP - self.drop(), AHEAD]) @ M + centre, np.zeros(3)
        for _ in range(2):
            z = unit(tip - .118 * y - top)
            x = unit(np.array([z[2], 0., -z[0]]))
            y = np.array([z[1] * x[2], z[2] * x[0] - z[0] * x[2], -z[1] * x[0]])
        a = radians(12.5 * self.roll)
        self.wood = np.stack([x, y, z], -1)
        return x * cos(a) + y * sin(a), z

    # ---- one decision
    def move(self, u, path, n):
        """Skate n x 10 ms under the keys u. path holds roll, pitch and yaw per 10 ms, or one aim that is reached evenly.

        plan() then gives the n rows of numbers that ice.py needs, and settle() takes the blade that comes back."""
        h = n / 100
        strafe, drive, sprint, slide, stop = (int(round(float(v))) for v in u[:5])
        old = self.x, self.z, self.vx, self.vz, self.yaw, self.turn, self.height
        if self.keeper:
            self._keep(strafe, drive, sprint, slide, stop, u, h)
        else:
            on = int(sprint and not slide and self.bar > (0 if self.sprint else .25))
            self._skate(strafe, drive, on, slide, stop, h)
            self.bar = clamp(self.bar + (-.714 if on else .10) * h, 0., 1.)
            self.sprint = on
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
        (x0, z0, vx0, vz0, yaw0, turn0, y0), n = self.old, self.n
        (aims, rolls), W = self.path, spring
        D = np.zeros((n, ice.DIM))
        ax, az, al = (self.vx - vx0) * 100 / n, (self.vz - vz0) * 100 / n, (self.turn - turn0) * 100 / n
        a, b = self.lean
        M0, turn = self.axes(yaw0, a, b), turn0
        g1, g2 = self.goals
        for i in range(n):
            s = (i + 1) / n
            t, vx, vz = turn0 + s * (self.turn - turn0), vx0 + s * (self.vx - vx0), vz0 + s * (self.vz - vz0)
            yaw = yaw0 + s * (self.yaw - yaw0)
            f = vx * sin(yaw) + vz * cos(yaw)
            a += LEAN[0] * (LEAN[1] * f - a)
            b += LEAN[2] * (LEAN[3] * f * t - b)
            M = self.axes(yaw, a, b)
            g = self.spot(*aims[i])
            self.roll += int(clamp(int(round(float(rolls[i]))) - self.roll, -1, 1))
            d = D[i]
            d[:9] = M.ravel()
            d[9:12] = x0 + s * (self.x - x0), y0 + s * (self.height - y0), z0 + s * (self.z - z0)
            d[12:15] = g * W[0] + g1 * W[1] + g2 * W[2]
            d[15:18] = M0[:, 0] * ax + M0[:, 2] * az
            d[18:21], d[21:24] = M0[:, 1] * turn, M0[:, 1] * al
            d[24:27] = -self.hand * OFF, TOP - self.drop(), AHEAD
            d[27], d[28] = radians(12.5 * self.roll), FLOOR
            g1, g2, M0, turn = g, g1, M, t
        self.goals = [g1, g2]
        self.aim = np.array(aims[-1], float)
        self.frame, self.lean = (M0, D[-1, 9:12]), (a, b)
        return D

    def settle(self, steps, y1, y2):
        """steps holds tip, face, shaft and speed of the blade after every 10 ms."""
        before = self.wood
        self.pose, self.tip, self.speed, self.y1, self.y2 = steps[-1, :9].copy(), steps[-1, :3].copy(), steps[-1, 9:12], y1, y2
        self.grip(*self.frame, self.tip)
        d = self.wood @ before.T
        rate = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / 2 * 100 / self.n
        self.write(np.clip(1.5 * rate - .5 * self.rate, -22, 22))
        self.rate = rate

    def _skate(self, strafe, drive, sprint, slide, stop, h):
        """The network of skate.py: how the three speeds change per second under these keys."""
        fx, fz = self.front
        r, f = self.local()
        x = np.array([r / 3, f / 6, self.turn / 2, sprint, slide, stop, strafe, drive])
        for w, b in SKATE[:-1]:
            x = np.tanh(x @ w + b)
        x = (x @ SKATE[-1][0] + SKATE[-1][1]) * 10 * h
        r, f = r + x[0], f + x[1]
        vx, vz = r * fz + f * fx, -r * fx + f * fz
        self.x, self.z = self.x + (self.vx + vx) / 2 * h, self.z + (self.vz + vz) / 2 * h
        turn = self.turn + x[2]
        self.yaw += (self.turn + turn) / 2 * h
        self.vx, self.vz, self.turn = vx, vz, turn

    def _keep(self, strafe, drive, sprint, slide, stop, u, h):
        fx, fz = self.front
        r, f = self.local()
        row = np.array([r, f, self.turn, strafe, drive, sprint, stop, float(u[10]), self.lateral])
        dv = np.array(KEEPER["slide" if slide else "stand"]) @ row * (h / .0333)
        self.dashed += h
        if slide and u[11] and self.dashed > .3 and self.bar > .1:
            dv[0] += 5.6 * float(u[11])
            self.dashed = 0.
        r, f = r + dv[0], f + dv[1]
        vx, vz = r * fz + f * fx, -r * fx + f * fz
        self.x, self.z = self.x + (self.vx + vx) / 2 * h, self.z + (self.vz + vz) / 2 * h
        self.vx, self.vz = vx, vz
        self.turn += dv[2]
        self.yaw += self.turn * h
        self.lateral += .14 * (float(u[10]) * (not slide) - self.lateral)
        self.bar = clamp(self.bar + (-.714 if sprint else .10) * h, 0., 1.)
        self.sprint = sprint
        self.pads = [int(u[8] > .5 and slide), int(u[9] > .5 and slide)]

    def _solid(self):
        clear, nx, nz = motion.boards(self.x, self.z)
        self.wall = clear < .38
        if self.wall:
            self.x += nx * (clear - .38)
            self.z += nz * (clear - .38)
            out = max(0., nx * self.vx + nz * self.vz)
            self.vx -= out * nx
            self.vz -= out * nz
        self.cage = False
        if not self.keeper:
            w, front, back = CAGE
            end = 1 if self.z > 0 else -1
            z = end * self.z
            if abs(self.x) < w and front < z < back:
                self.cage = True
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
            p.vx += s * nx * close * .55
            p.vz += s * nz * close * .55
