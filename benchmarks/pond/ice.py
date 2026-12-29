"""Puck, blades, goalies, boards and net of the pond. NumPy only, 100 steps a second, several rinks side by side.

Speeds come first, then places, as in the game. A blade hangs on a spring that pulls it to the aimed spot in the skater's
own tilted frame. A blow slows the blade as well as it moves the puck. Nothing bounces off a blade: puck and blade may
close the gap between them within a step and no more. contact.json holds the numbers.
"""
import json
from math import cos, hypot, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DT = .01
DIM = 32                        # numbers per blade and step, see Puck.step
NET, POST, BAR = 40.259, 1.75, 1.80                                     # goal line, half width and height of the mouth
SHELL = [(1.80, 39.85), (1.82, 40.75), (1.62, 41.20), (1.30, 41.50), (.9, 41.56)]
SHELL = np.array(SHELL + [(-x, z) for x, z in SHELL[::-1]])             # posts and mesh seen from above


def load(path=None):
    return json.loads(Path(path or HERE / "contact.json").read_text(encoding="utf-8"))


def dot(a, b):
    return (a * b).sum(-1)


def size(a):
    return np.sqrt(dot(a, a))


def cross(a, b):
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    for c in range(3):
        i, j = (c + 1) % 3, (c + 2) % 3
        out[..., c] = a[..., i] * b[..., j] - a[..., j] * b[..., i]
    return out


def unit(a):
    return a / np.maximum(size(a), 1e-9)[..., None]


def lie(top, tip, roll):
    """Face, shaft and third axis of a blade whose working point is at tip, held at top."""
    y = np.zeros_like(tip)
    for _ in range(2):
        z = unit(tip - .118 * y - top)
        x = unit(np.stack([z[..., 2], 0 * z[..., 0], -z[..., 0]], -1))
        y = cross(z, x)
    face = x * np.cos(roll)[..., None] + y * np.sin(roll)[..., None]
    return face, z, cross(z, face)


def plate(tip, face, shaft, lift, p):
    """The blade as a flat plate: middle, then the directions out of the face, to the heel and up."""
    c, s = cos(np.radians(p["TH"])), sin(np.radians(p["TH"]))
    return tip + p["CF"] * face + p["CU"] * lift + p["CZ"] * shaft, face, c * shaft + s * lift, c * lift - s * shaft


def meet(x, blade, side, p):
    """Gap between plate and puck, its direction, and the nearest spot on the plate. side remembers the face it lies on."""
    middle, face, along, up = blade
    rc, pc = p["R"] - p["ROUND"], p["P"] - p["ROUND"]
    lies = dot(x - middle, face)
    side = np.where(side == 0, np.where(lies > 0, 1., -1.), side)
    c = x.copy()
    for _ in range(8):                                  # nearest points of the two shapes, in turns
        d = c - middle
        l, u = np.clip(dot(d, along), p["A0"], p["A1"]), np.clip(dot(d, up), -p["H"], p["H"])
        on = middle + l[:, None] * along + u[:, None] * up
        e = on - x
        t = np.minimum(1, rc / np.maximum(np.hypot(e[:, 0], e[:, 2]), 1e-9))
        c = x + np.stack([e[:, 0] * t, np.clip(e[:, 1], -pc, pc), e[:, 2] * t], -1)
    d = c - on
    gap = size(d)
    inside = gap < 1e-4                                 # the plate cuts the puck, so push out through the face
    deep = side * lies - rc * np.hypot(face[:, 0], face[:, 2]) - pc * np.abs(face[:, 1])
    N = np.where(inside[:, None], side[:, None] * face, d / np.maximum(gap, 1e-9)[:, None])
    side = np.where(inside, side, np.where(lies > 0, 1., -1.))
    return np.where(inside, deep, gap) - p["T"] - p["ROUND"], N, side, l, u, on


def push(v, w, N, u, e, mu, p):
    """A blow against something heavy that moves at u. N points at the puck. Returns the puck's new speed and turn."""
    rim, turn = p["RIM"], .5 * p["RIM"] ** 2 * p["INERT"]
    rx, rz = -N[0] * rim, -N[2] * rim
    rel = v + [w * rz, 0, -w * rx] - u
    un = float(rel @ N)
    if un >= 0:
        return v, w
    j, slip = -(1 + e) * un, rel - un * N
    pace = sqrt(slip @ slip)
    t = slip / max(pace, 1e-9)
    arm = rz * t[0] - rx * t[2]
    k = j * N - min(mu * j, pace / (1 + arm * arm / turn)) * t
    return v + k, w + (rz * k[0] - rx * k[2]) / turn


def boards(x, z):
    """Distance to the boards and the direction towards them."""
    dx, dz = x - min(9, max(-9, x)), z - min(33, max(-33, z))
    d = hypot(dx, dz)
    if d > 0:
        return 13.5 - d, dx / d, dz / d
    a, b = abs(x) - 9, abs(z) - 33
    return (13.5 - a, -1. if x < 0 else 1., 0.) if a > b else (13.5 - b, 0., -1. if z < 0 else 1.)


class Noise:
    """Real blows miss the model by a little. One stream per rink, so a seed repeats exactly."""

    def __init__(self, seeds):
        self.rng = [np.random.default_rng([7, int(s)]) for s in seeds]

    def draw(self, steps, k, spread):
        """Per step and blade: along x and z as shares of the blow, and one part that does not grow with it."""
        level, share, steady = spread
        return np.stack([r.standard_normal((steps, k, 4)) for r in self.rng])[..., :3] * [share, share, steady]


class Puck:
    """n pucks: place x and speed v (n,3), and the turn w about the vertical axis."""

    def __init__(self, x, v, w=None, params=None, noise=None):
        self.x, self.v = np.array(x, float), np.array(v, float)
        self.w = np.zeros(len(self.x)) if w is None else np.array(w, float)
        self.p, self.noise, self.side = params or load(), noise, None

    def step(self, D, pose, y1, y2, here, live=None, rink=True, boxes=None):
        """Advance n rinks with k blades. pose (tip, face, shaft) and y1, y2, the last two places in the body frame, are
        changed in place. here says which blades exist and live which rinks still play.

        D is n,k,steps,DIM: 0 body frame (right, up, front), 9 its place, 12 aim part of the spring, 15 speeding up,
        18 turning rate and 21 its change, all in the body frame, 24 top hand in the body frame, 27 roll in radians, 28 floor."""
        p, x, v, w = self.p, self.x, self.v, self.w
        n, k, steps, _ = D.shape
        live, W = np.ones(n, bool) if live is None else np.array(live, bool), np.array(p["SPRING"])
        here = np.asarray(here, bool)
        if self.side is None:
            self.side = np.zeros((n, k))
        out = dict(impulse=np.zeros((n, steps, k)), iron=np.zeros((n, steps), bool), body=np.zeros((n, steps, 2), bool),
                   goal=np.zeros(n, int), path=np.zeros((n, steps, 9)), blades=np.zeros((n, k, steps, 12)))
        shake = self.noise.draw(steps, k, p["NOISE"]) if self.noise and any(p["NOISE"]) else None
        for i in range(steps):
            d = D[:, :, i]
            M, place, turn = d[..., :9].reshape(n, k, 3, 3), d[..., 9:12], d[..., 18:21]
            world = lambda a: np.einsum("nkc,nkcd->nkd", a, M)
            old = x.copy()
            v *= 1 - p["DRAG"] * DT
            v[:, 1] -= p["G"] * DT
            # where the spring takes every blade
            pull = -d[..., 15:18] - cross(turn, cross(turn, y1)) - cross(d[..., 21:24], y1) - 2 * cross(turn, (y1 - y2) / DT)
            tip = world(d[..., 12:15] + W[3] * y1 + W[4] * y2 + W[5] + W[6] * pull * DT ** 2) + place
            tip[..., 1] = np.maximum(tip[..., 1], d[..., 28])
            vb = (tip - pose[..., :3]) / DT
            top = world(d[..., 24:27]) + place
            near = here & (size(pose[..., :3] - x[:, None]) <= .9 + DT * (size(v)[:, None] + size(vb)))
            self.side[~near] = 0
            load = self.blows(near, tip, vb, pose, top, d[..., 27], live) if near.any() else np.zeros((n, k))
            if not near.any():
                v[:, 1] = np.maximum(v[:, 1], (p["REST"] - x[:, 1]) / DT)
            out["impulse"][:, i] = load
            if shake is not None:
                z = shake[:, i] * (live[:, None] & near)[..., None]
                v[:, 0] += (z[..., 0] * load + z[..., 2] * np.minimum(1, 5 * load)).sum(1)
                v[:, 2] += (z[..., 1] * load).sum(1)
            x[live] += v[live] * DT
            down = x[:, 1] < p["REST"]
            x[down, 1], v[down, 1] = p["REST"], np.maximum(v[down, 1], 0)
            # blades after the blow
            tip = pose[..., :3] + vb * DT
            tip[..., 1] = np.maximum(tip[..., 1], d[..., 28])
            row = np.concatenate([tip, *lie(top, tip, d[..., 27])[:2], (tip - pose[..., :3]) / DT], -1)
            y = np.einsum("nkcd,nkd->nkc", M, tip - place)
            pose[here], y2[here], y1[here] = row[here][:, :9], y1[here], y[here]
            out["blades"][:, :, i][here] = row[here]
            for q in np.flatnonzero(live):
                if boxes and abs(x[q, 2]) > 33:
                    self.goalies(q, old[q], (i, steps), boxes, out)
                if rink and (abs(x[q, 2]) > 38 or boards(x[q, 0], x[q, 2])[0] < 1 or np.abs(v[q]).max() > 60):
                    live[q] = self.fixed(q, old[q], i, out)
            out["path"][:, i, :3], out["path"][:, i, 3:6] = x, v
            out["path"][:, i, 7], out["path"][:, i, 8] = w, out["goal"]
        return out

    def blows(self, near, tip, vb, pose, top, roll, live):
        """Blades and ice share a few rounds of blows. Changes v, w and the blade speeds vb, returns the size of the blows."""
        p, x, v, w = self.p, self.x, self.v, self.w
        q, j = np.nonzero(near)
        load = np.zeros(near.shape)
        P = pose[q, j]
        gap, N, self.side[q, j], l, u, spot = meet(x[q], plate(P[:, :3], P[:, 3:6], P[:, 6:], cross(P[:, 6:], P[:, 3:6]), p), self.side[q, j], p)
        middle, _, along, up = plate(tip[q, j], *lie(top[q, j], tip[q, j], roll[q, j]), p)
        arm = (spot - x[q]) * [1, 0, 1]
        extra = (middle + l[:, None] * along + u[:, None] * up - spot) / DT - vb[q, j]      # the spot moves more than the middle
        soft = np.maximum(0, p["GIVE"] + p["GIVEL"] * l * l)                                # puck mass over blade mass there
        I = .5 * p["R"] ** 2 * p["INERT"]
        room = np.where(gap > 0, gap / DT, np.maximum(p["BIAS"] * gap / DT, -p["MAXB"]))
        turn = arm[:, 2] * N[:, 0] - arm[:, 0] * N[:, 2]
        stiff = 1 + soft * (1 + (p["GIVEH"] - 1) * N[:, 1] ** 2) + turn ** 2 / I
        tall = np.array([1, p["GIVEH"], 1])
        groups = [g for g in (np.flatnonzero((j == b) & live[q]) for b in range(near.shape[1])) if len(g)]
        press, floor = np.zeros(len(x)), (x[:, 1] - p["REST"]) / DT
        for _ in range(8):
            for g in groups:                                                                # one blade per rink at a time
                a, b, m, r, s = q[g], j[g], N[g], arm[g], soft[g][:, None]
                slip = lambda: v[a] + np.stack([w[a] * r[:, 2], 0 * w[a], -w[a] * r[:, 0]], -1) - vb[a, b] - extra[g]
                was = load[a, b]
                now = np.maximum(0, was - (dot(slip(), m) + room[g]) / stiff[g])
                add = now - was
                load[a, b] = now
                v[a] += add[:, None] * m
                vb[a, b] -= s * add[:, None] * m * tall
                w[a] += turn[g] * add / I
                rel = slip()
                rel -= dot(rel, m)[:, None] * m
                pace = size(rel)
                t = rel / np.maximum(pace, 1e-6)[:, None]
                lever = r[:, 2] * t[:, 0] - r[:, 0] * t[:, 2]
                grip = np.where((pace > 1e-6) & (add > 0), np.minimum(p["MU"] * add, pace / (1 + soft[g] + lever ** 2 / I)), 0)
                v[a] -= grip[:, None] * t
                vb[a, b] += s * grip[:, None] * t * tall
                w[a] -= lever * grip / I
            add = np.maximum(0, press - v[:, 1] - floor) - press
            press += add
            v[:, 1] += add
        return load

    def goalies(self, q, old, when, boxes, out):
        """Goalies are moving boxes. A box is (from, to, right, front, half width and depth, bottom, top, present)."""
        p, x, (i, steps) = self.p, self.x, when
        for part in (.25, .5, .75, 1.):
            s, spot, hit = (i + part) / steps, old + part * (x[q] - old), False
            for side, group in enumerate(boxes):
                for a, b, right, front, half, low, high, on in group:
                    if not on[q]:
                        continue
                    d = spot[[0, 2]] - (1 - s) * a[q] - s * b[q]
                    r, f = d @ right[q], d @ front[q]
                    dr, df = r - np.clip(r, -half[q, 0], half[q, 0]), f - np.clip(f, -half[q, 1], half[q, 1])
                    dy = spot[1] - np.clip(spot[1], low[q], high[q])
                    g = sqrt(dr * dr + df * df + dy * dy)
                    if g >= p["RIM"]:
                        continue
                    N, deep = np.array([front[q, 0], 0, front[q, 1]]), half[q, 1] - f + p["RIM"]
                    if g > 1e-6:
                        N, deep = np.array([dr * right[q, 0] + df * front[q, 0], dy, dr * right[q, 1] + df * front[q, 1]]) / g, p["RIM"] - g
                    pace = (b[q] - a[q]) / .0333
                    self.v[q], self.w[q] = push(self.v[q], self.w[q], N, np.array([pace[0], 0, pace[1]]), p["E_GOALIE"], p["MU_GOALIE"], p)
                    spot = spot + min(deep, .05) * N
                    out["body"][q, i, side] = hit = True
            if hit:
                old[:] = spot
                x[q] = spot + (1 - part) * self.v[q] * DT
                x[q, 1] = max(x[q, 1], p["REST"])
                return

    def fixed(self, q, old, i, out):
        """Boards, posts, mesh and the roof of the net. Returns False after a goal."""
        p, x, rim, still = self.p, self.x, self.p["RIM"], np.zeros(3)
        for part in (1 / 3, 2 / 3, 1.):
            spot, before = old + part * (x[q] - old), old[2] + (part - 1 / 3) * (x[q, 2] - old[2])
            hit = False
            clear, nx, nz = boards(spot[0], spot[2])
            if clear < rim:
                N = np.array([-nx, 0, -nz])
                self.v[q], self.w[q] = push(self.v[q], self.w[q], N, still, p["E_WALL"], p["MU_WALL"], p)
                spot, hit = spot + (rim - clear) * N, True
            end, z = -1 if spot[2] < 0 else 1, abs(spot[2])
            if 39.4 < z < 42 and abs(spot[0]) < 2.3 and spot[1] < BAR + rim:
                if abs(before) < NET <= z and abs(spot[0]) < POST and spot[1] < BAR - .1:
                    out["goal"][q] = end
                    return False
                e, d = np.diff(SHELL, axis=0), [spot[0], z] - SHELL[:-1]
                d = d - np.clip(dot(d, e) / dot(e, e), 0, 1)[:, None] * e
                best = np.argmin(size(d))
                far = size(d)[best]
                if far < rim + .03:
                    nx, nz = d[best] / max(far, 1e-9)
                    N, post = np.array([nx, 0, nz * end]), z < 40
                    self.v[q], self.w[q] = push(self.v[q], self.w[q], N, still, p["E_IRON"] if post else .1, .1, p)
                    spot, hit = spot + (rim + .03 - far) * N, True
                    out["iron"][q, i] |= post
                    z = abs(spot[2])
                if 39.85 < z < 41.3 and abs(spot[0]) < 1.8 and abs(spot[1] - BAR) < .1:
                    up = 1 if spot[1] > BAR else -1
                    if self.v[q, 1] * up < 0:
                        self.v[q, 1] *= -.3
                    spot[1], hit = BAR + .1 * up, True
                    out["iron"][q, i] |= z < 40.1
            if hit:
                x[q] = spot + (1 - part) * self.v[q] * DT
                x[q, 1] = max(x[q, 1], p["REST"])
                break
        return True
