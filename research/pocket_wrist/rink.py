"""Many solo rinks side by side. The skater is that of benchmarks/pond/bodies.py as arrays, the puck is that of benchmarks/pond/ice.py.
The numbers are those of the pond, about 20 times as fast. NumPy only.

One skater per rink, no goalies, no rivals, no house player: the base player presses nothing and leaves the stick where it was.
That is the solo drill that Codex plays in the game (1.5 seconds with the puck). Brains() plays one brain file for all rinks.
"""
import json

import numpy as np

from benchmarks.pond import bodies, ice
from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu.geometry import blade, board, rot
from phl_brains.ctu.protocol import angles, timing

SKATE, TURN = bodies.SKATER, bodies.SKATER["turn"]
LEAN, HEART, OFF, AHEAD, TOP, LENGTH = (getattr(bodies, k) for k in ("LEAN", "HEART", "OFF", "AHEAD", "TOP", "LENGTH"))
SEEN = FIELDS[:41]                                      # what a skater sees of himself, the puck, the net and the boards
NET = 40.25924


def axes(yaw, a, b):
    """Right, up and front of the leaning bodies, as rows."""
    fx, fz = np.sin(yaw), np.cos(yaw)
    ux, uz = fx * a + fz * b, fz * a - fx * b
    uy = np.sqrt(np.maximum(0., 1 - ux * ux - uz * uz))
    k = fx * ux + fz * uz
    n = np.stack([fx - ux * k, -uy * k, fz - uz * k], -1)
    n /= np.sqrt((n * n).sum(-1))[:, None]
    u = np.stack([ux, uy, uz], -1)
    return np.stack([ice.cross(u, n), u, n], 1)


def boards(x, z):
    dx, dz = x - np.clip(x, -9, 9), z - np.clip(z, -33, 33)
    d = np.hypot(dx, dz)
    s = np.maximum(d, 1e-300)
    side = np.abs(x) - 9 > np.abs(z) - 33
    clear = np.where(d > 0, 13.5 - d, np.where(side, 22.5 - np.abs(x), 46.5 - np.abs(z)))
    nx = np.where(d > 0, dx / s, np.where(side, np.where(x >= 0, 1., -1.), 0.))
    nz = np.where(d > 0, dz / s, np.where(side, 0., np.where(z >= 0, 1., -1.)))
    return clear, nx, nz


class Rinks:
    def __init__(self, starts, seeds):
        """starts: objects with b (…, 10, 48), f (…, 12) and focus, such as an Opening. The last row counts. One random stream per seed."""
        men, puck = [], []
        self.me = np.array([s.focus for s in starts])
        for s in starts:
            b = s.b[-1].copy()
            extra = np.zeros((10, 2), "f4")
            extra[:] = angles(b)
            men.append(bodies.Body(b[s.focus], extra[s.focus]))
            puck.append(s.f[-1][4:10].astype(float))
        self.n, puck = len(men), np.array(puck)
        g = lambda k: np.array([getattr(m, k) for m in men], float)
        for k in ("side hand x z vx vz yaw turn bar height sprint slide stop fallen strafe drive roll since swing "
                  "aim lean up tip speed rate wood goals row").split():
            setattr(self, k, g(k))                                      # one row per rink, the names of bodies.Body
        self.past, self.pose = g("past")[:, None], g("pose")[:, None]
        self.puck = ice.Puck(puck[:, :3], puck[:, 3:], params=ice.load(), noise=ice.Noise(seeds))
        self.spring, self.t, self.near = np.array(self.puck.p["SPRING"], float), 0, []
        self.pace = np.column_stack([self.vx, self.vz])

    # ---- what the brain sees, as in phl_brains/ctu/skater.py
    def view(self):
        b, x, v = self.row.astype("f4"), self.puck.x.astype("f4"), self.puck.v.astype("f4")
        front = rot(b[:, 7:11], np.array([0., 0., 1.]))[:, [0, 2]]
        front /= np.maximum(np.linalg.norm(front, axis=1), 1e-4)[:, None]
        ahead, right = front, front[:, [1, 0]] * [1., -1.]                       # physical right, whatever the hand
        o, vel, side = b[:, [4, 6]], b[:, [11, 13]], b[:, 0]
        tip, vtip = blade(b)
        far, normal = board(o)
        lr, lf = (lambda q: (q * right).sum(1)), (lambda q: (q * ahead).sum(1))
        flat = lambda q: q[:, [0, 2]]
        s = dict.fromkeys(SEEN)
        s["time"], s["remaining"] = np.full(self.n, self.t / 30), np.full(self.n, 30 - self.t / 30)
        s["speed"], s["vr"], s["vf"] = np.linalg.norm(vel, axis=1), lr(vel), lf(vel)
        s["stamina"], s["sprinting"], s["sliding"], s["stopping"], s["fallen"], s["hand"] = b[:, 17], b[:, 19], b[:, 20], b[:, 21], b[:, 3], b[:, 1]
        s["x"], s["z"] = o[:, 0] * side, o[:, 1] * side
        s["attack_right"], s["attack_ahead"] = right[:, 1] * side, ahead[:, 1] * side
        d, dv = flat(x) - o, flat(v)
        s["puck.right"], s["puck.ahead"], s["puck.distance"] = lr(d), lf(d), np.linalg.norm(d, axis=1)
        s["puck.height"], s["puck.rise"], s["puck.vr"], s["puck.vf"], s["puck.speed"] = x[:, 1], v[:, 1], lr(dv), lf(dv), np.linalg.norm(dv, axis=1)
        s["puck.closing"] = (d * (vel - dv)).sum(1) / np.maximum(.05, np.linalg.norm(d, axis=1))
        st, sv = flat(tip) - o, flat(vtip)
        s["stick.right"], s["stick.ahead"], s["stick.height"], s["stick.vr"], s["stick.vf"] = lr(st), lf(st), tip[:, 1], lr(sv), lf(sv)
        s["stick.gap"] = np.linalg.norm(x - tip, axis=1)
        for name, end in (("goal", 1), ("own_goal", -1)):
            q = np.stack([np.zeros(self.n), end * side * NET], 1) - o
            s[name + ".right"], s[name + ".ahead"], s[name + ".distance"] = lr(q), lf(q), np.linalg.norm(q, axis=1)
        s["wall.distance"], s["wall.right"], s["wall.ahead"], s["wall.closing"] = far, lr(normal), lf(normal), (vel * normal).sum(1)
        s["close_control"] = ((s["stick.gap"] < .88) & (np.linalg.norm(vel - dv, axis=1) < 8) & (x[:, 1] < .5)).astype(float)
        return s

    def arm(self):
        """Roll, pitch and yaw that he asked for last."""
        return np.column_stack([self.roll, self.aim])

    # ---- one decision
    def step(self, keys, arm, at_once=False):
        """keys: strafe, drive, sprint, pivot, brake. arm: roll, pitch, yaw. at_once: the aim jumps in the first 10 ms instead of gliding."""
        n = timing(self.t)
        strafe, drive, sprint, slide, stop = np.rint(np.asarray(keys, float)).T
        old = self.x.copy(), self.z.copy(), self.vx.copy(), self.vz.copy(), self.yaw.copy(), self.turn.copy(), self.height.copy(), *self.lean.T.copy()
        on = sprint * (slide == 0) * (self.bar > np.where(self.sprint > 0, 0, .25))
        track = [self._skate(strafe, drive, on, slide, stop) for _ in range(n)]
        self.bar = np.clip(self.bar + np.where(on > 0, -.714, .10) * n / 100, 0., 1.)
        self.sprint, self.slide, self.stop, self.strafe, self.drive = on, slide, stop, strafe, drive
        self._solid()
        self.height = self.height + .5 * (np.where(slide > 0, -.02, .035) - self.height)
        aim, aims, arm = self.aim, [], np.asarray(arm, float)
        for k in range(n):
            to = arm[:, 1:] if at_once else self.aim + (arm[:, 1:] - self.aim) * (k + 1) / n
            aim = np.clip(aim + np.rint((to - aim) * 10) * .1, bodies.LOW, bodies.HIGH)
            aims.append(aim)
        D = self._plan(old, track, aims, arm[:, 0], n)
        out = self.puck.step(D[:, None], self.pose, self.past, np.ones((self.n, 1), bool))
        self._settle(out["blades"][:, 0], n)
        self._held(out, n)
        self.t += 1

    def _held(self, out, n):
        """Every 10 ms: is the puck near the blade, low and at his pace?"""
        before, self.pace = self.pace, np.column_stack([self.vx, self.vz])
        s, puck = (np.arange(1, n + 1) / n)[None, :, None], out["path"]
        pace = (1 - s) * before[:, None] + s * self.pace[:, None]
        gap = np.linalg.norm(out["blades"][:, 0, :, :3] - puck[:, :, :3], axis=-1)
        slip = np.linalg.norm(pace - puck[:, :, [3, 5]], axis=-1)
        self.near.append((gap < .88) & (slip < 8) & (puck[:, :, 1] < .5) & (self.fallen < .5)[:, None])

    def _skate(self, strafe, drive, sprint, slide, stop):
        self.since = np.where(slide == self.slide, np.minimum(self.since + 1, 99), 0)
        down = slide > 0
        pick = lambda pair: np.where(down, pair[1], pair[0])
        top = np.where(down, TURN["top"][1], TURN["top"][1] + (TURN["top"][0] - TURN["top"][1]) * np.minimum(1, self.since / TURN["settle"]))
        gain = np.where(down & (self.since < 15), TURN["gain"][2], pick(TURN["gain"]))
        pull = np.where(strafe * self.turn < 0, pick(TURN["brake"]) * strafe - TURN["fade"] * self.turn,
                        np.where(strafe == 0, -TURN["rest"] * self.turn,
                                 np.where(np.abs(self.turn) > top, -TURN["over"] * self.turn, gain * strafe - TURN["fade"] * self.turn)))
        pull = pull - TURN["recoil"] * self.swing
        self.slide = slide
        self.turn = self.turn + pull * .01
        self.yaw = self.yaw + self.turn * .01
        dx, dz = np.sin(self.yaw), np.cos(self.yaw)
        ahead, side = self.vx * dx + self.vz * dz, self.vx * dz - self.vz * dx
        fade = np.where(stop > 0, SKATE["slide_stop"], SKATE["slide"])
        gain = np.where(drive * ahead < 0, np.where((drive > 0) & (strafe != 0) & (ahead < -.5), SKATE["brake_turning"], SKATE["brake"]),
                        np.where(np.abs(ahead) >= SKATE["top"], np.where((sprint > 0) & (drive > 0), SKATE["sprint_over"], 0),
                                 np.where((sprint > 0) & (drive > 0), np.maximum(SKATE["sprint"], SKATE["start"][0] - SKATE["start"][1] * ahead),
                                          np.where(drive > 0, SKATE["ahead"], np.where(sprint > 0, SKATE["back"][1], SKATE["back"][0])))))
        a2 = ahead + (gain * drive - (SKATE["fade"] + SKATE["stop"] * stop) * ahead - np.where(ahead > 8.36, .22, 0)) * .01
        s2 = np.where(stop > 0, side * (1 - SKATE["stop"] * .01), side - np.clip(side, -SKATE["grip"] * .01, SKATE["grip"] * .01))
        ahead, side = np.where(down, ahead * (1 - fade * .01), a2), np.where(down, side * (1 - fade * .01), s2)
        self.vx, self.vz = ahead * dx + side * dz, ahead * dz - side * dx
        a, b = self.lean.T
        go = self.vx * dx + self.vz * dz
        a, b = a + LEAN[0] * (LEAN[1] * go - a), b + LEAN[2] * (LEAN[3] * go * self.turn - b)
        ux, uz = dx * a + dz * b, dz * a - dx * b
        self.x, self.z = self.x + self.vx * .01 - HEART * (ux - self.up[:, 0]), self.z + self.vz * .01 - HEART * (uz - self.up[:, 1])
        self.lean, self.up = np.column_stack([a, b]), np.column_stack([ux, uz])
        return self.x, self.z, self.vx, self.vz, self.yaw, self.turn, a, b

    def _solid(self):
        clear, nx, nz = boards(self.x, self.z)
        hit = clear < .38
        self.x, self.z = self.x + np.where(hit, nx * (clear - .38), 0), self.z + np.where(hit, nz * (clear - .38), 0)
        out = np.where(hit, np.maximum(0., nx * self.vx + nz * self.vz), 0.)
        self.vx, self.vz = self.vx - out * nx, self.vz - out * nz
        w, front, back = bodies.CAGE
        end = np.where(self.z > 0, 1, -1)
        z = end * self.z
        for i in np.flatnonzero((np.abs(self.x) < w) & (front < z) & (z < back)):                # rare: a skater in the net
            e, zi = end[i], z[i]
            gaps = (w - abs(self.x[i]), zi - front, back - zi)
            k = gaps.index(min(gaps))
            if k == 0:
                s = 1 if self.x[i] > 0 else -1
                self.x[i], self.vx[i] = s * w, max(0., s * self.vx[i]) * s
            elif k == 1:
                self.z[i], self.vz[i] = e * front, -max(0., -e * self.vz[i]) * e
            else:
                self.z[i], self.vz[i] = e * back, max(0., e * self.vz[i]) * e

    def _target(self, aim, M, place):
        p, y = np.radians(aim).T
        spot = np.stack([LENGTH * np.cos(p) * np.sin(y) - self.hand * OFF, TOP - LENGTH * np.sin(p), LENGTH * np.cos(p) * np.cos(y) + AHEAD], -1)
        low = bodies.FLOOR - ((spot * M[:, :, 1]).sum(1) + place[:, 1])
        spot = np.where(low[:, None] > 0, spot + low[:, None] * M[:, :, 1], spot)
        way = np.stack([np.cos(p) * np.sin(y), -np.sin(p), np.cos(p) * np.cos(y)], -1)
        return spot, np.einsum("ncd,nd->nc", M, bodies.bow(np.einsum("nc,ncd->nd", way, M)))

    def _plan(self, old, track, aims, roll, n):
        x, z, vx0, vz0, yaw, turn, y0, a, b = old
        W, D = self.spring, np.zeros((self.n, n, ice.DIM))
        off = [p - q for p, q in zip((self.x, self.z, self.vx, self.vz), track[-1])]
        M0 = axes(yaw, a, b)
        g1, g2 = (tuple(self.goals[:, k, c] for c in (0, 1)) for k in (0, 1))
        for i, (x, z, vx, vz, yaw, t, a, b) in enumerate(track):
            s = (i + 1) / n
            vx, vz = vx + s * off[2], vz + s * off[3]
            M, place = axes(yaw, a, b), np.column_stack([x + s * off[0], y0 + s * (self.height - y0), z + s * off[1]])
            g = self._target(aims[i], M, place)
            self.roll = self.roll + np.clip(np.rint(roll) - self.roll, -1, 1)
            d = D[:, i]
            d[:, :9], d[:, 9:12] = M.reshape(-1, 9), place
            d[:, 12:15], d[:, 24:27] = (g[c] * W[3] + g1[c] * W[4] + g2[c] * W[5] for c in (0, 1))
            d[:, 15:18] = M0[:, :, 0] * ((vx - vx0) * 100)[:, None] + M0[:, :, 2] * ((vz - vz0) * 100)[:, None]
            d[:, 18:21], d[:, 21:24] = M0[:, :, 1] * turn[:, None], M0[:, :, 1] * ((t - turn) * 100)[:, None]
            d[:, 27] = np.radians(12.5 * self.roll)
            g1, g2, M0, turn, vx0, vz0 = g, g1, M, t, vx, vz
        self.goals = np.stack([np.stack(g1, 1), np.stack(g2, 1)], 1)
        self.aim, self.M = aims[-1], M0
        return D

    def _settle(self, steps, n):
        before = self.wood
        self.tip, self.speed = steps[:, -1, :3].copy(), steps[:, -1, 9:12].copy()
        z = steps[:, -1, 6:9]
        side = ice.unit(np.stack([z[:, 2], 0 * z[:, 0], -z[:, 0]], -1))
        self.wood = np.stack([side, ice.cross(z, side), z], -1)
        d = np.einsum("nab,ncb->nac", self.wood, before)
        rate = np.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]], -1) / 2 * 100 / n
        now = np.clip(1.5 * rate - .5 * self.rate, -22, 22)
        self.rate, self.swing = rate, (self.M[:, 1] * now).sum(1) - self.turn
        top = self.tip - .118 * self.wood[:, :, 1] - 1.328 * self.wood[:, :, 2]
        q = bodies.quaternion(np.stack([np.swapaxes(self.M, 1, 2), self.wood], 1))
        b = np.zeros((self.n, 48))
        b[:, 0], b[:, 1], b[:, 3] = self.side, self.hand, self.fallen
        b[:, 4], b[:, 5], b[:, 6], b[:, 7:11] = self.x, self.height, self.z, q[:, 0]
        b[:, 11], b[:, 13], b[:, 15], b[:, 17], b[:, 18] = self.vx, self.vz, self.turn, self.bar, np.hypot(self.vx, self.vz)
        b[:, 19], b[:, 20], b[:, 21], b[:, 22:25], b[:, 25:29], b[:, 32:35] = self.sprint, self.slide, self.stop, top, q[:, 1], now
        b[:, 29:32] = self.speed - np.cross(now, self.tip - top)
        b[:, 35], b[:, 36], b[:, 37] = self.roll, self.strafe, self.drive
        self.row = b


# ---------------------------------------------------------------- a brain file for many skaters at once

def _div(a, b):
    return np.where(np.abs(b) > 1e-6, a / np.where(np.abs(b) > 1e-6, b, 1), 0.)


BIG = lambda v: np.clip(v, -10_000., 10_000.)
OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": _div, "min": np.minimum, "max": np.maximum, "abs": np.abs,
       "neg": np.negative, "sin": np.sin, "cos": np.cos, "atan2": np.arctan2, "hypot": np.hypot, "tanh": np.tanh, "sqrt": lambda x: np.sqrt(np.maximum(x, 0.)),
       "<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b,
       "and": lambda a, b: (a > 0) & (b > 0), "or": lambda a, b: (a > 0) | (b > 0), "not": lambda x: x <= 0,
       "if": lambda x, y, z: np.where(x > 0, y, z), "clip": lambda x, lo, hi: np.maximum(lo, np.minimum(x, hi))}


def read(e, env):
    if isinstance(e, str):
        return env[e]
    if not isinstance(e, list):
        return np.float64(e)
    return BIG(np.asarray(OPS[e[0]](*(read(q, env) for q in e[1:])), float))


def control(k, v):
    if k in ("sprint", "pivot", "brake"):
        return (v >= .5).astype(float)
    if k == "pitch":
        return np.clip(v, -25., 80.)
    if k == "yaw":
        return np.clip(v, -92.5, 92.5)
    return np.copysign(np.minimum(4 if k == "roll" else 1, np.floor(np.abs(v) + .5)), v)


NOBODY = {f: 120. if f.split(".")[-1] in ("distance", "stick_gap", "puck_gap") else 0. for f in FIELDS[44:-8]}


class Brains:
    """phl_brains/runtime.py for n skaters with one file."""

    def __init__(self, brain, n):
        self.d = brain if isinstance(brain, dict) else json.loads(brain)
        self.memory, self.n = np.zeros((8, n)), n
        layers = self.d.get("network", {}).get("layers", [])
        self.layers = [(np.array(q["weights"]), np.array(q["bias"]), q["activation"]) for q in layers]

    def step(self, seen, base):
        """seen: the 41 fields. base: n x 8 controls of the base player. Returns n x 8 controls and which were set."""
        env = {**{k: v.astype(float) for k, v in seen.items()}, **NOBODY, "pressure": 120., "threat": 120., "mate_gap": 120.}
        env.update((f"mem.{i}", self.memory[i]) for i in range(8))
        env.update(("base." + k, base[:, i]) for i, k in enumerate(CONTROLS))
        if self.layers:
            self.inputs = x = np.stack([np.broadcast_to(read(e, env), self.n) for e in self.d["network"]["inputs"]], 1)
            for w, b, act in self.layers:
                x = BIG(x @ w.T + b)
                x = np.tanh(x) if act == "tanh" else np.maximum(x, 0) if act == "relu" else x
            env.update((f"net.{i}", x[:, i]) for i in range(x.shape[1]))
        env.update(("out." + k, control(k, base[:, i])) for i, k in enumerate(CONTROLS))
        for rule in self.d["rules"]:
            on = np.broadcast_to(read(rule.get("when", 1), env), self.n) > 0
            if on.any():
                new = {k: control(k, np.broadcast_to(read(v, env), self.n)) for k, v in rule["set"].items()}
                env.update(("out." + k, np.where(on, v, env["out." + k])) for k, v in new.items())
        new = {int(i): np.broadcast_to(read(e, env), self.n) for i, e in self.d.get("memory", {}).items()}
        self.memory = np.stack([new.get(i, self.memory[i]) for i in range(8)])
        return np.stack([env["out." + k] for k in CONTROLS], 1)
