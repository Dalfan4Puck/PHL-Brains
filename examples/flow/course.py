"""Choose a short skating continuation from observed human courses.

The physical transition is neural, as are estimates of retention and the human motion prior.
All positions are relative to the current skater or in the mirrored attacking end.
"""

import numpy as np
from phl_brains import FIELDS
from phl_brains.ctu.geometry import NET
from . import weights, forecast

COLD = (0.0,) * 16


def surface(x, z):
    a = np.abs(x) - 9.0
    b = np.abs(z) - 33.0
    return 13.5 - np.minimum(0, np.maximum(a, b)) - np.hypot(np.maximum(a, 0), np.maximum(b, 0))


def space(x, z):
    nx = np.abs(x) - 1.72
    nz = np.abs(np.abs(z) - 40.92) - 0.76
    return np.minimum(0, np.maximum(nx, nz)) + np.hypot(np.maximum(nx, 0), np.maximum(nz, 0))


def baseline(x, h, state, move):
    # The public clock yields 3/4/3 ticks. The last two headings estimate the average spin.
    phase = round(30 * x["time"]) % 3
    step = (0.03, 0.03, 0.04)[phase]
    w = (h[0] * x["attack_ahead"] - h[1] * x["attack_right"]) / step
    last = [*state[2:4], x["sprinting"], x["sliding"], x["stopping"], h[7], h[3], h[4]]
    return phase, np.clip(w, -5.5, 5.5), last


class Course:
    initial = COLD

    def __init__(self):
        self.m = weights("paths")
        self.turn = weights("skate")
        self.carry = weights("carry")
        menu = self.m["menu"].copy()
        inv = menu.copy()
        inv[:, :, 0] *= -1
        self.set = np.concatenate([menu, inv], axis=0)

    def infer(self, x, h, state, move):
        phase, w, last = baseline(x, h, state, move)
        key = int(state[0])
        age = int(state[1])
        # Carry out the next slice of the selected human trajectory. Replan immediately after a loss.
        if age > 0:
            v = self.set[key, 4 - age].copy()
            if x["stamina"] < 0.055:
                v[2] = 0.0
            return v, (float(key), float(age - 1), *map(float, v), 1.0) + (0.0,) * 8
        o = np.array([[x[c] for c in FIELDS[:41]]], "f")
        p = forecast.likely_paths(self.m, forecast.position_features(o, np.array([w])))[0]
        p -= p.max()
        # The second half uses the original path's likelihood with a mirror penalty.
        prior = np.concatenate([p, np.maximum(p - 1.75, -5.0)])
        # Evaluate a complete second of trajectory for each candidate.
        candidates = self.set
        n = len(candidates)
        q = np.broadcast_to(np.array([x["vr"], x["vf"], w, x["stamina"], *last[:5]], "f"), (n, 9))
        pos = np.zeros((n, 2), "f")
        angle = np.zeros(n, "f")
        tracks = []
        for i in range(8):
            q, local, da = forecast.update(
                self.turn, q, np.full(n, (phase + i) % 3), candidates[:, 4 * i : 4 * i + 4]
            )
            s, c = np.sin(angle), np.cos(angle)
            pos[:, 0] += local[:, 0] * c + local[:, 1] * s
            pos[:, 1] += local[:, 1] * c - local[:, 0] * s
            angle += da
            tracks.append(np.column_stack([pos, angle, q[:, :4]]))
        path = np.stack(tracks, 1)
        context = forecast.factors(
            np.broadcast_to(o, (n, 41)),
            np.full(n, w),
            np.broadcast_to(np.array(last, "f"), (n, 8)),
            candidates[:, :12],
        )
        value = forecast.retention(self.carry, context)
        z = value.mean(0)
        uncertainty = value.std(0)
        # Project the blade-side puck and the skater separately.
        t = (np.arange(1, 9, dtype="f") * 4 / 30)[None, :]
        a = path[:, :, 2]
        c = np.cos(a)
        s = np.sin(a)
        px, pz = path[:, :, 0], path[:, :, 1]
        vr, vf = path[:, :, 3], path[:, :, 4]
        early = (1.0 - t / 0.4).clip(0, 1)
        fade = ((t - 0.4) / 0.65).clip(0, 1)
        pr = (1.0 - fade) * (
            (1.0 - early) * z[:, 10:11] * x["hand"] + early * x["puck.right"]
        ) + fade * 0.35 * x["hand"]
        pa = (1.0 - fade) * ((1.0 - early) * z[:, 11:12] + early * x["puck.ahead"]) + 1.83 * fade
        pr = pr.clip(-2.0, 2.0)
        pa = pa.clip(0.55, 2.8)
        puckx = px + c * pr + s * pa
        puckz = pz + c * pa - s * pr
        r, f = x["attack_right"], x["attack_ahead"]
        gx = px * f - pz * r + x["x"]
        gz = px * r + pz * f + x["z"]
        diskx = puckx * f - puckz * r + x["x"]
        diskz = puckx * r + puckz * f + x["z"]
        dx = -gx
        dz = NET - gz
        ax = dx * f + dz * r
        az = dz * f - dx * r
        ar = ax * c - az * s
        af = az * c + ax * s
        toward = af / np.maximum(0.5, np.hypot(ar, af))
        # Reward progress into shooting range while still looking up the ice.
        goal = np.hypot(1.11 * dx, dz - 6.2)
        progress = np.hypot(1.11 * x["x"], NET - x["z"] - 6.2) - goal
        north = np.minimum(dz - 2.0, np.maximum(-1.0, (gz - x["z"])))
        v = np.hypot(vr, vf)
        keep = (
            1.2 * z[:, 0]
            + 2.15 * z[:, 1]
            + 1.4 * z[:, 2]
            + 1.3 * z[:, 3]
            + 0.83 * z[:, 4]
            + 0.72 * z[:, 9]
            - 1.1 * z[:, 5]
            - 0.72 * z[:, 6]
            + 0.26 * z[:, 7]
            - 0.95 * z[:, 8]
            - 1.05 * z[:, 16]
            - 0.8 * uncertainty[:, 2]
        )
        pace = progress * 0.85 + 0.27 * north + 1.34 * toward + 0.15 * v + 0.10 * vf
        pace += np.exp(-((goal / 5.0) ** 2)) * 1.22
        # Impact predictions. The inputs describing other people arrive 100 ms late.
        clearance = surface(gx, gz)
        puckwall = surface(diskx, diskz)
        danger = (
            2.8 * np.clip(1.21 - clearance, 0, 4.0)
            + 1.65 * np.clip(0.60 - puckwall, 0, 3.0)
            + 3.6 * np.clip(1.32 - space(gx, gz), 0, 1.95)
            + 2.6 * np.clip(0.49 - space(diskx, diskz), 0, 1.7)
        )
        trap = np.zeros_like(danger)
        for entity in (
            "rival1",
            "rival2",
            "rival3",
            "rival4",
            "mate1",
            "mate2",
            "mate3",
            "goalie",
            "our_goalie",
        ):
            if x[entity + ".distance"] > 20.0:
                continue
            bodyx = x[entity + ".right"]
            bodyz = x[entity + ".ahead"]
            velx = x[entity + ".vr"]
            velz = x[entity + ".vf"]
            keeper = "goalie" in entity
            for length, amount in ((0.40, 0.58), (1.4, 0.42)):
                tau = 0.1 + length * (1 - np.exp(-t / length))
                ex = bodyx + velx * tau
                ez = bodyz + velz * tau
                gap = np.hypot(ex - px, ez - pz)
                danger += amount * (2.9 if keeper else 1.89) * np.clip((2.5 if keeper else 2.0) - gap, 0, 2.1)
                if entity.startswith("rival") or keeper:
                    tx = x[entity + ".stick_right"] + velx * tau
                    tz = x[entity + ".stick_ahead"] + velz * tau
                    arrival = np.hypot(tx - puckx, tz - puckz)
                    trap += amount * (
                        2.15 * np.exp(-0.5 * (arrival / 1.32) ** 2)
                        + 1.32 * np.exp(-0.5 * (np.hypot(ex - puckx, ez - puckz) / 1.72) ** 2)
                    )
        risk = danger.max(1) + 0.58 * danger.mean(1) + 0.91 * trap.max(1) + 0.35 * trap.mean(1)
        spent = candidates[:, :12, 2].mean(1)
        use = spent * np.clip((0.34 - x["stamina"]) * 6.0, -0.2, 2.1)
        jerk = np.mean(abs(candidates[:, :4] - np.asarray(last[:5])[None, None]), axis=1) @ [
            0.25,
            0.18,
            0.09,
            0.15,
            0.15,
        ]
        shift = 0.46 * np.abs(candidates[:, :4].mean(1) - move[:5]).mean(1)
        valid = prior.clip(-6.0, 0.0)
        hold = 1.67
        human = 0.18
        cost = 1.18
        merit = (
            hold * keep
            + 0.42 * pace.mean(1)
            + 0.66 * pace[:, -1]
            + human * valid
            - cost * risk
            - use
            - jerk
            - shift
        )
        key = int(np.argmax(merit))
        v = candidates[key, 0].copy()
        if x["stamina"] < 0.055:
            v[2] = 0.0
        return v, (float(key), 3.0, *map(float, v), 1.0) + (0.0,) * 8

    def step(self, x, h, state, move):
        if x["fallen"] or x["puck.height"] > 0.42 or x["puck.ahead"] < -0.65 or x["puck.distance"] > 3.35:
            return move, COLD
        speed = np.hypot(x["vr"] - x["puck.vr"], x["vf"] - x["puck.vf"])
        if not (x["close_control"] or (state[7] and x["stick.gap"] < 1.14 and speed < 7.3)):
            return move, COLD
        return self.infer(x, h, state, move)
