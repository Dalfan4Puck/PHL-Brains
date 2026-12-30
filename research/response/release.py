"""Read the puck during the swing and select a follow-through from measured motion."""

import numpy as np

from examples.craft.forward import bound
from phl_brains.ctu.geometry import NET

from . import release_model as unwind
from .finish import Finish
from .flight import load, predict
from .recovery import velocity
from .strokes import teacher_menu, tracks, travel


def rink(o):
    a, b = o[13:15]
    x = o[11] + b * o[15] - a * o[16]
    z = o[12] + a * o[15] + b * o[16]
    return x, z


def rating(o, answer, bank, p):
    # Predict a goal-plane crossing with the same acceleration convention as the scorer.
    a, b = o[13:15]
    h = o[10]
    px, pz = rink(o)
    vr, vf, up, height, sr, sf = np.moveaxis(answer[:, :, -1], -1, 0)
    x = px + b * h * sr - a * sf
    z = pz + a * h * sr + b * sf
    vx = b * h * vr - a * vf
    vz = b * vf + a * h * vr
    left = NET - z
    length = np.hypot(left, x).clip(0.2)
    forward = (vz * left - vx * x) / length
    eta = left / np.maximum(1.6, vz)
    aim = x + np.clip(eta, -0.31, 2.6) * vx
    # Estimate the height at the mouth, including a possible crossing before the last time.
    seconds = np.clip(eta, -0.24, 2.0)
    high = np.maximum(0.052, height + up * seconds - 4.905 * seconds**2)
    current = o[11] + b * o[128] - a * o[129]
    deep = o[12] + a * o[128] + b * o[129]
    gv = b * o[132] - a * o[133]
    arrival = np.maximum(-0.30, (deep - z) / np.maximum(2.0, vz))
    keeper = np.clip(current + np.clip(0.2 * gv, -0.56, 0.56), -2.0, 2.0)
    clear = np.hypot(x + vx * arrival - keeper, 0.6 * (high - 0.37))
    edge = np.exp(-0.5 * ((abs(aim) - 1.21) / 0.54) ** 2)
    lift = np.exp(-0.5 * ((high - 1.03) / 0.44) ** 2)
    coverage = np.where(
        (o[130] < 30.0) & (arrival < seconds + 0.35), np.clip((clear - 0.24) / 1.05, 0, 1), 0.5
    )
    raw = (
        np.clip((forward - 8.8) / 6.0, 0.0, 1.0)
        * np.clip(vz / 3.0, 0.0, 1.0)
        * np.clip((eta + 0.32) / 0.11, 0.0, 1.0)
    )
    wide = np.maximum(0.0, abs(aim) - 1.34)
    clearance = np.maximum(0.0, high - 1.35)
    accuracy = np.exp(-0.5 * (wide / (0.42 + 0.020 * length)) ** 2 - 0.5 * (clearance / 0.34) ** 2)
    power = np.clip((forward - 12.0) / 14.0, 0.0, 1.0)
    value = raw * accuracy * (0.49 + 0.21 * power + 0.12 * edge + 0.1 * coverage + 0.08 * lift)
    # A small angle disagreement grows very quickly at a distant net.
    error = np.minimum(6.0, wide) + 0.8 * np.minimum(3.0, clearance)
    confidence = value.mean(0) - 0.28 * value.std(0)
    strength = forward.mean(0) - 0.24 * forward.std(0)
    deviation = np.minimum(6.0, np.abs(aim)).std(0) + 0.63 * np.minimum(2.8, high).std(0)
    score = (
        confidence
        - 0.060 * error.mean(0)
        - 0.044 * deviation
        - 0.088 * np.maximum(0.0, 13.4 - strength)
        + 0.118 * power.mean(0)
    )
    # Keep the draw smooth. There can be one backswing and one follow-through.
    y = bank[:, :, 2]
    variation = abs(np.diff(y, axis=1)).sum(1) - abs(y[:, -1] - y[:, 0])
    a2 = np.abs(np.diff(y, axis=1, n=2)).sum(1)
    score -= 0.00075 * np.maximum(0.0, variation - 35.0) + 0.00068 * np.maximum(0.0, a2 - 68.0)
    # Reward a release that comes off before the defender can close.
    v = np.linalg.norm(answer[:, :, :, :2], axis=-1)
    quick = (v[:, :, 1:4] > 13.5).mean((0, 2))
    score += 0.069 * quick
    return np.stack(
        [
            score,
            confidence,
            strength,
            aim.mean(0),
            high.mean(0),
            error.mean(0),
            coverage.mean(0),
            deviation,
            quick,
        ]
    )


class Aligned(Finish):
    def __init__(self, controller, folder, feedback=True):
        super().__init__(controller, folder)
        self.feedback = feedback
        self.full = load(folder / "unwind1.npz")
        self.residual = load(folder / "point1.npz")
        self.lessons = load(folder / "template1.npz")

    def clear(self):
        super().clear()
        self.near = 0
        self.position = None
        self.instant = False
        self.last = None

    def forecast(self, o, command, bank, w):
        y = unwind.infer(self.full, o, self.prev, command[:5], bank, w)
        q = rating(o, y, bank, self.prev)
        # An independent, shorter model sees only the first three hand orders.
        short = self.estimate(o, command, bank[:, :3])
        # Where both have an early, clean shot they should also agree on direction.
        early = np.clip((short[2] - 10.8) / 6.0, 0.0, 1.0) * np.clip(q[8] * 3.0, 0.0, 1.0)
        diff = np.minimum(6.0, abs(short[3] - q[3]))
        flat = np.minimum(3.0, abs(short[4] - q[4]))
        q[0] += early * (0.32 * short[1] - 0.073 * diff - 0.107 * flat)
        q[0] -= 0.088 * np.maximum(0.0, abs(q[3]) - 0.33) + 0.053 * q[7]
        q[0] += 0.045 * q[6]
        return q, y

    def consider(self, o, command):
        w = velocity(o, self.heading)
        p = self.prev
        rng = np.random.default_rng(877145)
        # Sample direct strokes as well as shots beginning with a motion on the puck.
        short = super().score(o, command)
        body, short_offer = short
        shortpath = np.concatenate([body, np.repeat(body[-1:], 9, axis=0)])
        # Only commit to a short strike in a tight pocket.
        # At the centre of the blade this forecast has much less time to drift.
        tight = (
            o[29] < 0.265
            and o[26] < 0.16
            and o[18] < 0.15
            and short_offer[1] > 0.38
            and short_offer[2] > 14.0
            and short_offer[5] < 1.55
            and short_offer[4] < 1.46
        )
        if tight:
            self.instant = True
            a, b, c, d, e, f, g = short_offer
            self.events.append(
                dict(
                    frame=self.n,
                    range=float(np.hypot(*(np.array(rink(o)) - [0.0, NET]))),
                    aim=b,
                    velocity=c,
                    skew=d,
                    height=e,
                    gap=float(o[29]),
                    yaw=float(p[2]),
                    family=-1,
                )
            )
            return shortpath
        self.instant = False
        structured = tracks(o, p, w, 288, rng)
        lessons = teacher_menu(o, p, 92, rng, self.lessons)
        n = 95
        smooth = np.repeat(shortpath[None], n, axis=0)
        smooth[:, :3] += rng.normal(size=(n, 3, 3)) * [0.66, 2.05, 3.45]
        smooth[:, 3:] = smooth[:, 2:3]
        bank = np.concatenate([shortpath[None], travel(p, smooth), lessons, structured])
        q, y = self.forecast(o, command, bank, w)
        if q[0].max() > -0.14:
            # Explore correlated changes without making the hand chatter.
            top = np.argsort(q[0])[-12:]
            local = np.repeat(bank[top], 21, axis=0)
            delta = rng.normal(size=(len(local), 3, 3)) * [0.8, 3.55, 5.45]
            x = np.linspace(0.0, 2.0, 12)[None, :, None]
            f = (
                delta[:, 0:1] * np.maximum(0.0, 1 - x)
                + delta[:, 1:2] * (1.0 - abs(x - 1))
                + delta[:, 2:3] * np.maximum(0.0, x - 1)
            )
            local = travel(p, local + f)
            add, shift = self.forecast(o, command, local, w)
            bank = np.concatenate([bank, local])
            q = np.concatenate([q, add], axis=1)
            y = np.concatenate([y, shift], axis=1)
        idx = q[0].argmax()
        merit, conf, power, lr, height, bad, room, dev, quick = q[:, idx]
        distance = np.hypot(*(np.array(rink(o)) - [0.0, NET]))
        self.scenes.append(
            [self.n, float(distance), float(conf), float(power), float(lr), float(height), float(bad)]
        )
        offer = min(1.0, max(0.0, (distance - 13.0) * 0.085))
        risk = 0.54 + 0.09 * offer
        if conf < risk or power < 14.0 or bad > 0.93 or merit < 0.24 or height > 1.60:
            return None
        self.events.append(
            dict(
                frame=self.n,
                range=float(distance),
                aim=float(conf),
                velocity=float(power),
                skew=float(lr),
                height=float(height),
                gap=float(o[29]),
                yaw=float(p[2]),
                family=int(idx),
            )
        )
        self.start_p = self.prev.copy()
        self.start_u = command[:5].copy()
        self.start_spin = w
        self.last = np.array([o[19] * o[10], o[20], o[21], o[18], 0.0, 0.0], "f")
        self.position = (o.copy(), y[:, idx].mean(0))
        return bank[idx].copy()

    def finish(self, o, k):
        # Measure slide in the original camera frame. Commands are already stored,
        # including all corrections and rate limits that the controller applied.
        initial = self.position[0]
        px, pz = rink(initial)
        x, z = rink(o)
        a, b = o[13:15]
        vx = b * o[19] - a * o[20]
        vz = a * o[19] + b * o[20]
        a, b = initial[13:15]
        h = initial[10]
        current = np.array(
            [
                h * (b * vx + a * vz),
                b * vz - a * vx,
                o[21],
                o[18],
                h * (b * (x - px) + a * (z - pz)),
                b * (z - pz) - a * (x - px),
            ],
            "f",
        )
        prev = self.last
        self.last = current
        if o[29] > 0.61 or o[18] > 0.47 or o[22] < 7.6:
            return False
        if not self.feedback:
            # The control run still checks for a lost or released puck and can abort.
            # It skips only the measured in-swing correction at this decision.
            return True
        rng = np.random.default_rng(83149)
        n = 164
        extra = np.repeat(self.plan[None, k:], n, axis=0)
        # Compare completing the intended strike, pulling through it, and releasing early.
        t = np.arange(12 - k, dtype="f")[None, :, None]
        spread = rng.normal(size=(n, 2, 3)) * [0.92, 6.74, 10.82]
        spread[: n // 2] *= 0.58
        spread[0] = 0.0
        delta = spread[:, 0:1] * np.maximum(0.0, 1.0 - 0.32 * t) + spread[:, 1:] * np.minimum(1.0, 0.32 * t)
        extra += delta
        extra[-24:] = self.prev + delta[-24:]
        extra[-1] = self.prev
        bank = np.repeat(self.plan[None], n, axis=0)
        bank[:, k:] = travel(self.prev, extra)

        def replicate(z):
            return np.broadcast_to(z, (n, len(z)))

        X = unwind.measured(
            replicate(initial),
            replicate(self.start_p),
            replicate(self.start_u),
            bank,
            self.start_spin,
            np.full(n, k),
            replicate(current),
            replicate(prev),
        )
        y = predict(self.residual, X)
        # Convert to the goal plane, independently for all four estimates.
        vr, vf, up, height, dx, dz = np.moveaxis(y, -1, 0)
        X = px + b * h * dx - a * dz
        Z = pz + a * h * dx + b * dz
        VX = b * h * vr - a * vf
        VZ = b * vf + a * h * vr
        time = np.clip((NET - Z) / np.maximum(1.0, VZ), -0.35, 2.0)
        aim = X + time * VX
        top = np.maximum(0.043, height + time * up - 4.905 * time * time)
        speed = np.hypot(VX, VZ)
        target = np.clip((speed - 9.0) / 6.0, 0.0, 1.0) * np.clip(VZ / 5.0, 0.0, 1.0)
        extra = np.maximum(0.0, abs(aim) - 0.69)
        depth = np.maximum(0.0, top - 1.22)
        wide = np.minimum(7.0, extra + 1.70 * depth)
        centered = np.exp(-0.5 * (extra / 0.78) ** 2 - 0.5 * (depth / 0.44) ** 2)
        placement = np.exp(-0.5 * ((abs(aim) - 1.11) / 0.46) ** 2)
        clean = target * (
            0.62 * centered + 0.19 * placement + 0.22 * np.clip((speed - 12.0) / 15.0, 0.0, 1.0)
        )
        quality = clean - 0.105 * wide
        q = quality.mean(0) - 0.32 * quality.std(0)
        q -= np.linalg.norm((bank[:, k] - bank[0, k]) / [3.0, 9.0, 15.0], axis=1) * 0.045
        q -= np.linalg.norm((bank[:, k + 1] - bank[0, k + 1]) / [3.0, 9.0, 15.0], axis=1) * 0.017
        j = int(q.argmax())
        if q[j] > q[0] + 0.074 and speed[:, j].mean() > 13.0:
            self.plan[k:] = bank[j, k:]
            self.events[-1].setdefault("live", []).append(
                [
                    int(k),
                    round(float(o[22]), 1),
                    round(float(aim[:, 0].mean()), 2),
                    round(float(aim[:, j].mean()), 2),
                ]
            )
        return True

    def recheck(self, o, command, k):
        # Re-estimate once the hand has moved or the puck's slide has changed.
        # Compare continuing the current stroke with nearby corrections.
        rng = np.random.default_rng(28831)
        n = 128
        strokes = np.repeat(self.plan[None, k:], n, axis=0)
        strokes = np.concatenate([strokes, np.repeat(strokes[:, -1:], k, axis=1)], axis=1)
        offsets = rng.normal(size=(n, 2, 3)) * [0.54, 2.6, 4.3]
        offsets[0] = 0.0
        offsets[1 : n // 2] *= 0.35
        s = np.clip(np.arange(12)[None, :, None] / 4.0, 0.0, 1.0)
        bank = travel(self.prev, strokes + offsets[:, 0:1] * (1.0 - s) + offsets[:, 1:] * s)
        q, pred = self.forecast(o, command, bank, velocity(o, self.heading))
        value = q[0].copy()
        value -= 0.012 * np.linalg.norm(offsets[:, 0], axis=1)
        j = int(np.argmax(value))
        if value[j] > value[0] + 0.110 and q[1, j] > 0.56:
            self.plan[k:] = bank[j, : 12 - k]
            self.events[-1].setdefault("updates", []).append(int(k))
        if q[1].max() < 0.13 and o[22] < 8.0 and o[29] > 0.5:
            return False
        return True

    def step(self, obs, roles):
        out = self.pupil.step(obs, roles)
        i = np.flatnonzero(roles)[0]
        o = obs[i]
        u = out[i]
        x, z = rink(o)
        dist = np.hypot(x, NET - z)
        gap = o[29]
        close = o[18] < 0.28 and gap < 0.77 and o[17] < 3.2 and not o[9]
        self.near = self.near + 1 if close else 0
        slip = o[19:21] - o[27:29]
        offset = o[15:17] - o[24:26]
        # Let the approach finish when the blade is still travelling rapidly towards the puck.
        radial = np.dot(offset, slip) / max(0.06, gap)
        catching = radial < -2.0 and o[22] < 11.5 and gap > 0.17
        active = (
            close
            and not catching
            and (gap < 0.305 or (self.near >= 3 and gap < 0.455 and o[22] < 6.0))
            and z < NET - 0.7
            and 2.5 < dist < 26.0
            and self.prev is not None
            and (self.near >= 2 or gap < 0.43)
        )
        self.idle = max(0, self.idle - 1)
        if self.plan is None and self.idle == 0 and active:
            result = self.consider(o, u)
            if result is not None:
                self.plan = result
                self.k = 0
        if self.plan is not None:
            k = self.k
            released = o[22] > 12.5 and gap > 0.72
            bail = o[9] or (k > 0 and (o[17] > 3.6 or o[18] > 0.61 or gap > 1.45))
            if self.instant:
                if k < 3 and (o[17] > 3.55 or gap > 1.6 or o[18] > 0.77):
                    self.plan = None
                    self.idle = 5
                else:
                    follow = (
                        self.plan[k]
                        if k < 5
                        else self.prev
                        if k == 5
                        else self.prev + np.clip(0.56 * (u[5:] - self.prev), [-1, -7, -15], [1, 7, 15])
                    )
                    u[5:] = bound(self.prev, follow, True)
                    self.k += 1
                    if self.k >= 9:
                        self.plan = None
                        self.idle = 7
                self.pupil.applied(u[5:8], self.prev)
                self.heading = o[13:15].copy()
                self.prev = u[5:].copy()
                self.n += 1
                return out
            if k in (2, 4, 6) and not released:
                initial, pred = self.position
                px, pz = rink(initial)
                a, b = initial[13:15]
                dx, dz = pred[unwind.AT.index(k), 4:]
                err = np.hypot(
                    x - (px + b * dx * initial[10] - a * dz), z - (pz + a * dx * initial[10] + b * dz)
                )
                if err > 0.55 and o[22] < 10.5 and gap > 0.66:
                    bail = True
            adjusted = self.finish(o, k) if 0 < k <= 6 and not released and not bail else False
            if (
                not adjusted
                and k in (1, 2, 3, 5)
                and not bail
                and not released
                and gap < 0.72
                and o[22] < 11.0
            ):
                bail = not self.recheck(o, u, k)
            if (bail and not released) or k >= 12 or (released and k >= 6):
                self.events[-1]["until"] = int(k)
                self.plan = None
                self.idle = 6
                self.near = 0
            else:
                u[5:] = bound(self.prev, self.plan[k], True)
                self.plan[k] = u[5:8]
                self.k += 1
        if self.prev is not None:
            # Smooth the transition out of the stroke as well as the entry.
            u[5:] = bound(self.prev, u[5:], self.plan is not None)
        self.pupil.applied(u[5:8], self.prev)
        self.heading = o[13:15].copy()
        self.prev = u[5:].copy()
        self.n += 1
        return out
