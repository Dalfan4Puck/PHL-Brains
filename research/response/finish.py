"""A shooting decision learned from local CTU shots with no preset angle sequence."""

import numpy as np

from examples.craft.forward import bound
from phl_brains.ctu.geometry import NET

from .flight import draw, features, load, predict, sample_actions


class Release:
    def __init__(self, pupil, folder):
        self.pupil = pupil
        self.nets = load(folder / "movement1.npz")
        self.clear()

    def clear(self):
        self.prev = self.heading = None
        self.hold = 0
        self.plan = None
        self.k = self.n = self.idle = 0
        self.events = []
        self.scenes = []

    def reset(self):
        self.pupil.reset()
        self.clear()

    def step(self, obs, roles):
        out = self.pupil.step(obs, roles)
        i = np.flatnonzero(roles)[0]
        now = out[i]
        o = obs[i]
        self.hold = self.hold + 1 if o[40] and o[29] < 0.74 else 0
        if self.idle:
            self.idle -= 1
        if o[9]:
            self.plan = None
        if (
            (self.hold >= 1 or (o[29] < 0.49 and o[18] < 0.19))
            and self.prev is not None
            and not self.idle
            and self.plan is None
            and not o[9]
        ):
            choice = self.probe(o, now)
            if choice is not None:
                self.plan = choice
                self.k = 0
        if self.plan is not None:
            k = self.k
            # Abort if possession has already been lost before the strike.
            if k < 3 and (o[17] > 3.55 or o[29] > 1.6 or o[18] > 0.77):
                self.events[-1]["cancel"] = k
                self.plan = None
                self.idle = 5
            else:
                if k < 5:
                    target = self.plan[k]
                elif k == 5:
                    target = self.prev
                else:
                    target = self.prev + np.clip(0.56 * (now[5:] - self.prev), [-1, -7, -15], [1, 7, 15])
                now[5:] = bound(self.prev, target, True)
                self.k += 1
                if self.k >= 9:
                    self.plan = None
                    self.idle = 7
        # Feed the executed command back to the wrist, including its remaining momentum.
        self.pupil.applied(now[5:8], self.prev)
        self.heading = o[13:15].copy()
        self.prev = now[5:].copy()
        self.n += 1
        return out


def beam(o, y, bank):
    # Resolve the forecast in the direction from the puck to the mouth.
    # A shot from the side does not need a large velocity along the rink.
    vr, vf, up, height, dx, dz = np.moveaxis(y, -1, 0)
    h = o[10]
    vr, dx = h * vr, h * dx
    a, b = o[13:15]
    x = o[11] + b * (o[15] + dx) - a * (o[16] + dz)
    z = o[12] + b * (o[16] + dz) + a * (o[15] + dx)
    vx = b * vr - a * vf
    vz = b * vf + a * vr
    length = np.maximum(0.01, np.hypot(x, NET - z))
    side = -x / length
    face = (NET - z) / length
    toward = vx * side + vz * face
    skew = vx * face - vz * side
    miss = length * skew / np.maximum(toward, 4.0)
    dt = length / np.maximum(toward, 4.0)
    high = np.maximum(0.04, height + up * dt - 4.905 * dt**2)
    gate = (
        np.clip((toward - 7.0) / 6.0, 0, 1) * np.clip(vz / 2.0, 0, 1) * np.clip((NET + 0.15 - z) / 0.45, 0, 1)
    )
    width = np.maximum(0.18, 1.32 * face)
    accuracy = np.exp(
        -0.5
        * (
            (np.maximum(abs(miss) - 0.72 * width, 0) / (0.35 + 0.025 * length)) ** 2
            + (np.maximum(high - 1.27, 0) / 0.35) ** 2
        )
    )
    # A direct save against the centre is worth less than an open part of the same net.
    left = o[11] + b * o[128] - a * o[129]
    zkeeper = o[12] + b * o[129] + a * o[128]
    dtg = (zkeeper - z) / np.maximum(1.0, vz)
    across = x + vx * dtg
    clear = np.where(
        (dtg > 0) & (dtg < dt + 0.24) & (o[130] < 25),
        np.clip((abs(across - left) - 0.18) / 0.72 + 0.42 * np.clip(high / 0.95, 0, 1), 0, 1),
        0.55,
    )
    power = np.clip((toward - 11.0) / 12.0, 0.0, 1.0)
    value = gate * accuracy * (0.55 + 0.35 * power + 0.10 * clear)
    mean = value.mean(0)
    spread = value.std(0)
    good = mean - 0.23 * spread
    fast = toward.mean(0) - 0.22 * toward.std(0)
    off = np.clip(abs(miss) - width, 0, 6.0).mean(0)
    cost = np.maximum(0, 13.3 - fast)
    score = (
        good + 0.15 * power.mean(0) - 0.12 * cost - 0.058 * off - 0.01 * np.maximum(0.0, high.mean(0) - 1.0)
    )
    score -= 0.004 * (np.abs(np.diff(bank[:, :, 2], axis=1)).sum(1) - np.abs(bank[:, -1, 2] - bank[:, 0, 2]))
    return np.asarray([score, good, fast, miss.mean(0), high.mean(0), off, clear.mean(0)])


class Finish(Release):
    def estimate(self, o, now, bank):
        def full(v):
            return np.broadcast_to(v, (len(bank), len(v)))

        data = features(full(o), full(self.prev), full(now[:5]), bank)
        y = predict(self.nets, data)
        return beam(o, y, bank)

    def score(self, o, now):
        rng = np.random.default_rng(12971)
        bank = np.concatenate([draw(self.prev, 416), sample_actions(self.prev, 480, rng)])
        bank = np.clip(bank, np.array([-4.0, -12.0, -92.5], "f"), np.array([4.0, 70.0, 92.5], "f"))
        values = self.estimate(o, now, bank)
        indices = np.argsort(values[0])[-12:]
        if values[2, indices[-1]] > 10.0 and values[1, indices[-1]] > 0.12:
            # Refine the aim locally. A strike is computed from scratch at each opening.
            local = np.repeat(bank[indices], 26, axis=0)
            d = np.diff(local, axis=1, prepend=np.broadcast_to(self.prev, (len(local), 1, 3)))
            q = rng.normal(size=d.shape) * [0.45, 1.79, 3.13]
            d += q
            d[:, :, 0] = np.rint(d[:, :, 0])
            d = np.clip(d, [-1.0, -13.8, -26.9], [1.0, 13.8, 26.9])
            s = self.prev
            for k in range(3):
                s = np.clip(s + d[:, k], [-4.0, -12.0, -92.5], [4.0, 70.0, 92.5])
                local[:, k] = s
            values = np.concatenate((values, self.estimate(o, now, local)), axis=1)
            bank = np.concatenate((bank, local))
        j = int(values[0].argmax())
        return bank[j], list(map(float, values[:, j]))

    def probe(self, o, now):
        # Use puck distance and position. Some useful chances arrive across the body.
        a, b = o[13:15]
        px = o[11] + b * o[15] - a * o[16]
        pz = o[12] + a * o[15] + b * o[16]
        dist = np.hypot(px, NET - pz)
        if not (2.2 < dist < 25.0 and pz < NET - 0.65 and o[18] < 0.28 and o[29] < 0.73):
            return None
        act, v = self.score(o, now)
        score, value, power, x, y, off, clear = v
        self.scenes.append(
            [
                self.n,
                round(float(dist), 2),
                round(value, 3),
                round(power, 2),
                round(x, 2),
                round(y, 2),
                round(off, 2),
            ]
        )
        if value < 0.185 or power < 12.9 or off > 2.25 or y > 1.54:
            return None
        self.events.append(
            dict(
                frame=self.n,
                range=float(dist),
                aim=value,
                velocity=power,
                skew=x,
                height=y,
                gap=float(o[29]),
                yaw=float(self.prev[2]),
            )
        )
        return np.concatenate((act, np.repeat(act[-1:], 2, axis=0)))
