"""Look for a skating line with a high predicted chance of taking the puck with pace."""

import numpy as np

from examples.flow.course import space, surface
from phl_brains.ctu.geometry import NET

from .course import Cover, hazards, keys, project
from .flight import load, predict


def features(x, z, vx, vz, r, f, w, y, up):
    dvx = vx - r
    dvz = vz - f
    rvx = dvx - z * w
    rvz = dvz + x * w
    speed = np.hypot(r, f)
    speed2 = np.hypot(vx, vz)
    out = [
        x,
        z,
        y,
        up,
        vx,
        vz,
        speed2,
        r,
        f,
        speed,
        w,
        dvx,
        dvz,
        rvx,
        rvz,
        np.abs(w),
        np.hypot(dvx, dvz),
        np.hypot(rvx, rvz),
    ]
    for dt in (-0.062, 0.0, 0.075, 0.16, 0.30):
        a = dt * w
        ca, sa = np.cos(a), np.sin(a)
        X = ca * (x + dt * dvx) - sa * (z + dt * dvz)
        Z = sa * (x + dt * dvx) + ca * (z + dt * dvz)
        d = np.hypot(X + 0.5, Z - 0.30).clip(0.05)
        h = np.maximum(0.074, y + up * dt - 4.905 * dt * dt)
        out += [
            X,
            Z,
            d,
            np.hypot(X + 0.24, Z - 1.78),
            np.maximum(0.0, d - 2.10),
            np.maximum(0.0, 1.07 - d),
            np.maximum(0.0, 0.95 - Z),
            (X + 0.5) / d,
            (Z - 0.30) / d,
            np.exp(-2.1 * (d - 1.61) ** 2 - 1.7 * np.minimum(Z - 0.6, 0.0) ** 2),
            h,
        ]
    return np.stack(out, -1).astype("f")


def probability(d, x):
    v = predict(d, x)
    return 1 / (1 + np.exp(-v.clip(-15.0, 15.0)))


def disk(o, t):
    # A free puck slows, will drop, or banks off a rounded board. No assumption that a stick has attached.
    rise = o[21]
    air = np.clip((rise + np.sqrt(max(0.0, rise * rise + 19.62 * (o[18] - 0.074)))) / 9.81, 0.0, 0.75)
    low = np.maximum(0, t - air)
    dt = np.minimum(t, air) - np.expm1(-0.30 * low) / 0.30
    mag = np.exp(-0.30 * low)
    x = o[15] + o[19] * dt
    z = o[16] + o[20] * dt
    high = o[18] + t * rise - 4.905 * t * t
    up = np.where(high > 0.074, rise - 9.81 * t, 0.0)
    high = np.maximum(0.074, high)
    a, b = o[13:15]
    X = o[11] + b * x - a * z
    Z = o[12] + a * x + b * z
    depth = np.maximum(0, 0.13 - surface(X, Z))
    nx = X - np.clip(X, -9.0, 9.0)
    nz = Z - np.clip(Z, -33.0, 33.0)
    rad = np.hypot(nx, nz).clip(0.1)
    sx = (b * nx + a * nz) / rad
    sz = (-a * nx + b * nz) / rad
    v = 1.19 * np.where(depth > 0, np.maximum(0.0, sx * o[19] + sz * o[20]), 0.0)
    return (
        x - 1.19 * depth * sx,
        z - 1.19 * depth * sz,
        (o[19] - v * sx) * mag,
        (o[20] - v * sz) * mag,
        high,
        up,
    )


class Edge(Cover):
    def __init__(self, who, folder):
        super().__init__(who)
        self.model = load(folder / "reachability1.npz")

    def relevant(self, o):
        return not o[9]

    def horizon(self, o):
        return 7.3

    def approach(self, o, carrier, merit, risk, path, flight):
        return merit - risk

    def refine(self, o, heading, old, carrier, merit):
        """Optional learned adjustment before the final choice. Default preserves Edge."""
        return

    def choose(self, o, heading, old, u, logits):
        grab = not o[9] and o[17] < self.horizon(o) and o[18] < 1.58
        carrier = o[40] and o[29] < 0.69 and o[18] < 0.21
        if not grab:
            if min(o[32], o[35], o[36] + 2.8, o[130] + 1.0, o[142] + 1.0) < 8.8:
                return Cover.choose(self, o, heading, old, u, logits)
            return
        h = o[10]
        k = int(np.flatnonzero((keys == u[:5]).all(1))[0])
        t, x, z, s, c, r, f, w = project(o, heading, old, keys).transpose(2, 0, 1)
        px, pz, pvr, pvf, high, up = disk(o, t)
        dx, dz = px - x, pz - z
        right, ahead = c * dx - s * dz, s * dx + c * dz
        speed, forward = c * pvr - s * pvf, s * pvr + c * pvf
        points = features(right * h, ahead, speed * h, forward, r * h, f, w * h, high, up)
        response = probability(self.model, points.reshape(-1, points.shape[-1]))
        y = response.reshape((len(response), *t.shape, 6))
        near, contact, carry, moving, again, drive = np.moveaxis(y, -1, 0)
        meet = 0.62 * near + 1.25 * contact + 1.26 * carry + 2.00 * moving + 0.35 * again
        estimate = meet.mean(0) - 0.43 * meet.std(0)
        # After a catch the next impulse changes the puck's free flight.
        # Prefer an entry angle that leaves a catchable path for several consecutive decisions.
        if carrier:
            score = (estimate * np.array([[0.63], [0.30], [0.06], [0.01]])).sum(0)
        else:
            score = 0.61 * (estimate * np.array([[1.0], [0.99], [0.97], [0.84]])).max(
                0
            ) + 0.39 * estimate.mean(0)
            gap = np.hypot(right + 0.25 * h, ahead - 1.78)
            score -= 0.18 * np.minimum(4.0, gap.min(0)) + 0.22 * np.minimum(4.0, gap[-1])
        a, b = o[13:15]
        X = o[11] + b * x - a * z
        Z = o[12] + a * x + b * z
        loss = hazards(o, x, z, t)
        # Do not step through the opponent to get to the puck.
        for j in [44, 56, 68, 80, 92, 104, 116]:
            if o[j + 2] > 9.5 or o[j + 2] < 0.025 or o[j + 10]:
                continue
            ex = o[j] + (t + 0.10) * o[j + 4] - x
            ez = o[j + 1] + (t + 0.10) * o[j + 5] - z
            dist = np.hypot(ex, ez)
            loss += np.maximum(1.10 - dist, 0.0) * (2.5 if j < 80 else 1.42)
            if j >= 80 and carrier:
                bx = ex + o[j + 6] - o[j]
                bz = ez + o[j + 7] - o[j + 1]
                blade = np.hypot(bx - 1.76 * s + 0.19 * h * c, bz - 1.76 * c - 0.19 * h * s)
                loss += 0.64 * np.exp(-1.1 * blade**2)
        X1 = X[-1] + 0.22 * (r[-1] * (b * c[-1] + a * s[-1]) + f[-1] * (b * s[-1] - a * c[-1]))
        Z1 = Z[-1] + 0.22 * (r[-1] * (a * c[-1] - b * s[-1]) + f[-1] * (a * s[-1] + b * c[-1]))
        risk = (
            1.26 * loss.max(0)
            + 0.62 * loss.mean(0)
            + 1.03 * np.maximum(0.86 - np.minimum(surface(X1, Z1), space(X1, Z1)), 0.0)
        )
        toward = (o[30] * s + o[31] * c) / max(0.8, o[32])
        gain = o[32] - np.hypot(X, NET - Z)
        momentum = np.minimum(7.0, np.maximum(f[-1], 0.0))
        aim = 0.71 * toward[-1] + 0.47 * toward[1] + 0.23 * gain[-1] + 0.063 * momentum

        if carrier:
            score *= 0.73
            score += aim * 0.83
        else:
            score += 0.19 * aim + 0.04 * momentum
        score = self.approach(
            o, carrier, score, risk + 0.043 * abs(w[-1]), (t, x, z, s, c, r, f, w), (px, pz, pvr, pvf)
        )
        prior = (logits - logits.max()).clip(-10, 0)
        merit = score.reshape(-1, 2).max(1) + (0.14 if carrier else 0.11) * prior
        merit -= np.abs(keys - old[:5]) @ np.array([0.079, 0.061, 0.044, 0.061, 0.069])
        merit[k] += 0.23 if carrier else 0.13
        self.refine(o, heading, old, carrier, merit)
        pick = int(merit.argmax())
        if pick != k:
            self.count += 1
            u[:5] = keys[pick]
