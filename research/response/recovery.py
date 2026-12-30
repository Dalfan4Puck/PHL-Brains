"""Respond to measured blade error and plan for a second contact."""

import numpy as np

from . import flight, rotating, want
from .hands import Guide


def velocity(o, heading):
    # Signed current body turn. Positive means the front is swinging to the right.
    actual = (0.03, 0.03, 0.04)[int(round(30 * o[0])) % 3]
    w = np.clip((heading[0] * o[14] - heading[1] * o[13]) / actual, -5.5, 5.5)
    return float(w)


def propose(o, prev, spin, n, rng):
    hand = o[10]
    h = np.array([hand, 1.0])
    x, z = o[15:17] * h
    vx, vz = (o[19:21] - o[3:5]) * h
    v = spin * hand
    # Predict the path before any new deflection. Add candidate offsets on the
    # far and near side, and both inside and outside the puck's current radius.
    dt = np.linspace(1 / 30.0, 0.2, 6)[None, :]
    intent = rng.uniform(0.34, 1.28, (n, 1))
    t = np.clip((dt + 0.043) * intent, 0.03, 0.22)
    angle = np.clip(v * t, -0.83, 0.83)
    a = np.cos(angle)
    b = np.sin(angle)
    X = (x + vx * t) * a - (z + vz * t) * b + 0.50
    Z = (z + vz * t) * a + (x + vx * t) * b - 0.30
    R = np.hypot(X, Z)
    direction = np.arctan2(X, Z)
    start = rng.choice([-1.0, 1.0], (n, 1)) * rng.uniform(0.10, 0.53, (n, 1))
    end = rng.uniform(-0.33, 0.33, (n, 1))
    lean = rng.uniform(-0.86, 0.51, (n, 1))
    swing = rng.uniform(-0.21, 0.27, (n, 1))
    phase = np.minimum(1.0, dt * rng.uniform(4.0, 10.0, (n, 1)))
    width = start + phase * phase * (end - start)
    reach = R + (1 - phase**2) * lean + phase**2 * swing
    arc = direction + np.arctan2(width, np.maximum(0.5, R))
    # Only a fraction of the candidates may lift briefly clear of the ice.
    extend = rng.random((n, 1)) < 0.15
    arm = np.where(extend & (dt < 0.098), 2.25, 2.064)
    yaw = np.degrees(arc) * hand
    pitch = np.degrees(np.arccos(np.clip(reach, 0.855, arm) / 2.48))
    rail = rng.integers(-4, 5, (n, 1))
    roll = rail + np.zeros_like(yaw)
    target = np.stack([roll, pitch, yaw], 2)
    gains = rng.uniform(0.34, 0.99, (n, 1))
    result = []
    p = prev
    for j in range(6):
        d = target[:, j] - p
        d[:, 1:] *= gains
        d[:, 0] = np.rint(d[:, 0])
        p = np.clip(
            p + np.clip(d, [-1, -10.5, -16.8], [1, 10.5, 16.8]), [-4.0, -12.0, -92.5], [4.0, 70.0, 92.5]
        )
        result.append(p)
    return np.stack(result, axis=1).astype("f")


def real_alignment(o, aim):
    # The arm lags and can be knocked aside. Estimate tracking error using
    # measured blade height and angle. Do not assume the last order arrived.
    h = o[10]
    local = o[24:26] + [0.50 * h, -0.30]
    yaw = np.rad2deg(np.arctan2(*local))
    pitch = np.rad2deg(np.arccos(np.clip(np.hypot(*local) / 2.49, 0.34, 1.0)))
    diff = aim[2] - yaw
    aim[2] += np.clip(0.20 * diff, -5.0, 5.0) * np.clip(abs(diff) / 16.0, 0.0, 1.0)
    if o[26] > 0.155 and aim[1] > 32.0:
        aim[1] += np.clip(0.18 * (aim[1] - pitch), 0.0, 4.5)
    return aim


def hooks(o, prev, spin, n, rng):
    h = o[10]
    xy = np.array([h, 1.0])
    x, z = o[15:17] * xy
    vx, vz = (o[19:21] - o[3:5]) * xy
    t = np.array([0.035, 0.067, 0.10, 0.134, 0.169, 0.2])[None, :]
    tau = (t + 0.023) * rng.uniform(0.65, 1.1, (n, 1))
    a = spin * h * tau
    ca = np.cos(a)
    sa = np.sin(a)
    px = ca * (x + tau * vx) - sa * (z + tau * vz) + 0.5
    pz = sa * (x + tau * vx) + ca * (z + tau * vz) - 0.30
    yaw = np.arctan2(px, pz)
    radius = np.hypot(px, pz)
    w = (o[24] * h - x) * (z - 0.30) - (o[25] - z) * (x + 0.50)
    # Try changing faces by going around the near edge or reaching over.
    sign = np.where(rng.random((n, 1)) < 0.72, -np.sign(w), np.sign(w))
    tau = np.clip((t - 0.021) / rng.uniform(0.052, 0.126, (n, 1)), 0, 1)
    phase = tau * tau * (3.0 - 2.0 * tau)
    rest = sign * rng.uniform(0.19, 0.50, (n, 1))
    swing = sign * rng.uniform(-0.55, 0.15, (n, 1))
    side = phase * rest + np.clip((t - 0.138) / 0.062, 0.0, 1.0) * swing
    yaw = h * np.degrees(yaw + np.arctan2(side, radius))
    curl = np.sin(np.pi * np.minimum(1.0, t / rng.uniform(0.112, 0.214, (n, 1))))
    reach = radius + curl * rng.uniform(-0.87, -0.31, (n, 1))
    pitch = np.degrees(np.arccos(np.clip(reach / 2.49, 0.35, 0.824)))
    up = rng.random((n, 1)) < 0.19
    pitch = np.where(up, 35.0 - curl * rng.uniform(6.0, 17.0, (n, 1)), pitch)
    target = np.stack([np.broadcast_to(rng.integers(-4, 5, (n, 1)), pitch.shape), pitch, yaw], 2)
    arm = prev
    out = []
    for j in range(6):
        arm = np.clip(
            arm + np.clip(target[:, j] - arm, [-1, -9.5, -16.7], [1, 9.5, 16.7]),
            [-4.0, -12.0, -92.5],
            [4.0, 70.0, 92.5],
        )
        out.append(arm)
    return np.stack(out, axis=1).astype("f")


def evaluate(y, x0, d, o):
    (
        hit,
        fore,
        back,
        held,
        late,
        early,
        x1,
        z1,
        x,
        z,
        vx,
        vz,
        high,
        gap,
        bx,
        bz,
        bh,
        rx,
        rz,
        spin,
        bmax,
        mid,
    ) = np.moveaxis(y, -1, 0)
    # Keep some room on both sides for a subsequent change of direction.
    t = 0.16
    fx = x + t * rx
    fz = z + t * rz
    r = np.hypot(x + 0.50, z - 0.30)
    fr = np.hypot(fx + 0.5, fz - 0.30)
    speed = np.hypot(rx, rz)
    outrun = np.maximum(fr - 2.25, 0.0) + np.maximum(0.74 - fz, 0.0) + np.maximum(abs(fx + 0.20) - 1.56, 0.0)
    outer = np.maximum(r - 2.17, 0.0) + np.maximum(0.78 - z, 0.0) + np.maximum(abs(x + 0.20) - 1.55, 0.0)
    # Where the blade will be relative to the next contact. A slowing
    # puck need not change sides just because one of the samples can.
    front = ((bx - x) * rx + (bz - z) * rz) / np.maximum(1.20, speed)
    shelter = np.tanh(3.6 * front) * np.exp(-1.7 * gap**2 - 10.0 * bh**2) * np.clip(speed / 3.0, 0.0, 1.0)
    area = np.hypot(fx + 0.19, fz - 1.74)
    travel = np.hypot(x - (x0[0] + d[0] * 0.2), z - (x0[1] + d[1] * 0.2))
    pace = np.hypot(rx - d[0], rz - d[1])
    pressure = 0.0
    if 0.1 < o[82] < 4.6:
        blade = (o[86:88] + 0.13 * (o[84:86] - o[3:5])) * [o[10], 1.0]
        danger = np.hypot(x - blade[0], z - blade[1])
        pressure = 0.43 * np.exp(-2.0 * danger**2)
    value = 1.23 * late + 0.59 * held + 0.23 * hit + 0.13 * early + 0.12 * mid + 0.10 * (fore + back)
    value -= (
        0.37 * np.maximum(0, gap - 0.36) + 1.5 * np.maximum(0, high - 0.14) + 0.65 * np.maximum(0, bh - 0.14)
    )
    value += 0.31 * shelter
    value -= 0.51 * outer + 0.79 * outrun + 0.43 * area + 0.13 * speed + 0.025 * np.hypot(vx, vz)
    value -= (0.78 - 0.31 * 0.55) * travel + 0.066 * pace + pressure
    return value.mean(0) - 0.64 * value.std(0)


class Gather(Guide):
    def __init__(self, base, folder):
        self.base = base
        self.policy = flight.load(folder / "grip2.npz")
        self.human = want.load(folder / "desired1.npz")
        self.clear()

    def align(self, o, aim):
        return real_alignment(o, aim) if self.firm < 2 else aim

    def adjust(self, o, u):
        rng = np.random.default_rng(80273)
        p = self.prev.copy()
        h = o[10]
        spin = velocity(o, self.heading)
        current = o[15:17] * [h, 1.0]
        if (
            self.goal is None
            or self.watch <= 0
            or np.linalg.norm(current - self.goal) < 0.20
            or self.firm == 2
        ):
            self.goal = want.choose(self.human, o, self.heading)
            self.watch = 8
        self.watch -= 1
        desired = (self.goal - current) / max(0.18, (self.watch + 1.0) / 30.0)
        desired = desired * min(1.0, 4.65 / max(0.01, np.linalg.norm(desired)))
        direct = u[5:8].copy()
        n = 192
        bank = propose(o, p, spin, n, rng)
        bank[:56] = hooks(o, p, spin, 56, rng)
        bank[-1] = direct
        bank[-2] = p
        bank[-3] = p + np.arange(1, 7)[:, None] * np.clip(self.rate, [-1, -6, -8], [1, 6, 8])
        if self.pending is not None:
            bank[-4] = self.pending[[1, 2, 3, 4, 5, 5]]
        bank = np.clip(bank, np.array([-4.0, -12.0, -92.5], "f"), np.array([4.0, 70.0, 92.5], "f"))
        bank[:, 0] = np.clip(bank[:, 0], p - [1, 9.5, 17.0], p + [1, 9.5, 17.0])

        def full(v):
            return np.broadcast_to(v, (n, len(v)))

        y = rotating.predict(self.policy, rotating.features(full(o), full(p), full(u[:5]), bank, spin))
        score = evaluate(y, current, desired, o)
        a = bank[:, 0] - p
        jerk = np.linalg.norm((a - self.rate) / [1.8, 7.0, 12.0], axis=1)
        diff = np.linalg.norm((bank[:, 0] - direct) / [2.0, 7.0, 11.0], axis=1)
        score -= 0.086 * jerk + 0.043 * diff
        score[-1] += 0.030
        if self.pending is not None:
            score[-4] += 0.092
        best = int(np.argmax(score))
        self.pending = bank[best].copy()
        u[5:8] = self.pending[0]
