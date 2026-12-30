"""Test a skating action against the visible trajectory of the puck, net and skaters."""

import numpy as np

from examples.flow import forecast
from examples.flow.course import space, surface
from research.teamplay.traffic import skating


def puck_path(o, t):
    """In the current skater's frame. Decay on the ice and rebound at the round end boards."""
    dt = -np.expm1(-0.30 * t) / 0.30 if o[18] < 0.2 else t
    x = o[15] + o[19] * dt
    z = o[16] + o[20] * dt
    # Convert to rink coordinates for the boards. The same transform works at either end.
    a, b = o[13], o[14]
    X = o[11] + b * x - a * z
    Z = o[12] + a * x + b * z
    depth = np.maximum(0, 0.13 - surface(X, Z))
    dx = X - np.clip(X, -9.0, 9.0)
    dz = Z - np.clip(Z, -33.0, 33.0)
    # CTU returns ~19% of the normal speed. Remove the overshoot then reflect its measured fraction.
    corr = 1.19 * depth / np.maximum(0.1, np.hypot(dx, dz))
    return x - corr * (b * dx + a * dz), z - corr * (-a * dx + b * dz)


def project(o, heading, previous, options):
    """Feed each possible key combination through the learned skating model."""
    phase = int(round(o[0] * 30)) % 3
    step = (0.03, 0.03, 0.04)[phase]
    spin = np.clip((heading[0] * o[14] - heading[1] * o[13]) / step, -5.5, 5.5)
    n = len(options)
    q = np.broadcast_to(np.array([o[3], o[4], spin, o[5], *previous[:2], *o[6:9]], "f"), (n, 9))
    # Compare continuing the turn with coming out of it in a glide.
    keys = np.repeat(options, 2, axis=0)
    u = keys.copy()
    q = np.repeat(q, 2, axis=0)
    x, z, angle = np.zeros((3, 2 * n), "f")
    points = []
    t = 0.0
    for i in range(4):
        if i == 1:
            u[1::2] = [0, 1, 0, 0, 0]
        if i == 2:
            u[::2, 4] = 0
        f = (phase + i) % 3
        q, d, turn = forecast.update(
            skating(), q, np.full(2 * n, f), np.broadcast_to(u[:, None], (2 * n, 4, 5))
        )
        c, s = np.cos(angle), np.sin(angle)
        x = x + c * d[:, 0] + s * d[:, 1]
        z = z + c * d[:, 1] - s * d[:, 0]
        angle = angle + turn
        t += 0.14 if f == 1 else 0.13
        points.append(np.column_stack([np.full(2 * n, t), x, z, np.sin(angle), np.cos(angle), q[:, :3]]))
    return np.asarray(points)


indices = np.arange(72)
keys = np.stack(
    [indices // 24 - 1, indices // 8 % 3 - 1, indices // 4 % 2, indices // 2 % 2, indices % 2], axis=1
).astype("f")


def hazards(o, x, z, t):
    # Signed clearance in arena coordinates. Body locations are measured, never ghost contacts.
    a, b = o[13:15]
    X = o[11] + b * x - a * z
    Z = o[12] + a * x + b * z
    net = space(X, Z)
    wall = surface(X, Z)
    cost = 5.0 * np.maximum(0.86 - net, 0.0) + 3.0 * np.maximum(0.67 - wall, 0.0)
    for j in [128, 140]:
        if o[j + 2] >= 10.0:
            continue
        dist = np.hypot(o[j] + o[j + 4] * (t + 0.1) - x, o[j + 1] + o[j + 5] * (t + 0.1) - z)
        cost += 2.7 * np.maximum(1.48 - dist, 0.0)
    return cost


class Cover:
    def __init__(self, who):
        self.who = who
        self.last = None
        self.count = 0

    def reset(self):
        self.who.reset()
        self.count = 0
        self.last = None

    def relevant(self, o):
        return not o[9] and min(o[32], o[35], o[36] + 2.8, o[130] + 1.0, o[142] + 1.0) <= 8.8

    def step(self, obs, roles):
        if np.count_nonzero(roles) != 1:
            raise ValueError("This version controls one skater")
        actor = self.who
        result = []
        hook = actor.brain.pick[0].register_forward_hook(
            lambda layer, x, y: result.append(y[0].detach().cpu().numpy())
        )
        try:
            out = self.who.step(obs, roles)
        finally:
            hook.remove()
        if self.last is not None:
            for i in np.flatnonzero(roles):
                o = obs[i]
                if not self.relevant(o):
                    continue
                self.choose(o, self.heading[i], self.last[i], out[i], result[0][i])
        self.heading = obs[:, 13:15].copy()
        self.last = out.copy()
        return out

    def choose(self, o, heading, old, u, logits):
        k = int(np.flatnonzero((keys == u[:5]).all(1))[0])
        paths = project(o, heading, old, keys)
        t, x, z, s, c, r, f, w = paths.transpose(2, 0, 1)
        obstruction = hazards(o, x, z, t)
        costs = obstruction.max(0) + 0.55 * obstruction.mean(0)
        if costs[2 * k] < 0.10:
            return
        # If driven into the obstacle, prefer a safe route that still reaches the puck.
        a, b = puck_path(o, t)
        dx, dz = a - x, b - z
        gap = np.hypot(dx, dz)
        front = dx * s + dz * c
        aim = front / np.maximum(1.0, gap)
        bearing = 0.68 * aim[-1] + 0.26 * aim[1]
        progress = (o[17] - gap[-1]).clip(-7.0, 7.0) * 0.37
        reach = np.exp(
            -0.5 * ((np.hypot(c * dx - s * dz + 0.50 * o[10], front - 0.30) - 1.52) / 0.7) ** 2
        ) * np.clip(front + 0.3, 0, 1)
        movement = 0.11 * np.hypot(f[-1], r[-1]) - 0.07 * abs(w[-1])
        value = progress + bearing + 0.87 * reach.mean(0) + movement - 1.82 * costs
        prior = (logits - logits.max()).clip(-12, 0)
        merit = value.reshape(-1, 2).max(1) + 0.104 * prior
        merit[k] += 0.24
        merit -= np.abs(keys - old[:5]) @ np.array([0.093, 0.066, 0.04, 0.045, 0.041])
        pick = int(merit.argmax())
        if pick != k:
            self.count += 1
            u[:5] = keys[pick]
