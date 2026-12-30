"""Early blade placement using a projected intercept, followed by learned contact control."""

import numpy as np

from . import flight, grip, want


def approach(o, heading, last):
    # Estimate puck position in the skater's local frame at the end of an arm response.
    h = o[10]
    delta = o[19:21] - o[3:5]
    x, z = o[15:17]
    spin = 0.0 if heading is None else np.clip((heading[0] * o[14] - heading[1] * o[13]) * 30.0, -5.0, 5.0)
    eta = np.clip(-np.dot(delta, o[15:17] - o[24:26]) / max(0.1, float(delta @ delta)), 0.0, 0.23)
    future = o[15:17] + eta * delta
    # Horizontal reach from measurements of 11,520 next-tick blade poses.
    ahead = 0.079
    xx = x + (delta[0] - spin * z) * ahead
    zz = z + (delta[1] + spin * x) * ahead
    yaw = np.degrees(np.arctan2(xx + 0.50 * h, zz - 0.30))
    reach = np.hypot(xx + 0.50 * h, zz - 0.30)
    pitch = np.degrees(np.arccos(np.clip(reach / 2.48, 0.342, 0.806)))
    arm = np.array([0.0, pitch, np.clip(yaw, -92.0, 92.0)], "f")
    if last is not None:
        arm[0] = last[0]
    room = min(o[17], np.linalg.norm(future))
    weight = np.clip((4.7 - room) / 1.85, 0.0, 1.0) * np.clip((1.1 - o[18]) / 0.68, 0.0, 1.0)
    if max(zz, z) < 0.16:
        weight *= 0.3
    return arm, weight


def curves(prev, n, rng):
    rate = rng.normal(size=(n, 3)) * np.array([0.7, 3.35, 6.1])
    trend = rng.normal(size=(n, 3)) * np.array([0.47, 2.45, 4.7])
    spread = rng.uniform(0.25, 1.62, (n, 1))
    v = np.broadcast_to(prev, (n, 3)).copy()
    out = []
    for k in range(6):
        d = (0.93 - k * 0.16) * rate + min(0.95, k * 0.38) * trend
        d = np.clip(d * spread, [-1, -9.0, -17.0], [1, 9.0, 17.0])
        d[:, 0] = np.rint(d[:, 0])
        v = np.clip(v + d, [-4.0, -17.0, -92.5], [4.0, 75.0, 92.5])
        out.append(v)
    return np.stack(out, axis=1).astype("f")


class Guide:
    def __init__(self, base, folder):
        self.base = base
        self.policy = flight.load(folder / "grip1.npz")
        self.human = want.load(folder / "desired1.npz")
        self.clear()

    def clear(self):
        self.prev = None
        self.rate = np.zeros(3, "f")
        self.heading = None
        self.goal = None
        self.watch = 0
        self.pending = None
        self.firm = 0

    def reset(self):
        self.base.reset()
        self.clear()

    def applied(self, cmd, previous):
        # Sync the hidden wrist state when the shot selector changed the command.
        if previous is not None and not np.array_equal(self.prev, cmd):
            self.prev = cmd.copy()
            self.rate = cmd - previous
            self.pending = self.goal = None
            self.watch = 0

    def align(self, o, aim):
        return aim

    def step(self, obs, roles):
        out = self.base.step(obs, roles)
        i = int(np.flatnonzero(roles)[0])
        o = obs[i]
        u = out[i]
        see = not o[9] and o[18] < 0.30
        ready = see and o[29] < 0.96 and o[17] < 3.13
        self.firm = self.firm + 1 if ready else 0
        aim, reach = approach(o, self.heading, self.prev)
        if not ready:
            self.pending = None
            self.watch = max(0, self.watch - 2)
            if not self.watch:
                self.goal = None
        if self.prev is None:
            self.prev = approach(np.r_[o[:15], o[24:26], o[17:19], o[3:5], o[21:]], None, None)[0]
        u[5:] = u[5:] * (1 - reach) + self.align(o, aim) * reach
        if ready and self.firm >= 2:
            self.adjust(o, u)
        delta = u[5:] - self.prev
        limits = np.array([1.0, 2.0 + 7.5 * reach, 4.0 + 13.0 * reach])
        if reach < 0.14:
            delta[0] = 0.0
        u[5:] = np.clip(self.prev + np.clip(delta, -limits, limits), [-4, -12, -92.5], [4, 70, 92.5])
        u[5] = np.rint(u[5])
        self.rate = u[5:] - self.prev
        self.heading = o[13:15].copy()
        self.prev = u[5:].copy()

        return out

    def adjust(self, o, u):
        # Rank small changes around a projected catch, plus wider continuous strokes.
        rng = np.random.default_rng(80273)
        n = 160
        p = self.prev.copy()
        h = o[10]
        t = np.arange(1, 7, dtype="f") / 30.0
        current = o[15:17] * [h, 1.0]
        velocity = (o[19:21] - o[3:5]) * [h, 1.0]
        turn = np.clip((self.heading[0] * o[14] - self.heading[1] * o[13]) * 30.0 * h, -5.5, 5.5)
        velocity += np.array([-current[1] * turn, current[0] * turn])
        if self.goal is None or self.watch <= 0 or np.linalg.norm(current - self.goal) < 0.15:
            self.goal = want.choose(self.human, o, self.heading)
            self.watch = 10
        self.watch -= 1
        # Resolve the puck in the same coordinate frame as the motion model.
        to = self.goal - current
        delta = to / max(0.21, (self.watch + 1) / 30)
        desired = current + np.clip(0.2 * delta, -0.9, 0.9)
        direct = u[5:8].copy()
        bank = curves(p, n, rng)
        # Change the contact point across the width of the blade. Which side
        # actually moves the puck towards the selected destination is learned.
        aim = current + np.minimum(0.155, t[:, None]) * velocity
        j = np.arange(75)
        offsets = np.stack([(j % 5 - 2) * 0.151, (j // 5 % 5 - 2) * 0.145], 1)
        line = aim + offsets[:, None, :] + [0.50, -0.30]
        yaw = h * np.rad2deg(np.arctan2(line[:, :, 0], line[:, :, 1]))
        pitch = np.rad2deg(np.arccos(np.clip(np.linalg.norm(line, axis=2) / 2.48, 0.345, 0.822)))
        roll = (2.0 * ((j // 25) - 1.0)) * h
        targets = np.stack([np.broadcast_to(roll[:, None], yaw.shape), pitch, yaw], 2)
        last = p
        for k in range(6):
            last = last + np.clip(
                (targets[:, k] - last) * [1.0, 0.55, 0.59], [-1.0, -6.5, -11.0], [1.0, 6.5, 11.0]
            )
            bank[j, k] = np.clip(last, [-4.0, 31.0, -92.5], [4.0, 70.0, 92.5])
        bank[-1] = direct
        bank[-2] = p
        bank[-3] = p + t[:, None] * 30.0 * np.clip(self.rate, [-1, -6, -8], [1, 6, 8])
        if self.pending is not None:
            bank[-4] = self.pending[[1, 2, 3, 4, 5, 5]]
        bank = np.clip(bank, np.array([-4.0, 30.0, -92.5], "f"), np.array([4.0, 70.0, 92.5], "f"))

        def full(v):
            return np.broadcast_to(v, (n, len(v)))

        y = grip.predict(self.policy, grip.features(full(o), full(p), full(u[:5]), bank))
        hit, fore, back, held, late, early, x1, z1, x, z, vx, vz, high, gap = np.moveaxis(y, -1, 0)
        # Project residual momentum after the short contact horizon. Reward actions
        # that leave enough space to keep skating and enough time for another touch.
        later_x = x + 0.15 * vx
        later_z = z + 0.15 * vz
        edge = np.maximum(np.hypot(x + 0.5, z - 0.30) - 2.32, 0.0)
        loss = np.maximum(np.hypot(later_x + 0.5, later_z - 0.30) - 2.38, 0.0) + np.maximum(
            0.72 - later_z, 0.0
        )
        drift = np.maximum(0.0, np.abs(later_x + 0.23) - 1.46)
        motion = np.hypot(x - desired[0], z - desired[1])
        pace = np.hypot(vx - delta[0], vz - delta[1])
        center = np.hypot(x + 0.13, z - 1.88)
        quiet = 1.0
        gain = (
            1.42 * late
            + 0.65 * held
            + 0.34 * hit
            + 0.11 * early
            + 0.10 * (fore + back)
            - 0.4 * np.maximum(gap - 0.45, 0.0)
            - 1.5 * np.maximum(high - 0.15, 0.0)
            - 0.48 * edge
            - 0.65 * loss
            - 0.58 * drift
            - 0.21 * center
            - (1.25 - 0.74 * quiet) * motion
            - 0.07 * pace
            - 0.085 * np.hypot(vx, vz)
        )
        score = gain.mean(0) - 0.65 * gain.std(0)
        change = bank[:, 0] - p
        jerk = np.linalg.norm((change - self.rate) / [1.85, 6.0, 11.0], axis=1)
        diverge = np.linalg.norm((bank[:, 0] - direct) / [2.0, 6.0, 10.0], axis=1)
        score -= 0.066 * jerk + 0.115 * diverge
        score[-1] += 0.115
        if self.pending is not None:
            score[-4] += 0.045
        best = score.argmax()
        self.pending = bank[best].copy()
        u[5:8] = self.pending[0]
