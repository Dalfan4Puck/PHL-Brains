"""Predict contact in the next 30 or 40 ms. Correct pitch and yaw within a stroke."""

import numpy as np
from phl_brains import FIELDS
from . import weights
from .hands import Hands, inputs as present


def inputs(z, pre, old, ctrl):
    # Body frame always in the player's stick hand. Every decision has 3 or 4 ticks.
    h = z[:, 10]
    v, geo = present(z, pre, old[:, 0], ctrl[:, :5])
    yaw = ctrl[:, 7] * h
    pitch = ctrl[:, 6]
    roll = ctrl[:, 5] * h
    pr = z[:, 15] * h + 0.5
    pf = z[:, 16] - 0.30
    ar = z[:, 24] * h + 0.5
    af = z[:, 25] - 0.30
    omega = v[:, 2]
    px = (z[:, 19] - z[:, 3]) * h - omega * z[:, 16]
    pz = z[:, 20] - z[:, 4] + omega * z[:, 15] * h
    bx = (z[:, 27] - z[:, 3]) * h - omega * z[:, 25]
    bz = z[:, 28] - z[:, 4] + omega * z[:, 24] * h
    rate = np.rint(z[:, 0] * 30).astype("i8")
    ticks = np.where((rate % 3) == 1, 4.0, 3.0)
    # How the new request moves the end of a 2.50 m stick in free space.
    R = 2.5 * np.cos(np.deg2rad(pitch))
    side = R * np.sin(np.deg2rad(yaw))
    front = R * np.cos(np.deg2rad(yaw))
    a = np.arctan2(pr, pf)
    c, s = np.cos(a), np.sin(a)
    near = ar - pr
    far = af - pf
    dt = 0.01 * ticks
    da = side - ar
    db = front - af
    first = side - pr - px * dt
    second = front - pf - pz * dt
    state = [
        ticks,
        roll,
        old[:, 0] * h,
        yaw,
        pitch,
        yaw - geo[:, 1],
        pitch - geo[:, 0],
        yaw - old[:, 2] * h,
        pitch - old[:, 1],
        roll - old[:, 0] * h,
        side,
        front,
        da,
        db,
        da * c - db * s,
        da * s + db * c,
        near * c - far * s,
        near * s + far * c,
        first,
        second,
        first * c - second * s,
        first * s + second * c,
        R - np.hypot(pr, pf),
        yaw - np.rad2deg(a),
        np.hypot(first, second),
        da - bx * dt,
        db - bz * dt,
        np.minimum(1.6, z[:, 29]),
        np.clip(z[:, 36], 0, 2.0),
    ]
    for frac in (0.33, 0.68, 0.96):
        ax = near + (bx * (1 - frac * 0.73) - px) * dt * frac + da * 0.73 * frac**2
        az = far + (bz * (1 - frac * 0.73) - pz) * dt * frac + db * 0.73 * frac**2
        state.extend([np.hypot(ax, az), ax * c - az * s, ax * s + az * c])
    return np.column_stack([v, *state]).astype("f")


def model(nets, x):
    collection = []
    for d in nets:
        a = np.clip((x - d["mu"]) / d["sd"], -5, 5)
        for j in (0, 2, 4, 6):
            a = a @ d[f"{j}.weight"].T + d[f"{j}.bias"]
            if j != 6:
                a /= 1 + np.exp(-a.clip(-33, 33))
        a[:, :8] = 1 / (1 + np.exp(-a[:, :8].clip(-33, 33)))
        collection.append(a)
    return np.stack(collection)


def offsets():
    # Small adjustments in wrist degrees. Keep the human actor's roll and commitment.
    v = [(0.0, 0.0)]
    for dp in (0, -3.5, 3.5, -7.0, 7.0):
        for dy in (-9.0, -4.0, 0.0, 4.0, 9.0):
            if not dp and not dy:
                continue
            v.append((dp, dy))
    return np.array(v)


BANK = offsets()


def proposals(base, old):
    raw = np.tile(base, (len(BANK), 1))
    raw[:, 1:] += BANK
    step = [1, 11.5, 17]
    return np.clip(old + np.clip(raw - old, -np.array(step), step), [-4, -12, -92.5], [4, 70, 92.5])


def choose(pred, base, old, opts, busy, side, mode):
    (
        hit,
        back,
        fore,
        _,
        near,
        within,
        hard,
        _,
        gap,
        slip,
        db,
        df,
        dh,
        dp,
        dq,
        up,
        vr,
        vf,
        imp,
        lift,
        dr,
        dz,
        ht,
    ) = np.moveaxis(pred, -1, 0)
    first = busy == 0
    reach = 1.36 * hit + 0.12 * (back + fore) + 0.45 * within - 0.95 * np.maximum(gap - 0.24, 0)
    keep = (
        1.17 * near
        - 0.17 * abs(slip)
        - 1.25 * hard
        - 0.52 * np.maximum(slip - 1.22, 0)
        - 0.4 * np.maximum(imp - 1.5, 0)
    )
    quality = (1.40 if first else 0.18) * reach + keep + 0.15 * within
    quality -= 0.11 * abs(lift) + 0.19 * np.maximum(ht - 0.9, 0.0)
    if "open" in mode:
        quality += 0.24 * (dp * side)
    if "light" in mode:
        quality -= 0.18 * np.abs(imp)
    if "both" in mode:
        quality += 0.12 * back
    limit = 0.16 if "free" in mode else 0.52 if "safe" in mode else 0.32
    trust = limit if first else 2.1 * limit
    regular = ((opts[:, 1:] - base[None, 1:]) / [6.0, 7.0]) ** 2
    shift = np.abs(opts[:, 1:] - old[None, 1:]) / [10.0, 12.0]
    score = quality.mean(0) - 0.49 * quality.std(0) - regular.sum(1) * trust - 0.072 * shift.sum(1)
    best = score.argmax()
    new = opts[best]
    # No need to force a second touch when the puck is coming around.
    likely = np.median(pred[:, best, 0]) > 0.48
    cooldown = 7 if "long" in mode else 4 if "short" in mode else 6
    nextbusy = cooldown if likely else max(busy - 1, 0)
    return new, nextbusy, score, pred[:, best, :].mean(0)


class Assisted:
    def __init__(self, tag="quiet"):
        self.mode = tag.split("-")
        self.actor = Hands(["reach", "lively", "calm", "edge"] + self.mode)
        self.nets = weights("contact")

    def step(self, x, h, move, mem):
        value, age = map(int, mem)
        busy, intent = divmod(value, 16)
        raw, carry = self.actor.step(x, h, move, (intent, age))
        if busy > 0 and "quiet" in self.mode:
            return raw, (carry[0] + 16 * (busy - 1), carry[1])
        z = np.broadcast_to(np.array([x[k] for k in FIELDS[:41]], "f"), (len(BANK), 41))
        pre = np.broadcast_to(np.array(h[:2], "f"), (len(BANK), 2))
        old = np.array([h[7], h[3], h[4]], "f")
        start = np.broadcast_to(old, (len(BANK), 3))
        opts = proposals(raw, old)
        k = np.broadcast_to(move[:5], (len(BANK), 5))
        feat = inputs(z, pre, start, np.column_stack([k, opts]).astype("f"))
        pred = model(self.nets, feat)
        step = np.sign((raw[2] - h[4]) * x["hand"])
        new, wait, _, _ = choose(pred, raw, old, opts, busy, step, self.mode)
        return new, (carry[0] + wait * 16, carry[1])
