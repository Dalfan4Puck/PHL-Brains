"""Hold the destination of a human stroke across decisions. Adjust for real contact as it happens."""

import numpy as np
from phl_brains import FIELDS
from examples.craft import hands, contact
from examples.craft.forward import bound
from . import weights
from .forecast import consequences

KEEP = (0.0,) * 15


def context(x, short, long):
    pos = x[:, 14:18]
    u = pos - short
    v = pos - long
    return np.column_stack(
        (
            x,
            u,
            v,
            u[:, :2] - u[:, 2:],
            v[:, :2] - v[:, 2:],
            x[:, 40] * (pos[:, 0] - 0.50),
            x[:, 28] * (pos[:, 0] - 0.5),
            (pos[:, 2] - 0.50) * x[:, 30],
            np.hypot(v[:, 0], v[:, 1]),
            np.hypot(v[:, 2], v[:, 3]),
            u[:, 0] * v[:, 0],
            u[:, 2] * v[:, 2],
        )
    ).astype("f")


def forward(nets, x):
    pred = []
    for d in nets:
        q = np.clip((x - d["mu"]) / d["sd"], -5.0, 5.0)
        for j in [0, 2, 4, 6]:
            q = q @ d[f"{j}.weight"].T + d[f"{j}.bias"]
            if j < 6:
                q *= 1.0 / (1.0 + np.exp(-np.clip(q, -35, 35)))
        pred.append(q.reshape(len(x), 24, 41))
    z = np.stack(pred)
    z[:, :, :, 36:38] = 1 / (1 + np.exp(-z[:, :, :, 36:38].clip(-30, 30)))
    return z


def arc(x, z, mem, wide):
    """Look at a complete path, including the puck, blade and receiving side."""
    m = z.mean(0)
    pos = x[:, 14:18]
    layout = pos[:, None, :]
    old = mem[:, 0].astype(int)
    age = mem[:, 1]
    p = hands.softmax(m[:, :, 0])
    target = layout + m[:, :, 24:28]
    move = m[:, :, 12:28].reshape(len(x), 24, 4, 4)
    index = np.where(age < 5, 0, np.where(age < 8, 1, np.where(age < 12, 2, 3))).astype(int)
    endpoint = layout + move[np.arange(len(x)), :, index]
    last = mem[:, 10:14]
    # Previously intended endpoint compared with the new predicted path at the remaining time.
    error = endpoint - last[:, None]
    gap = np.linalg.norm(error[:, :, :2], axis=-1) * 0.8 + np.linalg.norm(error[:, :, 2:], axis=-1) * 0.58
    motion = target - layout
    side = target[:, :, 2] - target[:, :, 0]
    range_tip = np.linalg.norm(target[:, :, 2:], axis=-1)
    range_p = np.linalg.norm(target[:, :, :2], axis=-1)
    span = m[:, :, 28]
    tip = m[:, :, 29]
    cross, swap = m[:, :, 36], m[:, :, 37]
    peak = m[:, :, 33]
    bend = m[:, :, 32]
    travel = m[:, :, 31]
    uncertainty = z[:, :, :, 1:5].std(0).mean(-1)
    accuracy = m[:, :, 34] - m[:, :, 35] * 0.59
    strength = 1.35 if wide else 1.0
    finish = (
        0.32 * np.minimum(1.5, abs(motion[:, :, 0]))
        + 0.48 * np.minimum(1.6, span)
        + 0.66 * np.minimum(2.0, tip)
    )
    finish += 0.62 * cross + 1.67 * swap + 0.31 * travel
    # Human-like accelerations and contact range receive priority over high-jerk guesses.
    trusty = (
        1.35 * accuracy
        - 1.27 * uncertainty
        - 0.76 * np.maximum(0, bend - 0.90)
        - 1.55 * np.maximum(0, peak - 1.30)
    )
    trusty -= (
        2.4 * np.maximum(0, abs(side) - 0.52)
        + 1.9 * np.maximum(0, range_tip - 2.36)
        + 1.65 * np.maximum(0, range_p - 2.32)
    )
    pref = m[:, :, 0] + trusty + strength * finish
    keep = (age > 0)[:, None]
    # Continuity is about following a physical destination, independent of the template's index.
    inertia = 2.1
    go = pref + np.where(keep, -inertia * gap + 0.63 * (np.arange(24)[None] == old), 0.0)
    threshold = 0.009
    # The predictor gives endpoints at 3,6,10 and 14 decisions. The intended
    # destination at ten decisions stays in memory and the horizon shrinks.
    return go, p, gap, layout + move[:, :, 2], threshold


class Wrist:
    """All three styles use the same models and obey the carry limits."""

    initial = KEEP

    def __init__(self, style="smooth"):
        if style not in ("smooth", "active", "wide"):
            raise ValueError(style)
        self.style = style
        self.nets = weights("wrist")
        self.values = weights("control")

    def step(self, x, h, move, carry):
        z = np.asarray([[x[k] for k in FIELDS[:41]]], "f")
        old = np.asarray([h[7], h[3], h[4]], "f")
        v, geo = hands.inputs(z, np.array([h[:2]], "f"), np.array([h[7]], "f"), np.array([move[:5]], "f"))
        mem = np.array([carry], "f")
        if not np.any(mem[:, 2:10]):
            mem[:, 2:10] = np.tile(v[:, 14:18], (1, 2))
        merged = context(v, mem[:, 2:6], mem[:, 6:10])
        est = forward(self.nets, merged)
        prior, prob, gap, aim, threshold = arc(v, est, mem, self.style == "wide")
        p = prob[0]
        active = (p > threshold) & (prior[0] > np.max(prior[0]) - 4.0)
        if not np.any(active):
            active[np.argmax(prior[0])] = True
        ids = np.flatnonzero(active)
        u = est.mean(0)[0]
        primary = u[ids]
        blended = (u * p[:, None]).sum(0)
        filt = 0.07
        a = (1.0 - filt) * primary + filt * blended
        pitch = a[:, 1:3] * [5.0, 7.0]
        extra = a[:, 3:5] * [7.0, 10.0]
        roll = hands.softmax(a[:, 38:41])
        tendency = roll[:, 2] - roll[:, 0] + 0.27 * a[:, 9] + 0.15 * a[:, 10]
        change = (abs(tendency) > 0.29) & (mem[0, 14] <= 0) & (x["puck.height"] < 0.38)
        use = h[7] + x["hand"] * np.sign(tendency) * change
        lead = 0.25
        angles = geo + pitch + lead * (extra - pitch)
        raw = np.column_stack([use, angles[:, 0], x["hand"] * angles[:, 1]])
        offsets = np.array([[0, 0, 0], [0, -2.6, 0], [0, 2.6, 0], [0, 0, -3.1], [0, 0, 3.1]], "f")
        original = raw[:, None] + offsets[None]
        target = original.reshape(-1, 3)
        shift = np.tile(offsets, (len(ids), 1))
        opts = np.clip(
            old + np.clip(target - old, [-1, -11.5, -17], [1, 11.5, 17]), [-4, -12, -92.5], [4, 70, 92.5]
        )
        opts[:, 0] = np.rint(opts[:, 0])
        idx = np.repeat(ids, len(offsets))
        b = len(opts)
        f = contact.inputs(
            np.broadcast_to(z, (b, 41)),
            np.broadcast_to(np.array(h[:2], "f"), (b, 2)),
            np.broadcast_to(old, (b, 3)),
            np.column_stack([np.broadcast_to(move[:5], (b, 5)), opts]).astype("f"),
        )
        results = consequences(self.values, f)
        q = results
        hold = (
            0.84 * q[:, :, 0]
            + 2.42 * q[:, :, 1]
            + 1.68 * q[:, :, 2]
            + 0.64 * q[:, :, 3]
            + 0.87 * q[:, :, 4]
            - 0.87 * q[:, :, 5]
        )
        hold += (
            0.49 * q[:, :, 14]
            + 0.39 * q[:, :, 15]
            - 0.22 * q[:, :, 21]
            - 0.27 * q[:, :, 28]
            - 0.18 * q[:, :, 20]
        )
        swing = (
            0.42 * q[:, :, 10]
            + 0.94 * q[:, :, 11]
            + 1.05 * q[:, :, 12]
            + 0.33 * q[:, :, 16]
            + 0.14 * q[:, :, 17]
        )
        strength = 1.35
        score = hold + strength * swing - 0.49 * q[:, :, 13] - 1.57 * q[:, :, 6] - 1.86 * q[:, :, 7]
        confidence = score.mean(0) - 0.55 * score.std(0)
        shift_cost = np.linalg.norm(shift[:, 1:] / [2.6, 3.1], axis=1)
        old_cost = np.linalg.norm((opts[:, 1:] - old[1:]) / [11.5, 17], axis=1)
        prior_weight = 0.22
        trust = 0.071
        score = confidence + prior_weight * prior[0, idx] - trust * shift_cost - 0.10 * old_cost
        j = np.argmax(score)
        sel = idx[j]
        new = opts[j]
        # Smooth close variants of this motion. Never average opposite strokes.
        alt = (np.abs(opts - new) < [0.5, 3.8, 4.7]).all(-1)
        mix = hands.softmax((score[alt] * 9.0)[None])[0]
        new = 0.48 * new + 0.52 * (opts[alt] * mix[:, None]).sum(0)
        pace = 10
        nxt = mem.copy()
        nxt[:, 2:6] = mem[:, 2:6] * 0.66 + v[:, 14:18] * 0.34
        nxt[:, 6:10] = mem[:, 6:10] * 0.89 + v[:, 14:18] * 0.11
        nxt[:, 14] = np.maximum(mem[:, 14] - 1, 0)
        if mem[0, 1] <= 0 or gap[0, sel] > 1.75:
            nxt[0, 10:14] = aim[0, sel]
            nxt[0, 1] = pace - 1
        else:
            nxt[0, 10:14] = mem[0, 10:14]
            nxt[0, 1] = mem[0, 1] - 1
        nxt[0, 0] = sel
        if new[0] != old[0]:
            nxt[0, 14] = 2.0
        output = bound(old, new)
        if self.style == "active":
            previous = np.asarray([h[7], h[3], h[4]])
            output = bound(previous, output + 0.1375 * (output - previous) * [0.0, 1.0, 1.0])
        return output, tuple(map(float, nxt[0]))
