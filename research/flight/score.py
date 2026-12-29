"""Measure when the blade actually lets go. All times are 100 Hz sample counts."""

import numpy as np
from phl_brains.ctu.tracking import NET, HALF, HEIGHT


def project(q):
    """Approximate flight with 0.50 / s drag, or an unreachable sentinel."""
    dist = np.maximum(0, NET - q[:, 2])
    reach = dist / np.maximum(q[:, 5], 1.0e-4)
    ok = (q[:, 5] > 0) & (q[:, 2] <= NET) & (reach < 1.84)
    t = reach.clip(0, 1.84)
    falling = 9.81 / 0.50 * (-np.log1p(-0.50 * t) / 0.50 - t)
    x = q[:, 0] + q[:, 3] * t
    h = np.maximum(0.0, q[:, 1] + q[:, 4] * t - falling)
    return np.where(ok, x, 100.0), np.where(ok, h, 100.0)


def separate(t, initial):
    """First qualifying flight in each row, using only recorded physics for scoring.

    Wait for five clear ticks after the final contact or a crossing.
    Speed is sampled three ticks after contact or just before the line.
    A projection is useful for shorter training traces. Only the simulator
    can award a goal, which we read separately in readings.
    """
    n, d, _ = t.shape
    active = t[..., 17] > 0.5
    time = np.arange(1, d + 1)[None, :]
    who = np.arange(n)
    duration = active.sum(1)
    if not np.all(duration > 0):
        raise ValueError("Empty release window")
    touch = (t[:, :, 6] > 0) | (t[:, :, 7] > 0.002) | (t[:, :, 8] > 0) | (t[:, :, 9] > 0)
    hit = t[:, :, 7] > 0.003
    crosses = ((t[:, :, 2] >= NET) | (t[:, :, 16] > 0.5)) & active
    first = np.where(crosses, time, d + 1).min(1)
    flight = touch.cumsum(1)
    clear = (np.take_along_axis(flight, np.minimum(time + 4, d) - 1, axis=1) == flight) & (
        (time + 5 <= duration[:, None]) | (first[:, None] <= duration[:, None])
    )
    eligible = (
        clear & ((t[:, :, 6] > 0) | hit) & (time <= first[:, None]) & np.maximum.accumulate(hit, axis=1)
    )
    when = np.minimum(time + 3, duration[:, None])
    when = np.minimum(when, np.maximum(1, first[:, None] - 1))
    q = t[who[:, None], when - 1, :6]
    v = np.linalg.norm(q[:, :, 3:6], axis=2)
    dv = np.linalg.norm(q[:, :, 3:6] - initial[:, None], axis=2)
    hard = eligible & (v >= 14.0) & (dv >= 5.0) & (q[:, :, 5] >= 7.0)
    # If no shot, retain the biggest contact for the other learning targets.
    release = hard.any(1)
    ix = np.where(release, np.argmax(hard, axis=1), np.argmax(t[:, :, 7], axis=1))
    launch = q[who, ix]
    x, h = project(launch)
    touched = hit.any(1)
    on = release & (abs(x) <= HALF) & (0 <= h) & (h <= HEIGHT)
    high = h >= HEIGHT * 2 / 3
    wide = abs(x) >= HALF * 2 / 3
    placed = on & (high | wide)
    corner = on & high & wide
    peak = np.linalg.norm(t[:, :, 13:16], axis=2).max(1)
    return np.column_stack(
        [
            touched,
            release,
            on,
            placed,
            corner,
            v[who, ix] * touched,
            dv[who, ix] * touched,
            np.where(touched, ix + 1, -1),
            x,
            h,
            peak,
        ]
    ).astype("f")


def readings(d):
    """Return swing starts, estimated releases, physical outcomes and start ticks."""
    starts = d["stats"][:, 0].astype(int)
    a, b = d["ticks"][:-1], d["ticks"][1:]
    raw = d["data"]
    offset = np.where(starts < 0, 0, np.rint(starts * 10 / 3.0)).astype(int)
    t = np.arange(43)[None]
    q = raw[np.minimum(b[:, None] - 1, a[:, None] + offset[:, None] + t)].copy()
    q[t >= ((b - a - offset)[:, None])] = 0
    x = d["obs"][d["pos"][:-1] + np.maximum(0, starts)]
    # Attacking +Z. Rotate the measured puck speed back to the rink at the first request.
    invel = np.column_stack(
        (x[:, 19] * x[:, 14] - x[:, 20] * x[:, 13], x[:, 21], x[:, 19] * x[:, 13] + x[:, 20] * x[:, 14])
    )
    observed = separate(q, invel)
    # Use the native scorer for outcomes, and interpolate puck center at the net for placement only.
    actual = []
    for lo, hi in zip(a, b):
        p = raw[lo:hi]
        goal = np.any(p[:, 16] > 0.5)
        ok = np.flatnonzero(p[:, 2] >= NET)
        k = ok[0] if len(ok) else np.argmin(abs(p[:, 2] - NET))
        u = p[max(0, k - 1), :3]
        v = p[k, :3]
        f = np.clip((NET - u[2]) / max(v[2] - u[2], 0.00001), 0, 1)
        x, h, z = u + f * (v - u)
        actual.append([goal, x, h, z, k + 1])
    return starts, observed, np.asarray(actual), offset


COLUMNS = (
    "goals",
    "shot_goals",
    "placed",
    "hard",
    "hard_placed",
    "quick_hard",
    "power",
    "early",
    "top_corner",
    "by_210ms",
)


def flags(d, verbose=False):
    """Return one row per approach. Keep every failed pickup or swing in the denominator."""
    s, y, a, offset = readings(d)
    early = d["y"]
    v = y[:, 5]
    released = (y[:, 1] > 0.5) & (s >= 0)
    scored = a[:, 0] > 0.5
    inside = scored & released
    high = inside & (a[:, 2] >= HEIGHT * 2 / 3)
    wide = inside & (abs(a[:, 1]) >= HALF * 2 / 3)
    hard = inside & (v >= 32)
    placed = high | wide
    quick = hard & (y[:, 7] <= 18)
    out = np.column_stack(
        (
            scored,
            inside,
            placed,
            hard,
            placed & hard,
            quick,
            inside & (v >= 36),
            hard & (y[:, 7] + offset <= 45),
            high & wide,
            hard & (y[:, 7] <= 21),
        )
    )
    if verbose:
        print("Starts, swings, releases", len(s), int((s >= 0).sum()), int(released.sum()))
        print(*COLUMNS)
        print(*out.sum(0))
        if inside.any():
            print(
                "Median m/s, ms from swing and ms from entry",
                np.median(np.column_stack((v, 10 * y[:, 7], 10 * (y[:, 7] + offset)))[inside], 0).round(1),
            )
        for m, p in [("early", early[:, 2] > 0.5), ("after separation", (y[:, 2] > 0.5) & released)]:
            print(
                m,
                "projection / true / false / missed",
                sum(p),
                sum(p & scored),
                sum(p & ~scored),
                sum(~p & scored),
            )
    return out
