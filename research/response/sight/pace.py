"""Learn how skaters who keep a carry or shoot set their feet and move the puck together."""

import numpy as np
from pathlib import Path
from phl_brains.ctu.geometry import NET


def axes(heading, hand, v):
    return np.column_stack(
        [hand * (v[:, 0] * heading[:, 1] - v[:, 1] * heading[:, 0]), np.sum(v * heading, axis=1)]
    )


def inputs(p, v, b, u, vel, spin, stamina, goal, wall, threat, blade, their, keeper):
    r, f = p.T
    d = np.linalg.norm(goal, axis=1).clip(0.3)
    toward = goal / d[:, None]
    rate = v + spin[:, None] * np.column_stack((-f, r))
    slip = v - u
    blades = p - b
    pressure = np.linalg.norm(threat, axis=1)
    gap = np.linalg.norm(blade - p, axis=1)
    danger = np.minimum(1.0, np.maximum(0.0, (10.0 - pressure) / 6.0))
    rely = np.minimum(1.0, np.maximum(0.0, (8.0 - wall[:, 0]) / 5.0))
    view = np.minimum(1.0, np.maximum(0.0, (28.0 - d) / 10.0))
    norm = lambda x: np.linalg.norm(x, axis=1)
    dot = lambda a, b: np.sum(a * b, axis=1)
    side = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    def visible(v):
        return np.clip(v, -10.0, 10.0) * danger[:, None]

    pieces = [
        p,
        v,
        b,
        u,
        vel,
        spin,
        stamina,
        blades,
        norm(blades),
        slip,
        norm(slip),
        rate,
        np.arctan2(r + 0.50, f - 0.30),
        np.arctan2(b[:, 0] + 0.50, b[:, 1] - 0.30),
        norm(p + [0.5, -0.3]),
        norm(b + [0.5, -0.3]),
        side(blades, p),
        dot(blades, p),
        dot(slip, blades),
        toward,
        d,
        np.log(d),
        np.arctan2(*toward.T),
        dot(vel, toward),
        side(vel, toward),
        dot(v, toward),
        side(p, toward),
        side(b, toward),
        side(slip, toward),
        np.minimum(wall[:, 0], 9.0),
        wall[:, 1:] * rely[:, None],
        norm(vel),
        visible(threat),
        visible(blade),
        visible(their),
        visible(blade - p),
        np.minimum(gap, 8.0),
        np.minimum(pressure, 9.0),
        side(toward, visible(threat)),
        dot(toward, visible(threat)),
        (keeper - goal).clip(-3.0, 3.0) * view[:, None],
    ]
    for dt in (0.095, 0.22, 0.38):
        travel = spin * dt
        cs, sn = np.cos(travel), np.sin(travel)
        dx, dz = (p + dt * v).T
        fx = np.column_stack([dx * cs - dz * sn, dz * cs + dx * sn])
        gx, gz = (goal - dt * vel).T
        pieces.extend(
            [
                fx,
                norm(fx + [0.50, -0.30]),
                norm(blades + dt * slip),
                np.arctan2(gx * cs - gz * sn, gz * cs + gx * sn),
                norm(visible(p - blade + dt * (vel + v - their))),
            ]
        )
    return np.column_stack(pieces).astype("f")


def eye(o, spin):
    h = o[10]
    flip = np.array([h, 1.0])

    def xy(k):
        return o[None, k : k + 2] * flip

    return inputs(
        xy(15),
        xy(19) - xy(3),
        xy(24),
        xy(27) - xy(3),
        xy(3),
        np.array([spin * h]),
        o[5:6],
        xy(30),
        np.array([[o[36], o[37] * h, o[38], o[39]]]),
        xy(80),
        xy(86),
        xy(84),
        xy(128),
    )


def human(num, folder):
    from research import replays
    from research.brain.starts import reserved
    from phl_brains.ctu.tracking import spells
    from phl_brains.ctu.geometry import board

    if not 1 <= num <= 40:
        raise ValueError("Use the first 40 training games")
    old_arrays = replays.ARRAYS
    try:
        replays.ARRAYS = Path(folder)
        g = replays.load(f"G{num:03d}")
    finally:
        replays.ARRAYS = old_arrays
    keep = ~reserved(g)
    for k, sl in enumerate(g.stretches()):
        b = g.body[sl]
        p = g.puck[sl]
        T = len(p)
        flag = g.flag[sl]
        if T < 27:
            continue
        gap = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
        slip = np.linalg.norm(b[:, :, 2:4] - p[:, None, [3, 5]], axis=2)
        s = gap.argmin(1)
        m, n = np.partition(gap, 1, axis=1)[:, :2].T
        j = np.arange(T)
        sec = (
            (s % 5 != 4)
            & (m < 0.82)
            & (n - m > 0.08)
            & (slip[j, s] < 8)
            & (flag[j, s, 3] < 0.5)
            & (p[:, 1] < 0.32)
        )
        _, owner = spells(np.where(sec, s, -1), gap)
        t = j[4:-19]
        ok = sec[t] & (owner[t] == s[t]) & keep[sl][t - 4] & keep[sl][t + 19] & (owner[t - 1] == s[t])
        t = t[ok]
        if not len(t):
            continue
        who = s[t]
        h = g.hand[k, who]
        team = np.where(who < 5, 1.0, -1.0)
        now = b[t, who]

        def heading(i):
            a = b[i, who, 4:6]
            return a / np.maximum(0.01, np.linalg.norm(a, axis=1, keepdims=True))

        front = heading(t)
        old = heading(t - 1)

        def rot(v):
            return axes(front, h, v)

        spin = -30 * rot(old)[:, 0]
        wall, norm = board(now[:, :2])
        rim = np.column_stack([wall, rot(norm), (now[:, 2:4] * norm).sum(1)])
        rival = 5 - (who // 5) * 5
        far = b[t[:, None] - 3, rival[:, None] + np.arange(4)]
        ix = np.linalg.norm(far[:, :, :2] - now[:, None, :2], axis=2).argmin(1)
        other = far[np.arange(len(t)), ix]
        keeper = b[t - 3, rival + 4]
        goal = np.column_stack([np.zeros(len(t)), team * NET])
        x = inputs(
            rot(p[t][:, [0, 2]] - now[:, :2]),
            rot(p[t][:, [3, 5]] - now[:, 2:4]),
            rot(now[:, [7, 9]] - now[:, :2]),
            rot(now[:, [10, 12]] - now[:, 2:4]),
            rot(now[:, 2:4]),
            spin,
            now[:, 6],
            rot(goal - now[:, :2]),
            rim,
            rot(other[:, :2] - now[:, :2]),
            rot(other[:, [7, 9]] - now[:, :2]),
            rot(other[:, 2:4]),
            rot(keeper[:, :2] - now[:, :2]),
        )
        # Turn and velocity at four equally-timed forecast steps. Use real swings as labelled endpoints.
        ys = []
        for ahead in [4, 8, 12, 16]:
            i = t + ahead
            f = heading(i)
            direction = rot(f)
            d = axes(f, h, p[i][:, [0, 2]] - b[i, who, :2])
            tip = axes(f, h, b[i, who][:, [7, 9]] - b[i, who, :2])
            ys.extend(
                [np.arctan2(*direction.T), rot(b[i, who, 2:4] - now[:, 2:4]), d, tip, owner[i] == who]
            )
        # Confirm a release travels toward the mouth and came directly off this blade.
        seq = t[:, None] + np.arange(1, 19)
        dk = goal[:, None] - p[seq][:, :, [0, 2]]
        v = p[seq][:, :, [3, 5]]
        ahead = (v * dk).sum(2) / np.linalg.norm(dk, axis=2).clip(0.1)
        eta = dk[:, :, 1] / (v[:, :, 1] + 1e-6)
        wide = abs(v[:, :, 0] * eta - dk[:, :, 0])
        shot = (
            (ahead > 13.5)
            & (eta > 0)
            & (eta < 1.7)
            & (wide < 2.3)
            & (gap[seq - 1, who[:, None]] < 0.65)
            & (owner[seq - 1] == who[:, None])
        )
        delta = np.linalg.norm(goal - now[:, :2], axis=1) - np.linalg.norm(
            goal - b[t + 16, who, :2], axis=1
        )
        yy = np.column_stack(
            [
                *ys,
                shot.any(1),
                delta,
                np.linalg.norm(now[:, 2:4], axis=1),
                np.linalg.norm(goal - now[:, :2], axis=1),
            ]
        ).astype("f")
        valid = (abs(h) == 1) & np.isfinite(x).all(1) & (abs(spin) < 5.6) & (flag[t + 4, who, 3] == 0)
        valid &= yy[:, 7].astype(bool) | yy[:, -4].astype(bool)
        if valid.any():
            yield x[valid], yy[valid], np.full(valid.sum(), num, "i2")


def main(folder, dest):
    if Path(dest).exists():
        raise FileExistsError(dest)
    data = []
    for n in range(1, 41):
        data.extend(list(human(n, folder)))
        if n % 10 == 0:
            print(n, sum(len(q[0]) for q in data), flush=True)
    x, y, g = map(np.concatenate, zip(*data, strict=True))
    print(x.shape, y.shape, "shot, advance, speed, range", y[:, -4:].mean(0), "after 16", y[:, 31].mean())
    assert np.isfinite(y).all() and np.isfinite(x).all()
    with Path(dest).open("xb") as f:
        np.savez_compressed(f, x=x, y=y, g=g)


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
