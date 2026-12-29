"""Use a continuous gap and current velocities to estimate the chance of a release.
Only clean training frames with enough time remaining enter the precision comparison."""

import numpy as np
from itertools import groupby
from phl_brains.ctu.reference import intervals, arrays
from phl_brains.ctu.geometry import NET, vector, length
from phl_brains.challenge.archive import catalog, blocks
from research.windup.run import screens, releases, OFFSETS, SKATERS


def signals(x):
    """One row of live data is enough. Mirror toward the side opposite the goal."""
    r = x[:, 13]
    f = x[:, 14]
    s = np.where(x[:, 30] < x[:, 15], 1.0, -1.0)
    # Relative puck, blade and goal, all in the skater's current axes.
    h = x[:, 10] * s
    p = (x[:, 15] + 0.5 * x[:, 10]) * s
    q = x[:, 16] - 0.30
    a = (x[:, 24] + 0.5 * x[:, 10]) * s
    b = x[:, 25] - 0.30
    gx = (x[:, 30] - x[:, 15]) * s
    gz = x[:, 31] - x[:, 16]
    theta = np.arctan2(p, q)
    goal = np.arctan2(gx, gz)
    blade = np.arctan2(a, b)
    sa, ca = np.sin(theta), np.cos(theta)
    side = blade - theta
    load = theta - goal
    dep = gx * r * s + gz * f
    cross = gx * f - gz * r * s
    stance = np.arctan2(3.4382 * dep, dep**2 + cross**2 - 1.7191**2)
    # Positive motion along a tangent to the blade's arc points toward the windup.
    vr = x[:, 3] * s
    vf = x[:, 4]
    dx = x[:, 19] * s - vr
    dz = x[:, 20] - vf
    bx = x[:, 27] * s - vr
    bz = x[:, 28] - vf
    slip = np.hypot(dx, dz)
    opening = (a - p) * (bx - dx) + (b - q) * (bz - dz)
    toward = (x[:, 19] * s * gx + x[:, 20] * gz) / np.maximum(np.hypot(gx, gz), 0.1)
    speed = (gx * vr + gz * vf) / np.maximum(np.hypot(gx, gz), 0.1)
    # Each quantity is continuous across the original 72 cm check.
    out = [
        x[:, 29],
        load,
        abs(load - np.pi / 2),
        side,
        np.hypot(p, q),
        np.hypot(a, b),
        p,
        q,
        a,
        b,
        h,
        x[:, 26],
        x[:, 18],
        x[:, 21],
        vr,
        vf,
        dx,
        dz,
        slip,
        abs(slip - 2.5),
        bx,
        bz,
        dx * ca - dz * sa,
        dx * sa + dz * ca,
        bx * ca - bz * sa,
        bx * sa + bz * ca,
        opening / np.maximum(0.1, x[:, 29]),
        toward,
        speed,
        gx,
        gz,
        dep,
        abs(cross),
        np.clip(stance, 0, 1),
        np.sin(goal),
        np.cos(goal),
        np.sin(theta),
        np.cos(theta),
        np.sin(blade),
        np.cos(blade),
        np.hypot(a, b) - np.hypot(p, q),
    ]
    for sec in (0.08, 0.16):
        px = p + sec * dx
        pz = q + sec * dz
        r0 = np.hypot(px, pz)
        off = np.arctan2(px, pz) - goal
        out.extend([r0, off, abs(off - np.pi / 2.0), np.abs(r0 - 1.95)])
    return np.column_stack(out)


def current(p, v, hand, side):
    """Convert just the live channels used by signals() to SDK units."""
    x = np.zeros((len(p), 41))
    f = v[:, 4:6] / np.maximum(length(v[:, 4:6])[:, None], 0.0001)
    r = f[:, [1, 0]] * np.array([1.0, -1.0], "f")

    def local(a):
        return vector(a, r, f)

    x[:, 3:5] = local(v[:, 2:4])
    x[:, 10] = hand
    x[:, 13] = r[:, 1] * side
    x[:, 14] = f[:, 1] * side
    x[:, 15:17] = local(p[:, [0, 2]] - v[:, :2])
    x[:, 18] = p[:, 1]
    x[:, 19:21] = local(p[:, [3, 5]])
    x[:, 21] = p[:, 4]
    x[:, 24:26] = local(v[:, [7, 9]] - v[:, :2])
    x[:, 26] = v[:, 8]
    x[:, 27:29] = local(v[:, [10, 12]])
    x[:, 29] = length(v[:, 7:10] - p[:, :3])
    x[:, 30:32] = local([0.0, NET * side] - v[:, :2])
    return x


def targets(n, times, speed, episode):
    """Event numbers are local to a game. They are never model inputs."""
    label = np.zeros(n, int)
    fast = np.zeros(n, int)
    for t in times:
        episode += 1
        frames = t - OFFSETS
        if frames.min() < 0 or t >= n - 1 or label[frames].any():
            raise ValueError("Invalid or overlapping release windows")
        label[frames] = episode
        fast[frames] = int(speed[t] >= 32)
    return label, fast, episode


def extract(folder):
    """Columns are game, Pulse flag, release number or zero, hard flag, then features."""
    rows = []
    games = set()
    for pack in catalog()["packs"]:
        if pack["split"] != "train":
            continue
        expect = [g["id"] for g in pack["games"] if g["build"] == "1692"]
        if not expect:
            continue
        for name, stream in groupby(blocks(pack["pack"], folder), key=lambda frame: frame.game):
            if name not in expect:
                continue
            if name in games:
                raise ValueError("Duplicate training game")
            games.add(name)
            episode = 0
            for roster, group in groupby(stream, key=lambda q: q.roster):
                for play in intervals(group):
                    if len(play) < 10:
                        continue
                    p, b = arrays(play)
                    gap = length(b[:, :, 7:10] - p[:, None, :3])
                    contacts, speed = releases(p, b, gap)
                    for i in SKATERS:
                        if np.min(gap[:, i]) >= 1.1:
                            continue
                        hand = roster[i][1]
                        side = 1 if i < 5 else -1
                        poses = screens(p, b[:, i], hand, side, gap[:, i])
                        # A frame needs eight more decisions and a neighbour after
                        # the last possible impulse. Do not censor frames near an event.
                        idx = np.flatnonzero(poses[:-9, 1])
                        if not len(idx):
                            continue
                        x = signals(current(p[idx], b[idx, i], hand, side))
                        label, fast, episode = targets(len(p), contacts.get(i, []), speed, episode)
                        aux = np.column_stack(
                            [np.full(len(idx), int(name[1:])), poses[idx, 0], label[idx], fast[idx]]
                        )
                        rows.append(np.column_stack([aux, x]))
    if games != {f"G{i:03d}" for i in range(59, 121)}:
        raise ValueError("Expected packs with G059 to G120")
    data = np.concatenate(rows)
    if not np.isfinite(data).all():
        raise ValueError("Invalid measurement")
    return data
