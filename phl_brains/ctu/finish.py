"""Track directed shots to the scoring box or first obstruction at 100 Hz."""

import numpy as np

from .geometry import NET, blade, flat, length
from .tracking import projection, region


def destination(p, touch, iron, goal, k, i):
    """End on an intervening player, post, miss, goal or clock expiration.

    For a keeper interception the last unobstructed velocity estimates
    whether the puck would have reached the scoring box. This is a proxy
    for an on-target save. No contact flag alone earns a target.
    """
    side = 1 if i < 5 else -1
    keeper = 9 if i < 5 else 4
    stop = min(len(p), k + 601)
    point = None
    outcome = "timeout" if stop == len(p) else "wide"
    for u in range(k + 1, stop):
        before = p[u - 1]
        remaining = NET - side * before[2]
        if goal[u] == side:
            outcome = "goal"
            if remaining >= 0:
                point = projection(before, side)
            break
        if iron[u]:
            # A post can deflect a clean shot across the line. Look ahead
            # briefly for the native goal before discarding the attempt.
            outcome = "iron"
            for follow in range(u, min(len(p), u + 51)):
                if goal[follow] == side:
                    outcome = "goal"
                    point = tuple(map(float, p[follow, :2]))
                    u = follow
                    break
                if touch[follow].any():
                    break
            break
        if touch[u].any():
            if (
                touch[u, keeper]
                and touch[u].sum() == 1
                and 0 <= remaining <= 6.0
                and side * before[5] >= 5
                and remaining / (side * before[5]) <= 0.5
            ):
                point = projection(before, side)
                outcome = "keeper"
            else:
                outcome = "blocked"
            break
        if side * p[u, 2] >= NET:
            alpha = remaining / max(0.0001, side * (p[u, 2] - before[2]))
            xy = before[:2] + alpha * (p[u, :2] - before[:2])
            point = float(xy[0]), float(xy[1])
            outcome = "plane" if region(*point)[0] else "wide"
            break
        if side * p[u, 5] <= 1.0:
            outcome = "wide"
            break
    else:
        u = stop - 1
    hit, edge, high = region(*point) if point else (False, False, False)
    return dict(
        result=outcome,
        end=int(u),
        xy=[round(x, 3) for x in point] if point else None,
        onTarget=hit or outcome == "goal",
        placed=edge,
        corner=high,
    )


def attempts(raw, b, h):
    p = raw[:, 4:10]
    touched = (h[..., 0] > 0) | (h[..., 1] > 0.002) | (h[..., 6:8] > 0).any(-1)
    iron = (raw[:, 619:621] > 0).any(-1)
    skaters = (b[0, :, 0] != 0) & (b[0, :, 2] == 0)
    # Last impulse by a single skater, followed by separation. A skate-in,
    # rebound or pad shove can still win the shift on the real scoreboard.
    hit = (h[..., 1] > 0.002) & skaters
    single = hit.any(1) & (touched.sum(1) == 1)
    speed = length(flat(p[:, 3:6]))
    gap = length(blade(b)[0] - p[:, None, :3])
    for k in np.flatnonzero(single & (speed >= 9.0)):
        i = int(hit[k].argmax())
        side = 1 if i < 5 else -1
        depth = float(NET - side * p[k, 2])
        forward = float(side * p[k, 5])
        if depth < 1 or forward < 6 or depth / forward > 3:
            continue
        aim = projection(p[k], side)
        if aim is None or abs(aim[0]) > 5:
            continue
        early = max(0, k - 12)
        change = length(flat(p[early : k + 1, 3:6] - p[k, 3:6]))
        if change.max() < 2.1 or h[early : k + 1, i, 1].sum() < 0.12:
            continue
        end = min(len(p) - 1, k + 12)
        for u in range(k + 1, end + 1):
            if touched[u].any() or iron[u] or raw[u, 11] != 0:
                end = u
                break
        if (
            end == k
            or touched[end, i]
            or gap[k + 1 : end + 1, i].max() < 0.80
            or (end == len(p) - 1 and raw[end, 11] == 0 and end - k < 8 and not touched[end].any())
        ):
            continue
        details = destination(p, touched, iron, raw[:, 11], k, i)
        yield dict(
            event="shot",
            tick=int(k),
            actor=i,
            depth=round(depth, 3),
            speed=round(float(speed[k]), 3),
            distant=bool(depth >= 8.0),
            **details,
        )
