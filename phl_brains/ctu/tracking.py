"""Compare human games to local shifts using only the same recorded 30 Hz signals.

Nothing in this module is a policy input. Every event is an estimate from
motion, never an official stat or a label for a player's intended action.
"""

import numpy as np

from . import hockey
from .geometry import NET, blade, body_axes, flat, length, vector

HALF = 1.7191
HEIGHT = 1.6039
HZ = 30


def region(x, y):
    """The CTU S5 scoring box, split into thirds along both axes."""
    inside = abs(x) <= HALF and 0 <= y <= HEIGHT
    wide = abs(x) >= HALF * 2 / 3
    high = y >= HEIGHT * 2 / 3
    return bool(inside), bool(inside and (wide or high)), bool(inside and wide and high)


def projection(p, side):
    """Last velocity projected to the scoring plane. Height assumes free flight to the ice."""
    distance = NET - side * p[2]
    vz = side * p[5]
    if distance < 0 or vz <= 0:
        return None
    t = float(distance / vz)
    return float(p[0] + p[3] * t), max(0.0, float(p[1] + p[4] * t - 4.905 * t * t))


def spells(owner, gap):
    """Bridge at most four uncontested samples. Require three consecutive clear samples."""
    n = len(owner)
    cuts = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1, n]
    confirmed = np.full(n, -1, int)
    segments = []
    for a, end in zip(cuts[:-1], cuts[1:]):
        i = int(owner[a])
        if i < 0 or end - a < 3:
            continue
        if segments and segments[-1][2] == i and a - segments[-1][1] <= 4:
            last = segments[-1][1]
            if (
                (owner[last:a] < 0).all()
                and (gap[last:a, i] < 1.45).all()
                and not (np.delete(gap[last:a], i, axis=1) < 0.65).any()
            ):
                a = segments.pop()[0]
        segments.append((int(a), int(end), i))
        confirmed[a:end] = i
    return segments, confirmed


def handles(a, end, i, local_tip, local_puck, row, events, censor):
    """Require a body-relative blade excursion and the puck following in the same direction.

    A held sweep cannot score repeatedly just by moving farther along the
    same path. Count a new stroke after a direction change or a pause.
    """
    start = a
    prev = None
    for t in range(a + 4, end):
        if t - start < 4:
            continue
        if t - start > 18:
            start = t - 18
            prev = None
        move = local_tip[t, i] - local_tip[start, i]
        square = float(move @ move)
        if square < 0.45**2:
            continue
        d = move / square**0.5
        shift = local_puck[t, i] - local_puck[start, i]
        if shift @ d < 0.22:
            continue
        start = t
        if prev is not None and d @ prev > 0.50:
            continue
        prev = d
        if t + 9 >= end and censor:
            continue
        kept = t + 9 < end
        row["moves"] += 1
        row["kept"] += int(kept)
        events.append(dict(kind="handle", frame=t, actor=i, kept=kept))


def pass_between(prev, cur, p, gap):
    _, end, i = prev
    a, __, j = cur
    if i == j or i // 5 != j // 5 or a - end > 60:
        return False
    # No intervening defender or keeper blade near the pass.
    others = [k for k in range(10) if k not in (i, j)]
    if (gap[end:a, others] < 0.50).any():
        return False
    dist = float(length(flat(p[a, :3] - p[end - 1, :3])))
    return dist >= 2.0 and dist * HZ / (a - end + 1) >= 3.5


def shots(p, gap, pace, skaters):
    """Hard, separated releases towards a net. Check the last unobstructed near-net path.

    No actor gets credit from a puck flying past a stationary blade alone.
    Require a gain in speed or a redirection, a separated puck and forward
    travel towards the offensive net. One flight can yield at most one attempt.
    """
    n = len(p)
    if n < 4:
        return
    speed = length(p[:, [3, 5]])
    nearest = gap.argmin(1)
    t = np.arange(n)
    close = (gap[t, nearest] < 0.78) & skaters[nearest]
    next_free = gap[np.minimum(n - 1, t + 2), nearest] > 0.90
    # At 30 Hz the last close blade can be observed just before the impulse.
    launch = np.minimum(n - 1, t + 1)
    prev = np.maximum(0, t - 2)
    delta = length(p[launch][:, [3, 5]] - p[prev][:, [3, 5]])
    mask = (
        close
        & next_free
        & (speed[launch] >= 14.0)
        & (speed[launch] > pace[t, nearest] + 3.0)
        & (delta >= 3.0)
        & (t + 2 < n)
        & (t > 0)
    )
    last = -1
    for k in np.flatnonzero(mask):
        if k <= last:
            continue
        i = int(nearest[k])
        side = 1 if i < 5 else -1
        at = int(k) + 1
        start = p[at]
        aim = projection(start, side)
        depth = float(NET - side * p[k, 2])
        if (
            aim is None
            or abs(aim[0]) > 5
            or start[5] * side < 7
            or depth < 1.0
            or depth / (side * start[5]) > 2.5
        ):
            continue
        # Look for a sudden change between adjacent samples. Total drag
        # over a long shot can be much larger than a single deflection.
        # Track loss of the original flight. A deflection or a change of
        # owner cannot turn a wide shot into a target for the first player.
        last = at + 2
        path = None
        for u in range(at, min(n, at + 180)):
            point = p[u]
            distance = float(NET - side * point[2])
            if u > at:
                before = p[u - 1]
                if (
                    side * point[5] < 5
                    or speed[u] < 0.68 * speed[u - 1]
                    or abs(float(before[3] * point[5] - before[5] * point[3]))
                    > 0.24 * speed[u - 1] * speed[u]
                ):
                    break
            if distance < 0:
                before = p[u - 1]
                alpha = (NET - side * before[2]) / max(0.0001, side * (point[2] - before[2]))
                xy = before[:2] + alpha * (point[:2] - before[:2])
                path = float(xy[0]), float(xy[1])
                break
            if distance <= 4.5 and distance / (side * point[5]) <= 0.30:
                path = projection(point, side)
            if u > at and gap[u].min() < 0.42:
                break
            last = u
        target, placed, corner = region(*path) if path else (False, False, False)
        yield dict(
            kind="shot",
            frame=int(k),
            arrival=int(u),
            actor=i,
            depth=round(depth, 3),
            target=target,
            placed=placed,
            corner=corner,
            xy=[round(x, 3) for x in path] if path else None,
        )


def track(p, b, roles, *, details=False):
    """p = puck xyz, velocity xyz. b = replay fields 0..19. Omit identities."""
    n = len(p)
    if not n or p.shape != (n, 6) or b.shape[:2] != (n, 10) or b.shape[2] < 20 or len(roles) != 10:
        raise ValueError("Expected a continuous shift at 30 Hz.")
    roles = np.asarray(roles)
    skaters = (roles == 1) | (roles == 2)
    active = roles != 0
    gap = length(b[:, :, 7:10] - p[:, None, :3])
    gap[:, ~active] = np.inf
    pace = length(b[:, :, 2:4])
    slip = length(b[:, :, 2:4] - p[:, None, [3, 5]])
    order = np.partition(gap, 1, axis=1)
    owner = gap.argmin(1)
    t = np.arange(n)
    ok = (
        skaters[owner]
        & (order[:, 0] < 0.88)
        & (order[:, 1] - order[:, 0] > 0.12)
        & (slip[t, owner] < 8.0)
        & (b[t, owner, 19] < 0.5)
        & (p[:, 1] < 0.50)
    )
    segments, current = spells(np.where(ok, owner, -1), gap)
    people = [dict.fromkeys(hockey.FIELDS, 0) for _ in range(10)]
    events = []
    flights = np.zeros(n, bool)
    attempts = list(shots(p, gap, pace, skaters))
    exits = [[] for _ in people]
    for shot in attempts:
        exits[shot["actor"]].append(shot["frame"])
        if shot["target"]:
            flights[shot["frame"] + 1 : shot["arrival"] + 1] = True
    front = b[:, :, 4:6]
    right = front[:, :, [1, 0]] * np.array([1.0, -1.0], "f")
    local_tip = vector(b[:, :, [7, 9]] - b[:, :, :2], right, front)
    local_puck = vector(p[:, None, [0, 2]] - b[:, :, :2], right, front)
    for j, (a, end, i) in enumerate(segments):
        row = people[i]
        row["possession"] += end - a
        row["carries"] += 1
        sent = j + 1 < len(segments) and pass_between(segments[j], segments[j + 1], p, gap)
        if sent:
            arrived, _, receiver = segments[j + 1]
            flights[end:arrived] = True
            row["passes"] += 1
            events.append(dict(kind="pass", frame=arrived, actor=i, receiver=receiver))
        censor = end == n or sent or any(a <= t <= end + 3 for t in exits[i])
        row["eligible"] += int(end - a >= HZ or not censor)
        row["sustained"] += int(end - a >= HZ)
        handles(a, end, i, local_tip, local_puck, row, events, censor)
    for shot in attempts:
        row = people[shot["actor"]]
        row["attempts"] += 1
        row["targets"] += int(shot["target"])
        row["placed"] += int(shot["placed"])
        row["corners"] += int(shot["corner"])
        row["rangeTargets"] += int(shot["target"] and shot["depth"] >= 8.0)
        events.append(shot)
    result = dict(
        version=hockey.VERSION,
        frames=n,
        loose=int((current < 0).sum()),
        unresolved=int(((current < 0) & ~flights).sum()),
        skaters=people,
    )
    if details:
        result["events"] = sorted(events, key=lambda x: x["frame"])
    hockey.check(result, n, roles)
    return result


def from_game(frames, roles):
    """Use the replay pack's precision and sample clock on both sides of the comparison."""
    state = np.stack([v.b for v in frames[1:]])
    puck = np.stack([v.f[4:10] for v in frames[1:]])
    players = np.zeros((*state.shape[:2], 20), "f")
    players[:, :, :2] = state[:, :, [4, 6]]
    players[:, :, 2:4] = state[:, :, [11, 13]]
    players[:, :, 4:6] = body_axes(state)[1]
    players[:, :, 7:10] = blade(state)[0]
    players[:, :, 19] = state[:, :, 3]
    return track(np.rint(puck * 1000) / 1000, np.rint(players * 1000) / 1000, roles, details=True)
