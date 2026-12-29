"""Evaluate what happens *after* a player wins the puck.

These are physical measurements for review, never inputs, labels given to
a contestant, rewards added to goals, or commands to execute on the ice.
"""

import numpy as np

from .geometry import blade, body_axes, flat, length, vector

CONFIRM = 8
BRIDGE = 25
RETENTION = 100
FOLLOW = 30
EXCURSION = 0.45


def runs(owner, contacts, gap):
    """Return [start, end) spells. A brief uncontested bobble can be recovered."""
    ticks = np.flatnonzero(owner >= 0)
    if not len(ticks):
        return []
    pieces = []
    start = last = int(ticks[0])
    for current in ticks[1:]:
        now = int(current)
        actor = int(owner[last])
        together = actor == owner[now] and now - last - 1 <= BRIDGE
        if together and now > last + 1:
            between = contacts[last + 1 : now + 1]
            together = (
                not between[:, :actor].any()
                and not between[:, actor + 1 :].any()
                and gap[last + 1 : now, actor].max() <= 1.75
            )
        if not together:
            pieces.append((start, last + 1, actor))
            start = now
        last = now
    pieces.append((start, last + 1, int(owner[last])))
    # Eight consecutive control samples prevent a single bounce from creating
    # a giveaway, a successful recovery or a new possession.
    result = []
    for a, b, i in pieces:
        confirmed = np.convolve((owner[a:b] == i).astype(int), np.ones(CONFIRM, int), "valid")
        ok = np.flatnonzero(confirmed == CONFIRM)
        if len(ok):
            result.append((a + int(ok[0]), b, i))
    return result


def pressure(p, b, tip):
    """A defender can threaten a carrier with the body or the blade."""
    out = np.zeros(b.shape[:2], bool)
    for first, other in ((0, 5), (5, 0)):
        defenders = np.arange(other, other + 5)
        defenders = defenders[b[0, defenders, 0] != 0]
        if not len(defenders):
            continue
        distance = length(p[:, None, :3] - tip[:, defenders]).min(1)
        for i in range(first, first + 5):
            bodies = length(flat(b[:, defenders, 4:7]) - flat(b[:, i, 4:7])[:, None])
            out[:, i] = (distance < 1.25) | (bodies.min(1) < 3.0)
    return out


def outcome(spells, j, raw, contacts, shots, gap):
    """Separate exits to teammates and shots from uncontested losses."""
    start, end, i = spells[j]
    side = 1 if i < 5 else -1
    nxt = spells[j + 1] if j + 1 < len(spells) else None
    limit = min(len(raw), end + 200, nxt[0] + 1 if nxt else len(raw))
    rival = slice(5, 10) if i < 5 else slice(0, 5)
    # Horizontal slip can exceed the control threshold during a wind-up.
    # Follow a release only while the puck stays within reach and no other
    # player intervenes. A later rebound belongs to a different play.
    for event in shots:
        t = event["tick"]
        if event["actor"] != i or not event.get("toward", True) or not start <= t < min(end + 50, limit):
            continue
        window = contacts[end : t + 1]
        if (
            not window[:, :i].any()
            and not window[:, i + 1 :].any()
            and not (gap[end : t + 1, i] > 1.75).any()
        ):
            return "shot"
    if (raw[end - 1 : limit, 11] == side).any():
        return "goal"
    if nxt and nxt[0] < limit:
        if (nxt[2] < 5) != (i < 5):
            return "turnover"
        if nxt[2] != i and not contacts[end - 1 : limit, rival].any():
            return "handoff"
        return "loose"
    if end + 200 > len(raw) and not raw[-1, 11]:
        return "cutoff"
    return "loose"


def summarize(raw, b, h, owner, events):
    p = raw[:, 4:10]
    tip = blade(b)[0]
    offset = vector(flat(tip - b[:, :, 4:7]), *body_axes(b))
    disk = vector(flat(p[:, None, :3] - b[:, :, 4:7]), *body_axes(b))
    gap = length(tip - p[:, None, :3])
    pressed = pressure(p, b, tip)
    speed = length(flat(b[:, :, 11:14]))
    touch = ((h[:, :, 0] > 0) & (h[:, :, 1] > 0.001)) | (h[:, :, 6:8] > 0).any(2)
    spells = runs(owner, touch, gap)
    shots = [e for e in events if e["event"] in ("release", "shot")]
    metrics = []
    for i in range(10):
        has = owner == i
        metrics.append(
            dict(
                carries=0,
                retentionChances=0,
                retained=0,
                turnovers=0,
                exits=0,
                longestTicks=0,
                pressureChances=0,
                pressureRetained=0,
                pressureTicks=int((has & pressed[:, i]).sum()),
                movingTicks=int((has & (speed[:, i] >= 4.0)).sum()),
                moves=0,
                keptMoves=0,
                pressuredMoves=0,
                keptPressuredMoves=0,
                longestSequence=0,
            )
        )
    records = []
    for j, (a, end, i) in enumerate(spells):
        row = metrics[i]
        finish = outcome(spells, j, raw, touch, shots, gap)
        release = finish in ("handoff", "shot", "goal")
        row["carries"] += 1
        row["longestTicks"] = max(row["longestTicks"], end - a)
        row["turnovers"] += int(finish == "turnover")
        row["exits"] += int(release)
        # Treat truncation, a quick shot and a clean pass as separate outcomes.
        # They have no effect on the one-second retention denominator.
        held = end - a >= RETENTION and (owner[a : a + RETENTION] == i).sum() >= 60
        exposed = bool(pressed[a : a + CONFIRM, i].any())
        if held or (not release and finish != "cutoff"):
            row["retentionChances"] += 1
            row["retained"] += int(held)
            row["pressureChances"] += int(exposed)
            row["pressureRetained"] += int(held and exposed)
        records.append(dict(event="carry", tick=a, actor=i, end=end, pressure=exposed, outcome=finish))
        # A move is a substantial displacement of the working blade relative
        # to the skater. Any direction is valid. Input jitter and skating
        # with a stationary wrist cannot manufacture a long sequence.
        mark = a
        chain = 0
        prev = None
        for t in range(a + 12, end):
            if t - mark < 12 or owner[t] != i:
                continue
            if t - mark > 60:
                mark = t - 60
                prev = None
            path = offset[t, i] - offset[mark, i]
            distance = length(path)
            if distance < EXCURSION:
                continue
            direction = path / distance
            if (disk[t, i] - disk[mark, i]) @ direction < 0.22:
                continue
            mark = t
            if prev is not None and prev @ direction > 0.5:
                continue
            prev = direction
            kept = t + FOLLOW <= end and (owner[t : t + FOLLOW] == i).sum() >= FOLLOW // 2
            if t + FOLLOW > end and (release or finish == "cutoff"):
                break
            pressured = bool(pressed[t, i])
            row["moves"] += 1
            row["keptMoves"] += int(kept)
            row["pressuredMoves"] += int(pressured)
            row["keptPressuredMoves"] += int(kept and pressured)
            chain = (chain + 1) if kept else 0
            row["longestSequence"] = max(row["longestSequence"], chain)
            records.append(dict(event="handle", tick=t, actor=i, pressure=pressured, kept=bool(kept)))
    return metrics, records
