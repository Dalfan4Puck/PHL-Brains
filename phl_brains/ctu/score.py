"""Diagnostic counters from actual 100 Hz physics. Goals decide the score."""

import numpy as np

from . import finish, possession, release
from .geometry import blade, flat, length
from .protocol import timing


def custody(f, b, h):
    """Conservative control proxy after a single skater touches the puck."""
    tap = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    obstruction = (h[..., 6:8] > 0).any((1, 2))
    t = np.arange(len(f))
    last = np.maximum.accumulate(np.where(obstruction | tap.any(1), t, -100))
    ix = last.clip(0)
    j = tap[ix].argmax(1)
    skater = (b[0, :, 0] != 0) & (b[0, :, 2] == 0)
    current = b[t, j]
    gap = length(blade(current)[0] - f[:, :3])
    slip = length(flat(current[:, 11:14] - f[:, 3:6]))
    clean = (last >= 0) & (t - last <= 30) & (tap[ix].sum(1) == 1) & ~obstruction[ix]
    held = clean & skater[j] & (gap < 0.88) & (slip < 8.0) & (current[:, 3] < 0.5) & (f[:, 1] < 0.5)
    return np.where(held, j, -1)


def samples(frames, raw):
    ends = np.cumsum([timing(t) for t in range(len(frames) - 1)]) - 1
    if raw.shape != (ends[-1] + 1, 623) or not np.isfinite(raw).all():
        raise ValueError("Native clock mismatch")
    data = raw[:, 19:619].reshape(-1, 10, 60)
    b = data[:, :, :48]
    if not np.array_equal(b[ends], np.stack([v.b for v in frames[1:]])) or not np.array_equal(
        raw[ends, 4:12], np.stack([v.f[4:12] for v in frames[1:]])
    ):
        raise ValueError("Misaligned observation and physics streams")
    c = data[:, :, 50:58]
    delta = np.diff(c, axis=0, prepend=np.zeros_like(c[:1]))
    starts = np.r_[0, ends[:-1] + 1]
    delta[starts] = c[starts]
    if delta.min() < -0.0001:
        raise ValueError("Negative physical event count")
    return b, delta.clip(0.0)


def shots(initial, raw, b, h):
    # Only the last impulse can start a release. Require 80 ms without
    # another player, stick or goalie contact. A goal always counts even
    # when no clean release preceded it.
    hits = h[..., 1] > 0.002
    touched = hits | (h[..., 0] > 0) | (h[..., 6] > 0) | (h[..., 7] > 0)
    count = touched.sum(1)
    total = count.cumsum()
    k = np.flatnonzero((hits & (b[0, :, 2] == 0)).any(1) & (count == 1))
    k = k[k + 8 < len(raw)]
    k = k[total[k] == total[k + 8]]
    if not len(k):
        return []
    actor = hits[k].argmax(1)
    where = k[:, None] + np.arange(-13, 9)
    r = where.clip(0)
    idx = actor[:, None]
    q = np.zeros((len(k), 22, 76), "f")
    q[..., :12] = raw[r, :12]
    q[..., 12:60] = b[r, idx]
    q[..., 58] = h[r, idx, 1]
    row, col = np.nonzero(where < 0)
    q[row, col, :12] = initial.f
    q[row, col, 12:60] = initial.b[actor[row]]
    q[row, col, 58] = 0.0
    desc = release.describe(q)
    good = (desc["time"] == 16) & desc["strong"]
    return [
        dict(
            event="release",
            tick=int(k[i]),
            actor=int(actor[i]),
            speed=round(float(length(flat(desc["velocity"][i]))), 3),
            depth=round(float(desc["depth"][i]), 3),
            toward=bool(desc["towards"][i]),
            distant=bool(desc["towards"][i] and desc["depth"][i] >= 8.0),
        )
        for i in np.flatnonzero(good)
    ]


def transfers(p, b, h, owner):
    """Clean teammate-to-teammate changes of control, including incidental ones."""
    events = []
    contact = (h[:, :, 0] > 0) | (h[:, :, 6:] > 0).any(-1)
    current = np.flatnonzero(owner >= 0)
    for t, u in zip(current[:-1], current[1:]):
        i, j = owner[t], owner[u]
        if i == j or u - t > 200 or b[0, i, 0] != b[0, j, 0]:
            continue
        if length(flat(p[u, :3] - p[t, :3])) < 2.0:
            continue
        if contact[t + 1 : u + 1, b[0, :, 0] != b[0, i, 0]].any():
            continue
        events.append(dict(event="transfer", tick=int(u), actor=int(i), receiver=int(j)))
    return events


def measure(frames, raw):
    b, h = samples(frames, raw)
    p = raw[:, 4:10]
    owner = custody(p, b, h)
    events = shots(frames[0], raw, b, h) + transfers(p, b, h, owner)
    attempts = list(finish.attempts(raw, b, h))
    events.extend(attempts)
    habits, carries = possession.summarize(raw, b, h, owner, events)
    metrics = []
    for i in range(10):
        contact = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.001)
        taps = np.flatnonzero(contact & ~np.r_[False, contact[:-1]])
        hits = [e for e in events if e["event"] == "release" and e["actor"] == i]
        aimed = [e for e in attempts if e["actor"] == i]
        targets = [e for e in aimed if e["onTarget"]]
        metrics.append(
            dict(
                shots=len(aimed),
                targets=len(targets),
                placed=sum(e["placed"] for e in targets),
                corners=sum(e["corner"] for e in targets),
                longTargets=sum(e["distant"] for e in targets),
                keeperTargets=sum(e["result"] == "keeper" for e in targets),
                **habits[i],
                contacts=len(taps),
                controlTicks=int((owner == i).sum()),
                backhandTicks=int((contact & (h[:, i, 4] > 0)).sum()),
                forehandTicks=int((contact & (h[:, i, 5] > 0)).sum()),
                wallTicks=int((h[:, i, 2] > 0).sum()),
                netTicks=int((h[:, i, 3] > 0).sum()),
                sprintTicks=int((b[:, i, 19] > 0.5).sum()),
                releases=len(hits),
                toward=sum(e["toward"] for e in hits),
                distant=sum(e["distant"] for e in hits),
                transfers=sum(e["actor"] == i and e["event"] == "transfer" for e in events),
            )
        )
    return metrics, sorted(events + carries, key=lambda item: item["tick"])
