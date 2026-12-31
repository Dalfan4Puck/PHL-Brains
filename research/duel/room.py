"""Decompose a pressured carry into relative puck motion, skating and checker movement."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from phl_brains.ctu import geometry as g, score
from . import review


def change(now, then, body_now, body_then, frame_now, frame_then, away):
    """Transport the point with the skater, then measure the residual in metres."""
    carried = body_then + (now - body_now) @ frame_now.T @ frame_then
    return float((carried - now) @ away), float((then - carried) @ away)


def windows(ours, gap, ok):
    """One chance per unbroken carry, regardless of the result of the check."""
    i = np.arange(len(gap))
    closing = (i >= 15) & (gap[np.maximum(i - 15, 0)] - gap >= 0.30)
    risk = (gap <= 1.8) & (closing | (gap < 1.15)) & ok
    for a, b in review.bursts(ours):
        t = np.flatnonzero(risk[a + 7 : b])
        if not len(t):
            continue
        yield int(a + 7 + t[0]), int(b)


def stage(b, h, puck, owner, i, events):
    j = 5 - i
    center = g.flat(b[:, i, 4:7])
    speed = g.flat(b[:, i, 11:14])
    right, forward = g.body_axes(b[:, i])
    orientation = np.stack([right, forward], axis=1)
    disk = g.flat(puck[:, :3])
    blade = g.flat(g.blade(b[:, i])[0])
    checker = g.blade(b[:, j])[0]
    other = g.flat(checker)
    contact = (h[:, j, 0] > 0.5) & (h[:, j, 1] > 0.003)
    behind = g.flat(b[:, j, 4:7])
    goal = np.array([0, (1 if i == 0 else -1) * g.NET])
    line = g.unit(goal - center)
    rush = (((center - behind) * line).sum(1) > 0.65) & ((speed * line).sum(1) > 2.7)
    gap = g.length(disk - other)
    ok = (
        (puck[:, 1] < 0.24)
        & (checker[:, 1] <= 0.60)
        & (g.length(speed) > 2.6)
        & (b[:, i, 3] < 0.5)
        & (gap > 0.01)
    )
    hits = {e["tick"]: e for e in events}
    for t, end in windows(owner == i, gap, ok):
        u = t + 25
        kept = end > u
        out = min(end, t + 25, len(gap) - 1)
        check = hits.get(end) if end <= u else None
        row = dict(
            at=t,
            until=end,
            initial=float(gap[t]),
            late=bool(rush[t]),
            short=u >= len(gap),
            kept=kept,
            touch=bool(contact[t + 1 : out + 1].any()),
            direct=check is not None,
            strip=bool(check and check["held"]),
        )
        if not kept:
            yield row
            continue
        away = g.unit(disk[t] - other[t])

        def parts(v):
            return change(v[t], v[u], center[t], center[u], orientation[t], orientation[u], away)

        body, hand = parts(disk)
        _, reach = parts(blade)
        rival = float((other[t] - other[u]) @ away)
        opened = float(gap[u] - gap[t])
        gained = opened >= 0.30
        yield dict(
            **row,
            body=body,
            puck=hand,
            blade=reach,
            rival=rival,
            gap=opened,
            opened=gained,
            handExit=gained and min(hand, reach) >= 0.24,
            bodyExit=gained and body >= 0.24,
        )


def records(folder, row):
    with np.load(folder / "tape.npz", allow_pickle=False) as data:
        t = data["ticks"]
        b, h = score.samples(
            [SimpleNamespace(b=x, f=y) for x, y in zip(data["b"], data["f"], strict=True)], t
        )
    if json.loads((folder / "duel.json").read_bytes()) != row["meta"] or row["ticks"] != len(t):
        raise ValueError("Wrong game")
    p = t[:, 4:10]
    o = score.custody(p, b, h)
    c = row["meta"]["carrier"]
    result = {}
    for role, rival, i in (("carrier", "defender", c), ("defender", "carrier", 5 - c)):
        if (o == i).sum() != row[role]["control"]:
            raise ValueError("Disagreement about possession")
        result[role] = list(stage(b, h, p, o, i, row["events"][rival]["hits"]))
    return result


def total(rows):
    def count(x):
        return {
            k: sum(bool(v.get(k, False)) for v in x)
            for k in ("short", "touch", "direct", "strip", "kept", "opened", "handExit", "bodyExit")
        }

    return dict(windows=len(rows), **count(rows))


def report(root, folder, tag):
    schedule = json.loads((folder / (tag + "All.json")).read_bytes())["byStart"]
    plays = {k: records(root / tag / k, row) for k, row in schedule.items()}
    groups = {}
    for role in ("carrier", "defender"):
        v = [s for match in plays.values() for s in match[role]]
        goals = Counter()
        for r in schedule.values():
            goals.update({k: r[role][k] for k in ("gf", "ga")})
        group = total(v)
        group.update(
            n=len(plays),
            **goals,
            late=total([s for s in v if s["late"]]),
            starts=sum(any(x.get("handExit") for x in a[role]) for a in plays.values()),
        )
        groups[role] = group
    return dict(summary=groups, starts=plays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "scores", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("sets", nargs="+")
    a = p.parse_args()
    book = {}
    for tag in a.sets:
        if not tag.isalnum():
            raise ValueError("Use the name of a recording")
        book[tag] = report(a.root, a.scores, tag)
        print(tag, json.dumps(book[tag]["summary"]), flush=True)
    with a.out.open("x") as f:
        json.dump(book, f, allow_nan=False)
