"""Follow a direct check through the first secured hold. No player inputs or league scores change."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import geometry as g, score
from research.mentor.outcomes import stretches

from . import firstread, recount, regains, review, second

FIELDS = (
    "held sustained free breakout withGap short shortHold shortExit beaten clear returned returnedFirst"
).split()


def follow(owner, us, hit, open_stride, distance):
    """All arguments in physics ticks and metres. Credit the very same possession only."""
    t = hit["tick"]
    n = len(owner)
    if (
        us not in (0, 5)
        or not (8 <= t <= n - 15)
        or not (owner[t - 8 : t] == 5 - us).all()
        or (owner[t : t + 15] == 5 - us).any()
        or len(open_stride) != n
        or len(distance) != n
        or not np.isfinite(distance).all()
    ):
        raise ValueError("Invalid challenge or clock")
    back = regains.first(owner, t, 5 - us)
    own = regains.first(owner, t, us)
    stop = min(n, t + 100)
    returned = 0 <= back < stop
    limit = back if returned else stop
    holds = review.bursts(owner[t:limit] == us)
    good = [int(t + a) for a, z in holds if z - a >= 50]
    if bool(good) != hit["held"]:
        raise ValueError("Clean win disagrees with the review")
    out = dict(
        tick=t,
        held=bool(good),
        beaten=hit["beaten"],
        short=t + 100 > n,
        returned=returned,
        returnedFirst=returned and (own < 0 or back < own),
        clear=hit["beaten"] and hit["separated"] and not good and not returned and t + 100 <= n,
        first=own if 0 <= own < limit else None,
        regained=back if returned else None,
        start=None,
        end=None,
        sustained=False,
        free=False,
        breakout=False,
        withGap=False,
        shortHold=False,
        shortExit=False,
        stride=None,
        breakoutAt=None,
    )
    if not good:
        return out
    a = good[0]
    z = a + int(np.argmax(np.r_[owner[a:] != us, True]))
    end = min(z, a + 200)
    free = stretches(open_stride[a:end], 25)
    progress = distance[a] - distance[a:end]
    win = free & (progress >= 2.0)
    # Sensitivity only. A loose interval does not count toward the open stride.
    check = slice(a, a + 200)
    control = owner[check]
    valid = (np.cumsum(control < 0) <= 15) & (np.cumsum(control == 5 - us) == 0)
    stride = stretches(open_stride[check] & valid & (control == us), 25)
    with_gap = (stride & (distance[a] - distance[check] >= 2.0)).any()
    return dict(
        out,
        start=a,
        end=z,
        sustained=z - a >= 100,
        free=bool(free.any()),
        breakout=bool(win.any()),
        withGap=bool(with_gap),
        shortHold=z == n and n - a < 100,
        shortExit=z == n and n - a < 200,
        stride=int(a + free.argmax()) if free.any() else None,
        breakoutAt=int(a + win.argmax()) if win.any() else None,
    )


def skating(b, h, puck, owner, us):
    """Use the review's speed, pressure and push definitions, in either direction."""
    other = 5 - us
    pulse = (h[:, us, 0] > 0.5) & (h[:, us, 1] > 0.003)
    pinned = stretches((owner == us) & pulse, 50)
    fast = g.length(g.flat(b[:, us, 11:14])) >= 4
    body = g.flat(b[:, us, 4:7])
    gap = g.length(g.blade(b[:, other])[0] - puck[:, :3])
    free = (gap > 1.25) & (g.length(body - g.flat(b[:, other, 4:7])) >= 3.0)
    net = np.array([0.0, g.NET if us == 0 else -g.NET])
    return fast & free & ~pinned, g.length(body - net)


def shift(path, record):
    if json.loads((path / "duel.json").read_bytes()) != record["meta"]:
        raise ValueError("Wrong duel")
    if not any(record["events"][role]["hits"] for role in firstread.ROLES):
        return
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        ticks = f["ticks"]
        frames = [SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)]
    b, h = score.samples(frames, ticks)
    puck = ticks[:, 4:10]
    owner = score.custody(puck, b, h)
    ref = regains.clocks(record)
    if record["meta"]["carrier"] == 5:
        ref = np.where(ref >= 0, 5 - ref, ref)
    if not np.array_equal(owner, ref):
        raise ValueError("Mismatched possession record")
    with np.load(path / "views.npz", allow_pickle=False) as f:
        reads = [f["read_0"], f["read_1"]]
    for role in firstread.ROLES:
        i = record["meta"]["carrier"]
        us = i if role == "carrier" else 5 - i
        seat = us // 5
        logs = firstread.read_pair(reads[seat], reads[1 - seat], len(owner))
        stride, dist = skating(b, h, puck, owner, us)
        for hit in record["events"][role]["hits"]:
            row = follow(owner, us, hit, stride, dist)
            read = next(firstread.views(owner, us, hit, logs))
            lost = None
            if row["first"] is not None:
                a = row["first"]
                z = a + int(np.argmax(np.r_[owner[a:] != us, True]))
                lost = second.why(z, us, owner, puck, b, h)
            yield dict(
                row,
                key=path.name,
                role=role,
                us=us,
                firstLoss=lost,
                endOfHold=second.why(row["end"], us, owner, puck, b, h) if row["held"] else None,
                read=read["checker"],
                truth=read["truth"],
                pressing=read["checkerPress"],
            )


def tally(book, rows, role):
    hits = [r for r in rows if r["role"] == role]
    stats = {
        k: sum(r[role][k] for r in book.values())
        for k in "control moving skating attackingTime moves kept flicks targets gf ga direct strip disruptions".split()
    }
    stats["loose"] = sum(r["ticks"] for r in book.values()) - stats["control"] - stats["attackingTime"]
    events = {k: sum(int(r[k]) for r in hits) for k in FIELDS}
    shifts = {k: len({r["key"] for r in hits if r[k]}) for k in FIELDS}
    if (
        stats["strip"] != shifts["held"]
        or stats["direct"] != len({r["key"] for r in hits})
        or stats["disruptions"] != len(hits)
    ):
        raise ValueError("Wrong event counts")
    first = [r for r in hits if r["first"] is not None and not r["held"]]
    now = [r for r in hits if r["truth"] == "checker"]
    return dict(
        starts=len(book),
        whole=stats,
        events=events,
        shifts=shifts,
        firstLoss=Counter(r["firstLoss"] for r in first),
        endOfHold=Counter(r["endOfHold"] for r in hits if r["held"] and not r["breakout"]),
        earlyControl=len(now),
        keptPressing=sum(r["pressing"] for r in now),
        readOwn=sum(r["read"] == "checker" for r in now),
    )


def audit(root, records, tag):
    games = recount.EXCHANGE | recount.SLOT | recount.LONG_SHIFT
    if tag not in games:
        raise ValueError("Use a registered exchange, slot or long shift series")
    book = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, tag)
    if any(r["meta"]["players"] != games[tag] for r in book.values()):
        raise ValueError("Wrong players")
    rows = [x for key, r in sorted(book.items()) for x in shift(root / tag / key, r)]
    summary = {role: tally(book, rows, role) for role in firstread.ROLES}
    return dict(tag=tag, summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("tag")
    a = parser.parse_args()
    report = audit(a.root, a.records, a.tag)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False)
    print(json.dumps(report["summary"]))
