"""Which checks actually leave time to respond? After-play audit, never an input."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse
import json

import numpy as np

from phl_brains.ctu import protocol, score
from . import recount, review, second

ROLES = ("carrier", "defender")


def clock(n):
    return np.cumsum([0] + [protocol.timing(j) for j in range(n)])


def phase(instant, read):
    if instant is None:
        return "none"
    if instant < read:
        return "past"
    return "next" if instant == read else "later"


def changes(readings, starts):
    if len(readings) != len(starts) - 1:
        raise ValueError("Wrong number of reads")
    if readings.shape[1] < 93:
        return []
    tag, _, step, altered = readings[:, 89:93].T
    use = (tag <= -11) & (tag >= -16) & (altered == 1)
    if not np.isin(step[use], np.arange(1, 7)).all():
        raise ValueError("Wrong pull position")
    # Each course may start with an unchanged wrist. Report its first
    # transmitted difference, not the earlier decision to consider it.
    first = {}
    for j in np.flatnonzero(use):
        origin = int(j + 1 - step[j])
        if origin < 0:
            raise ValueError("Negative pull origin")
        first.setdefault(origin, int(starts[j]))
    return list(first.values())


def response(t, owner, us, clean, starts, pulls):
    """Tick t is an outcome. A read at r includes only outcomes through r-1."""
    end = min(t + 100, len(owner))
    r = int(starts[np.searchsorted(starts, t, side="right")])
    clip = owner[t:end]
    theirs = np.flatnonzero(clip == 5 - us)
    back = int(theirs[0]) if len(theirs) else None
    limit = len(clip) if back is None else back
    got = review.bursts(clip[:limit] == us)
    if bool(clean) != any(b - a >= 50 for a, b in got):
        raise ValueError("Different takeaway")
    wait = duration = loss = None
    if len(got):
        a, z = map(int, got[0])
        wait = a
        duration = z - a
        loss = t + z if z < len(clip) else None
    # A changed request is applied before the first outcome of its
    # interval. Distinguish the first tick from having a full tick of lead.
    local = [x for x in pulls if t - 36 <= x <= t + 3]
    first = min(local) if local else None
    when = "none" if first is None else "lead" if first < t else "at" if first == t else "after"
    return dict(
        tick=t,
        read=r,
        elapsed=r - t,
        full=end == t + 100,
        clean=bool(clean),
        returnTick=back,
        wait=wait,
        duration=duration,
        loss=loss,
        phase=phase(loss, r),
        firstPull=first,
        pullTime=when,
    )


def check(path, record):
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        raw = f["ticks"]
        frames = [SimpleNamespace(f=v, b=u) for v, u in zip(f["f"], f["b"], strict=True)]
    b, h = score.samples(frames, raw)
    p = raw[:, 4:10]
    owner = score.custody(p, b, h)
    if len(owner) != record["ticks"]:
        raise ValueError("Different recording length")
    starts = clock(len(frames) - 1)
    out = []
    with np.load(path / "views.npz", allow_pickle=False) as v:
        for role in ROLES:
            us = (
                int(record["meta"]["carrier"])
                if role == "carrier"
                else 5 - int(record["meta"]["carrier"])
            )
            pulls = changes(v[f"read_{us // 5}"], starts)
            if review.bursts(owner == us).tolist() != record["events"][role]["control"]:
                raise ValueError("Control does not match")
            for item in record["events"][role]["hits"]:
                row = response(int(item["tick"]), owner, us, item["held"], starts, pulls)
                reason = "none"
                loss = row["loss"]
                if loss is not None:
                    reason = second.why(loss, us, owner, p, b, h)
                row.update(firstBreak=reason, role=role, slot=us, start=path.name, beaten=item["beaten"])
                out.append(row)
    return out


def breakdown(events):
    complete = [r for r in events if r["full"]]
    won = [r for r in complete if r["clean"]]
    gained = [r for r in complete if r["wait"] is not None]
    clashes = [r for r in gained if not r["clean"] and r["firstBreak"] == "simultaneous"]
    short = [r for r in events if not r["full"]]

    def summary(rows):
        return dict(
            n=len(rows),
            held=sum(r["clean"] for r in rows),
            back=sum(r["returnTick"] is not None for r in rows),
            byRead=dict(Counter(r["phase"] for r in rows)),
            byPull=dict(Counter(r["pullTime"] for r in rows)),
        )

    return dict(
        all=summary(events),
        complete=summary(complete),
        short=summary(short),
        wins=summary(won),
        gains=summary(gained),
        clashes=summary(clashes),
        clashRead={
            k: summary([r for r in clashes if r["phase"] == k]) for k in ("past", "next", "later")
        },
        pull={
            k: summary([r for r in events if r["pullTime"] == k])
            for k in ("lead", "at", "after", "none")
        },
    )


def report(source, records, name):
    if name not in recount.EXCHANGE:
        raise ValueError("Use exchange tapes")
    book = json.loads((records / (name + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, name)
    rows = [r for k, rec in book.items() for r in check(source / name / k, rec)]
    totals = {}
    for role in ROLES:
        subset = [r for r in rows if r["role"] == role]
        scores = [v[role] for v in book.values()]
        totals[role] = dict(
            shifts=len(book),
            noHit=len(book) - len({r["start"] for r in subset}),
            gf=sum(v["gf"] for v in scores),
            ga=sum(v["ga"] for v in scores),
            **breakdown(subset),
        )
        z = totals[role]
        print(name, role, z["gf"], z["ga"], len(subset), z["complete"]["held"], z["clashes"], flush=True)
    return dict(summary=totals, events=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "records", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=False)
    for name in a.names:
        recount.write(a.out, name + ".json", report(a.source, a.records, name))
