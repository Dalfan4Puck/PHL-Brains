"""Match every dropped hold to the picture available when the skater chose a response."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import firstread, recount, regains

MIN_HOLD = 30
WINDOW = 100


def drops(owner, us, seen, estimates):
    """One row per continuous hold of at least 0.30 s which ended before play stopped."""
    if us not in (0, 5) or not np.isin(owner, (-1, 0, 5)).all() or owner.ndim != 1:
        raise ValueError("Invalid ownership")
    if (
        len(seen) == 0
        or seen[-1] >= len(owner)
        or seen[0] < 0
        or (np.diff(seen) <= 0).any()
        or estimates.shape != (len(seen), 3)
        or not np.isfinite(estimates).all()
        or not np.allclose(estimates.sum(-1), 1.0)
        or (estimates < 0).any()
    ):
        raise ValueError("Invalid observation clock or probabilities")
    reading = estimates.argmax(axis=1)
    starts, ends = np.flatnonzero(np.diff(np.r_[False, owner == us, False])).reshape(-1, 2).T
    for a, t in zip(starts, ends, strict=True):
        if t - a < MIN_HOLD or t == len(owner):
            continue
        # The command already in flight only saw the last completed picture before t.
        j = int(np.searchsorted(seen, t))
        if not j:
            raise ValueError("Missing picture before a loss")
        remain = owner[t : t + WINDOW]
        nonempty = np.flatnonzero(remain >= 0)
        first = int(nonempty[0]) if nonempty.size else None
        regained = np.flatnonzero(remain == us)
        back = int(regained[0]) if regained.size else len(remain)
        next_owner = (
            ("self" if remain[first] == us else "rival")
            if first is not None
            else ("loose" if len(remain) == WINDOW else "truncated")
        )
        row = dict(
            start=int(a),
            tick=int(t),
            prior=int(seen[j - 1]),
            priorSelf=bool(reading[j - 1] == 1),
            priorHigh=bool(estimates[j - 1, 1] >= 0.95),
            nextOwner=next_owner,
            nextTick=first,
            initial="loose" if owner[t] < 0 else "rival",
        )
        if j == len(seen) or seen[j] >= t + back:
            yield dict(**row, status="returned" if back < len(remain) else "ended")
            continue
        truth = 0 if owner[seen[j]] < 0 else 2
        missed = reading[j] == 1
        # Extra ticks only count while the player still reads ownership after receiving
        # evidence of the drop. Discard time already spent on the previous command.
        k = j
        while k < len(seen) and seen[k] < t + back and reading[k] == 1:
            k += 1
        until = min(int(seen[k]) if k < len(seen) else len(owner) - 1, int(t) + back - 1)
        stale = until - int(seen[j]) if missed else 0
        # Count which skater regains first, separately from the guess of how it happened.
        contested = first is not None and first + int(t) <= until and next_owner == "rival"
        yield dict(
            **row,
            status="read",
            seen=int(seen[j]),
            decision=int(seen[j]) + 1,
            right=bool(reading[j] == truth),
            missed=bool(missed),
            stale=stale,
            high=bool(estimates[j, 1] >= 0.95),
            rivalBeforeCorrection=bool(missed and contested),
        )


def summary(rows):
    full = [x for x in rows if x["status"] == "read"]
    return dict(
        drops=len(rows),
        priorSelf=sum(x["priorSelf"] for x in rows),
        priorHigh=sum(x["priorHigh"] for x in rows),
        status=Counter(x["status"] for x in rows),
        right=sum(x["right"] for x in full),
        missed=sum(x["missed"] for x in full),
        high=sum(x["high"] for x in full),
        stale=sum(x["stale"] for x in full),
        stale100=sum(x["stale"] >= 10 for x in full),
        before=sum(x["rivalBeforeCorrection"] for x in full),
        first=Counter(x["nextOwner"] for x in full),
        nextWhenMissed=Counter(x["nextOwner"] for x in full if x["missed"]),
        nextWhenRead=Counter(x["nextOwner"] for x in full if not x["missed"]),
    )


def collect(root, folder, tag, role):
    book = json.loads((folder / (tag + "All.json")).read_bytes())["byStart"]
    recount.check_set(book, tag)
    us = 5 * firstread.ROLES.index(role)
    out = []
    for key, record in sorted(book.items()):
        path = root / tag / key
        if json.loads((path / "duel.json").read_bytes()) != record["meta"]:
            raise ValueError("Wrong player")
        owner = regains.clocks(record)
        slot = int(record["meta"]["carrier"] != us)
        with np.load(path / "views.npz", allow_pickle=False) as f:
            seen, prob, *_ = firstread.read_pair(
                f["read_" + str(slot)], f["read_" + str(1 - slot)], len(owner)
            )
        for row in drops(owner, us, seen, prob):
            out.append(dict(key=key, **row))
    return dict(summary=summary(out), rows=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("trials", nargs="+", help="trial and starting role separated by a slash")
    a = p.parse_args()
    result = {}
    for trial in a.trials:
        tag, role = trial.split("/")
        if trial in result or role not in firstread.ROLES or tag not in recount.PLAYERS:
            raise ValueError("Invalid player")
        result[trial] = collect(a.root, a.records, tag, role)
        print(trial, result[trial]["summary"])
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
