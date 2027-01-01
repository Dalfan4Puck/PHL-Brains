"""Follow a changed wrist through the whole next possession, including plays cut short."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import score, geometry
from . import compare, crossover, lineplay, recount, replyclock, review


INTERVALS = ((0, 10), (10, 30), (30, 40), (40, 100), (100, 200))
SERIES = {
    "Y": ("fullswing", "carrier"),
    "Z": ("offcheck", "defender"),
    "AD": ("instride", "carrier"),
    "AE": ("chaseout", "defender"),
    "AJ": ("seize", "defender"),
}


def selected(read, n, *, follow=False):
    if read.ndim != 2 or read.shape[1] < 93 or not 0 <= n < len(read):
        raise ValueError("Missing wrist reading")
    action, quality, step, changed = read[n, 89:93]
    start, count, length = (0, 6, 6) if follow else (-20, 15, 12)
    i = int(start - action)
    if (
        changed != 1
        or i not in range(1, count + 1)
        or action != start - i
        or step not in range(1, length + 1)
    ):
        raise ValueError("Unexpected source of changed command")
    return dict(action=i, gain=float(quality), step=int(step), belief=read[n, :3].tolist())


def rates(samples, t):
    if not 0 <= t < len(samples["own"]) or any(len(a) != len(samples["own"]) for a in samples.values()):
        raise ValueError("Invalid interval")
    rows = {}
    for start, end in INTERVALS:
        sel = slice(t + start, t + end)
        v = {k: int(a[sel].sum()) for k, a in samples.items()}
        n = len(samples["own"][sel])
        gap = n - v["own"] - v["rival"]
        if gap < 0 or v["moving"] > v["own"] or v["skating"] > v["moving"]:
            raise ValueError("Invalid ownership")
        rows[str(start)] = {
            **v,
            "ticks": n,
            "full": int(n == end - start),
            "loose": gap,
            "margin": v["own"] - v["rival"],
        }
    return rows


def readout(path, row, slot, step, t, role):
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        frames = [SimpleNamespace(b=b, f=u) for b, u in zip(f["b"], f["f"], strict=True)]
        raw = f["ticks"]
        commands = f["commands"]
    if len(raw) != row["ticks"] or t != replyclock.clock(len(commands))[step]:
        raise ValueError("Wrong outcome clock")
    b, h = score.samples(frames, raw)
    p = raw[:, 4:10]
    label = score.custody(p, b, h)
    mine = label == slot
    rival = label == 5 - slot
    if review.bursts(mine).tolist() != row["events"][role]["control"]:
        raise ValueError("Control changed")
    me = b[:, slot]
    contact = (h[:, slot, 0] > 0.5) & (h[:, slot, 1] > 0.003)
    other = (h[:, 5 - slot, 0] > 0.5) & (h[:, 5 - slot, 1] > 0.003)
    moving = mine & (geometry.length(geometry.flat(me[:, 11:14])) >= 4)
    pinned = review.stretches(mine & contact, 50)
    distance = geometry.length(geometry.flat(me[:, 4:7] - p[:, :3]))
    blade = geometry.length(geometry.blade(me)[0] - p[:, :3])
    speed = geometry.length(geometry.flat(me[:, 11:14] - p[:, 3:6]))
    samples = dict(
        own=mine,
        rival=rival,
        moving=moving,
        skating=moving & ~pinned,
        race=(~mine) & (distance >= 3),
        away=blade >= 0.88,
        runaway=(~mine) & (speed >= 8),
        touches=contact,
        contested=contact & other,
    )
    return rates(samples, t), commands[step, slot]


def first_change(path_a, path_b, a, b, side, line):
    if int(line["early"]) or line["earliestDifferentCommand"] == "":
        return None
    seat = a["meta"]["carrier"] ^ (5 * int(side == "defender"))
    index = int(line["earliestDifferentCommand"])
    t = int(line["earliestPossibleTick"])
    if str(seat) != line["changedSeats"] or int(line["identicalPhysicsTicks"]) < t:
        raise ValueError("Unpaired wrist")
    with np.load(path_b / "views.npz", allow_pickle=False) as f:
        read = selected(f[f"read_{seat // 5}"], index, follow=b["meta"]["players"][1] == recount.SEIZE)
    before, x = readout(path_a, a, seat, index, t, side)
    after, y = readout(path_b, b, seat, index, t, side)
    if (
        not np.array_equal(x[:5], y[:5])
        or not np.array_equal(x[8:], y[8:])
        or np.array_equal(x[5:8], y[5:8])
    ):
        raise ValueError("Different inputs besides wrist")
    return dict(
        tick=t,
        side=side,
        seat=seat,
        index=index,
        previous=lineplay.previous_owner(a, side, t),
        start=line["pair"],
        read=read,
        before=before,
        after=after,
    )


def windows(records):
    values = {}
    for start, _ in INTERVALS:
        tag = str(start)
        values[tag] = {}
        for name in ("before", "after"):
            v = [r[name][tag] for r in records]
            values[tag][name] = {k: sum(u[k] for u in v) for k in (v[0] if v else [])}
    return values


def directions(plays, old, new, role):
    """Whole-shift associations, conditional on the first changed wrist command.

    Each shift contributes to one group per partition. The action was selected
    from the situation, so these differences do not identify the best action.
    """
    records = list(plays)
    fields = crossover.FIELDS
    if not records:
        return {}
    if not set(records) <= set(old) & set(new):
        raise ValueError("No matching shifts for these inputs")
    pair = crossover.outcomes([old, new], records, role)
    delta = pair[:, 1] - pair[:, 0]

    def summarize(field):
        cells = {}
        for i, k in enumerate(records):
            value = str(field(plays[k]))
            cells.setdefault(value, []).append(i)
        return {
            tag: dict(n=len(ids), change=dict(zip(fields, delta[ids].sum(0).tolist(), strict=True)))
            for tag, ids in cells.items()
        }

    return dict(
        action=summarize(lambda p: p["read"]["action"]), previous=summarize(lambda p: p["previous"])
    )


def report(source, folder, letter):
    tag = "exchange" + letter
    log, role = SERIES[letter]

    def read(label):
        q = json.loads((folder / (label + "All.json")).read_bytes())["byStart"]
        recount.check_set(q, label)
        return q

    base = "exchangeQ" if letter == "AJ" else "exchangeA"
    old, new = read(base), read(tag)
    keys, _ = compare.pairs(old, new)
    flags = crossover.read_flags(folder, log, old)
    plays = {}
    with (folder / (log + ".csv")).open(encoding="utf8", newline="") as f:
        for line in csv.DictReader(f):
            k = line["pair"]
            r = first_change(source / base / k, source / tag / k, old[k], new[k], role, line)
            if r:
                plays[k] = r
    stable = [k for k in keys if k not in flags]
    return dict(
        leg=tag,
        role=role,
        early=flags,
        changed=len(plays),
        unchanged=len(stable) - len(plays),
        all=lineplay.compare_roles([(old, new, role)]),
        aligned=lineplay.compare_roles([(*crossover.filtered([old, new], stable), role)]),
        intervals=windows(list(plays.values())),
        groups=directions(plays, old, new, role),
        plays=plays,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "records", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("letter", choices=tuple(SERIES))
    a = p.parse_args()
    data = report(a.source, a.records, a.letter)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(a.letter, data["changed"], data["unchanged"], data["early"], flush=True)
    for window, table in data["intervals"].items():
        print(
            window,
            *[
                [r[k] for k in ("full", "margin", "moving", "skating", "away", "race")]
                for r in table.values()
                if r
            ],
        )
