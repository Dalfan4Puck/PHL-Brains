"""Account for every loose puck sample without changing the possession clock."""

from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import argparse
import json

import numpy as np

from phl_brains.ctu import finish, geometry as g, score
from . import recount, review

PHASES = ("opening", "short", "long")
ZONES = ("high", "keeper", "rapid", "blade", "alone", "contested", "race")


def zones(p, b):
    # Return an exclusive, ordered partition. If either blade can reach at
    # compatible speed, use that opportunity instead of the faster fly-by.
    disk = p[:, None, :3]
    goalie = g.length(g.flat(b[:, [4, 9], 4:7] - disk)).min(1) < 1.4
    body = b[:, [0, 5]]
    distance = g.length(g.flat(body[:, :, 4:7] - disk))
    upright = body[:, :, 3] < 0.5
    near = (distance < 3) & upright
    gap = g.length(g.blade(body)[0] - disk)
    relative = g.length(g.flat(body[:, :, 11:14] - p[:, None, 3:6]))
    can = (gap < 0.88) & upright
    rush = can.any(1) & ~(can & (relative < 8)).any(1)
    high = p[:, 1] >= 0.38
    count = near.sum(1)
    index = np.select([high, goalie, rush, can.any(1), count == 1, count == 2], np.arange(6), 6)
    solo = (~high) & (~goalie) & (count == 1)
    available = np.where(solo, np.argmax(near, axis=1), -1)
    return index, available, distance, gap


def spells(owner, available, checks, shots):
    stage = np.full(len(owner), -1, "i")
    first = []
    for a, b in review.bursts(owner < 0):
        bucket = 0 if a == 0 else (1 if b - a < 30 else 2)
        stage[a:b] = bucket
        cut = bool(b == len(owner))
        entry = dict(
            start=int(a),
            end=int(b),
            phase=PHASES[bucket],
            fromCheck=bool(a in checks),
            afterShot=any(0 <= a - j <= 30 for j in shots),
            cut=cut,
        )
        possible = []
        for i in (0, 1):
            for u, v in review.bursts(available[a:b] == i):
                if v - u >= 20:
                    possible.append((int(u + a), i))
                    break
        if possible:
            t, k = min(possible)
            entry.update(
                at=t, slot=5 * k, won="end" if cut else "self" if owner[b] == 5 * k else "rival"
            )
        first.append(entry)
    return stage, first


def race_source(a, b, first, zone, owner, p, h, gap, checks, shots, *, lookback=30):
    # Locate the last impulse that could have sent it beyond both skaters.
    hits = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    blocked = (h[..., 6:8] > 0).any((1, 2))
    events = np.flatnonzero(hits.any(1) | blocked)
    start = max(a - lookback, 0)
    candidates = events[(events >= start) & (events <= first)]
    us = int(owner[a - 1]) if a > 0 else -1
    last = int(candidates[-1]) if len(candidates) else None
    other = None
    at = a
    if last is None:
        cause = "none"
    else:
        at = last
        who = np.flatnonzero(hits[at])
        if blocked[at]:
            cause = "obstruction"
        elif np.isin(who, [4, 9]).any():
            cause = "keeper"
        elif len(who) != 1:
            cause = "clash"
        elif us < 0:
            cause = "unclear"
        else:
            cause = "same" if who[0] == us else "rival"
            other = float(gap[at, 1 - int(who[0]) // 5])
    hold = 0
    if a and us >= 0:
        different = np.flatnonzero(owner[:a] != us)
        hold = a - int(different[-1] + 1 if len(different) else 0)
    speed = g.length(g.flat(p[:, 3:6]))
    prior = max(0, at - 4)
    change = float(g.length(g.flat(p[at, 3:6] - p[prior, 3:6])))
    x = g.flat(p[at, :3])
    goal = np.array([[0, -g.NET], [0, g.NET]], "f")
    depth = float(g.length(goal - x).min())
    wall = float(g.board(x[None])[0][0])
    return dict(
        first=int(first),
        ticks=int((zone[a:b] == 6).sum()),
        category=cause,
        last=last,
        previous=us,
        span=hold,
        receiverGap=other,
        speed=float(speed[at]),
        change=change,
        net=depth,
        wall=wall,
        shot=any(start <= j <= first for j in shots),
        check=any(start <= j <= first for j in checks),
    )


def detail(a, b, first, zone, owner, p, h, gap, checks, shots, body):
    args = a, b, first, zone, owner, p, h, gap, checks, shots
    race = race_source(*args)
    # At expiry, the hit can be 30 ticks before the *last held* tick.
    # Keep the registered 30-tick result. Show an extra tick separately.
    if race["category"] == "none" and race["previous"] >= 0:
        sensitivity = race_source(*args, lookback=31)
        if sensitivity["category"] != "same" or sensitivity["last"] != a - 31:
            raise ValueError("Clock expiry without an earlier impulse")
        race["expiry"] = sensitivity
    source = race.get("expiry", race)
    if source["category"] != "same":
        return race
    j, me = source["last"], source["previous"]
    front = g.body_axes(body[j, me])[1]
    velocity = g.flat(body[j, me, 11:14])
    relative = g.flat(p[j, 3:6]) - velocity
    d = g.flat(p[j, :3] - body[j, me, 4:7])
    delta = float(d @ relative)
    source.update(
        touchLag=a - j,
        toRace=first - j,
        skating=float(g.length(velocity)),
        slip=float(g.length(relative)),
        depth=float(d @ front),
        forward=float(relative @ front),
        outward=delta / max(0.01, float(g.length(d))),
        next="end" if b == len(owner) else "same" if owner[b] == me else "rival",
        sinceStart=int(j),
        taken=bool(
            a > source["span"]
            and (owner[max(0, a - source["span"] - 100) : a - source["span"]] == 5 - me).any()
        ),
    )
    return race


def leg(path, record):
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        t = f["ticks"]
        frames = [SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)]
    b, h = score.samples(frames, t)
    p = t[:, 4:10]
    owner = score.custody(p, b, h)
    if len(p) != record["ticks"] or not np.isin(owner, [-1, 0, 5]).all():
        raise ValueError("Wrong clock")
    checks = set()
    for role in ("carrier", "defender"):
        slot = record["meta"]["carrier"] ^ (5 * int(role == "defender"))
        if review.bursts(owner == slot).tolist() != record["events"][role]["control"]:
            raise ValueError("Possession changed")
        checks.update(j["tick"] for j in record["events"][role]["hits"])
    shots = [event["tick"] for event in finish.attempts(t, b, h)]
    zone, available, distance, gap = zones(p, b)
    stage, first = spells(owner, available, checks, shots)
    front = g.body_axes(b[:, [0, 5]])[1]
    for item in first:
        begin, end = item["start"], item["end"]
        race = np.flatnonzero(zone[begin:end] == 6)
        if len(race):
            item["race"] = detail(
                begin, end, begin + int(race[0]), zone, owner, p, h, gap, checks, shots, b
            )
        if "at" not in item:
            continue
        at = item["at"]
        me = item["slot"]
        k = me // 5
        delta = g.flat(p[at, :3] - b[at, me, 4:7])
        facing = float(front[at, k] @ delta)
        item.update(
            distance=round(float(distance[at, k]), 3),
            ahead=round(facing, 3),
            gap=round(float(gap[at, k]), 3),
            far=round(float(distance[at, 1 - k]), 3),
            step=round(float(g.length(g.flat(b[at, me, 11:14]))), 3),
            initial="carrier" if me == record["meta"]["carrier"] else "defender",
        )
    use = owner < 0
    values = np.bincount(
        stage[use] * len(ZONES) + zone[use], minlength=len(ZONES) * len(PHASES)
    ).reshape(len(PHASES), len(ZONES))
    if int(values.sum()) != int(use.sum()):
        raise ValueError("Bad partition")
    return dict(ticks=len(owner), matrix=values.tolist(), spells=first)


def summarize(rows):
    total = np.asarray([r["matrix"] for r in rows.values()]).sum(0)
    events = [s for r in rows.values() for s in r["spells"]]
    answers = Counter(s["won"] for s in events if "won" in s)
    races = [s["race"] for s in events if "race" in s]
    by = Counter()
    for race in races:
        by[race["category"]] += race["ticks"]
    if sum(by.values()) != int(total[:, -1].sum()):
        raise ValueError("Incomplete loose races")
    long = [s for s in events if s["phase"] == "long"]
    return dict(
        ticks=sum(r["ticks"] for r in rows.values()),
        unclaimed=int(total.sum()),
        phases={
            k: dict(zip(ZONES, line.tolist(), strict=True))
            for k, line in zip(PHASES, total, strict=True)
        },
        area=dict(zip(ZONES, total.sum(0).tolist(), strict=True)),
        long=len(long),
        longAfterShot=sum(s["afterShot"] for s in long),
        longFromCheck=sum(s["fromCheck"] for s in long),
        outcomes=dict(answers),
        raceTicks=dict(by),
        races=len(races),
        episodes=len(events),
    )


def main(a):
    a.out.mkdir(exist_ok=False)
    for name in a.names:
        if name not in recount.EXCHANGE:
            raise ValueError("Use development exchanges")
        rows = json.loads((a.records / (name + "All.json")).read_bytes())["byStart"]
        recount.check_set(rows, name)
        stats = {k: leg(a.source / name / k, r) for k, r in rows.items()}
        s = summarize(stats)
        print(name, s["ticks"], s["unclaimed"], s["area"], s["outcomes"], flush=True)
        recount.write(a.out, name + ".json", dict(report=s, shifts=stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "records", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+")
    main(p.parse_args())
