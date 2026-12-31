"""Recount the carrier and challenger from ordinary teamplay tapes, always in 10 ms samples."""

import json
import argparse
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from phl_brains.ctu import score, geometry as g
from research.mentor.outcomes import stretches
from research.mentor.handling import read as handles


def bursts(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def disruptions(attack, defense, touches, blocked, depth, goalward, beaten):
    """Actual interrupt at loss, independent of our subsequent ability to control."""
    observed = []
    n = len(attack)
    for a, t in bursts(attack):
        if t - a < 8 or t + 15 > n or attack[t : t + 15].any():
            continue
        # The challenger strikes immediately as the uninterrupted carry ends.
        # Separate a poke free, clear to safety and actual takeaway.
        if not touches[t] or blocked[t]:
            continue
        j = min(n, t + 100)
        i = t + 30
        free = i <= n and not attack[t:i].any()
        coming = bursts(defense[t:j])
        held = any(end - start >= 50 and not attack[t : t + start].any() for start, end in coming)
        relief = free and (held or depth[i - 1] >= depth[t - 1] + 0.35 or goalward[i - 1] <= 0)
        observed.append(
            dict(
                tick=int(t),
                run=int(t - a),
                beaten=bool(beaten[t - 1]),
                safe=bool(relief),
                held=bool(held),
            )
        )
    return observed


def first_origin(markers, attack, impacts):
    start = markers["long"]
    if start is None:
        return "none", None
    # End of the last spell of opposing control, in samples.
    previous = np.flatnonzero(attack[:start])
    if not len(previous):
        return "pickup", None
    loss = int(previous[-1] + 1)
    if any(h["held"] and h["tick"] == loss and 0 <= start - loss <= 50 for h in markers["hits"]):
        return "takeaway", loss
    if start - loss >= 15 and not impacts[loss]:
        return "delayed", loss
    return "other", loss


def skater(owner, x, b, h, tip, player, scorecard, raw, detail):
    i = player
    j = 5 - i
    attack = owner == j
    own = owner == i
    team = scorecard["teams"][i // 5]
    pulse = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    blocked = (h[:, :, 6:8] > 0).any((1, 2))
    # Use true positions for reporting. The policy only has the lagged view.
    face = (h[:, i, 4] > 0) ^ (h[:, i, 5] > 0)
    sign = 1 if i == 0 else -1
    me = g.flat(b[:, i, 4:7])
    rival = g.flat(b[:, j, 4:7])
    v = g.flat(b[:, j, 11:14])
    puck = g.flat(x[:, :3])
    toward = np.array([0.0, -g.NET * sign])
    zone = toward - rival
    direct = zone / g.length(zone)[:, None].clip(0.2)
    beaten = ((rival - me) * direct).sum(1) > 0.65
    threat = (v * direct).sum(1) > 2.7
    depth = g.length(toward - puck)
    danger = beaten & threat & (depth < 25) & attack
    goalward = ((toward - puck) * g.flat(x[:, 3:6])).sum(1) / depth.clip(0.2)
    hits = disruptions(attack, own, pulse, blocked, depth, goalward, beaten)
    restricted = own[:500]
    spans = bursts(restricted)
    kept = spans[spans[:, 1] - spans[:, 0] >= 50]
    fast = g.length(g.flat(b[:, i, 11:14])) >= 4
    moving = own & fast
    contact = own & pulse
    pinned = stretches(contact, 50)
    pre = g.length(tip[:, i] - x[:, :3])
    by = g.length(me - puck) < 3.45
    front = g.length(rival - me) < 3
    approaching = (g.length(me - puck) < 5.5) & attack
    touches = bursts(pulse)
    first = np.flatnonzero(own & pulse)
    start = first[0] if first.size else len(own)
    run = int(np.argmax(np.r_[~own[start:], True]))
    pressure = (g.length(tip[:, j] - x[:, :3]) <= 1.25) | front
    # A direct strip is rare. Separate the last reachable gap, the intervention
    # and a genuine release into space. A simultaneous impact is not a steal.
    other_gap = g.length(tip[:, j] - x[:, :3])
    touch2 = (h[:, j, 0] > 0.5) & (h[:, j, 1] > 0.003)
    stalled = g.length(g.flat(b[:, i, 11:14])) < 1.0
    lost_edge = attack & beaten & (g.length(me - puck) < 3.05)
    for row in hits:
        t = row["tick"]
        k = t + 30
        row["simultaneous"] = bool(touch2[t])
        row["immediate"] = bool(own[t])
        row["separated"] = bool(
            k <= len(x)
            and not attack[t:k].any()
            and (
                row["held"]
                or (other_gap[k - 1] > 1.40 and depth[k - 1] >= depth[t - 1] and goalward[k - 1] <= 0.0)
            )
        )
    # Carry quality under pressure. Score an escape only if it stays on our
    # stick through the challenge, breaks contact and goes on at skating speed.
    close = own & pressure
    escaping = []
    for a, z in bursts(own):
        if z - a < 50:
            continue
        ready = np.flatnonzero(close[a:z])
        if not len(ready):
            continue
        t = a + int(ready[0])
        if z - t < 50:
            continue
        free = (~pressure[t:z]) & fast[t:z] & (~pinned[t:z])
        if stretches(free, 25).any():
            escaping.append(int(t))
    moves = raw["commands"][:, i]
    angular = np.diff(moves[:, 6:8], axis=0)
    abrupt = (angular[1:] * angular[:-1] < 0) & (np.minimum(abs(angular[1:]), abs(angular[:-1])) > 3.0)
    scoreline = dict(
        tied=int(sum(q["simultaneous"] for q in hits)),
        interrupted=int(any(q["separated"] for q in hits)),
        urgent=int(any(q["beaten"] and q["separated"] for q in hits)),
        tieWins=int(any(q["held"] and q["simultaneous"] for q in hits)),
        pressureMoves=int((moving & ~pinned & pressure).sum()),
        crowded=int(close.any()),
        escape=int(bool(escaping)),
        escapes=len(escaping),
        beaten=int((beaten & attack).any()),
        chance=int(lost_edge.any()),
        chaseTicks=int(lost_edge.sum()),
        nearStall=int((stalled & front).sum()),
        flicks=int(abrupt.any(1).sum()),
        decisions=len(moves),
        hold=int(len(kept) > 0),
        durable=int(any(b - a >= 100 for a, b in spans)),
        reached=int(restricted.any()),
        direct=int(bool(hits)),
        strip=int(any(r["held"] for r in hits)),
        relief=int(any(r["safe"] for r in hits)),
        chasePoke=int(any(r["beaten"] for r in hits)),
        lastResort=int(any(r["beaten"] and r["safe"] for r in hits)),
        disruptions=len(hits),
        attempts=len(touches),
        back=int((contact & face & (h[:, i, 4] > 0)).any()),
        firstHeld=int(run >= 50),
        firstBack=int(start < len(own) and face[start] and h[start, i, 4] > 0),
        control=int(own.sum()),
        under=int((own & pressure).sum()),
        moving=int(moving.sum()),
        skating=int((moving & ~pinned).sum()),
        pushing=int((moving & pinned).sum()),
        attackingTime=int(attack.sum()),
        beatenTicks=int((attack & beaten & threat).sum()),
        danger=int(danger.sum()),
        breakaway=int(stretches(danger, 40).any()),
        closing=int(approaching.sum()),
        near=int((by & attack).sum()),
        distance=int((attack & (pre < 1.0)).sum()),
        low=int((by & attack & (tip[:, i, 1] < 0.18)).sum()),
        cuts=int((attack & (pre < 0.70) & (tip[:, i, 1] < 0.18)).sum()),
        stalls=int((g.length(g.flat(b[:, i, 11:14])) < 1.0).sum()),
        sprint=int((b[:, i, 19] > 0.5).sum()),
        fallen=int((b[:, i, 3] > 0.5).sum()),
        shots=team["shots"],
        targets=team["targets"],
        gf=team["gf"],
        ga=team["ga"],
        kept=team["keptMoves"],
        wall=team["wallTicks"],
        net=team["netTicks"],
    )
    if scoreline["control"] != team["controlTicks"]:
        raise ValueError("Invalid score")
    markers = dict(
        escape=escaping,
        hits=hits,
        control=bursts(own).tolist(),
        first=int(start),
        long=int(kept[0, 0]) if len(kept) else None,
    )
    if detail:
        crosses = [a["combined"] for a in handles(raw, i) if "combined" in a]
        scoreline["moves"] = len(crosses)
        markers["spans"] = crosses
    # Label the *first* qualifying run. A later steal in the same
    # shift cannot turn an earlier loose recovery into a takeaway.
    category, prior_loss = first_origin(markers, attack, pulse)
    markers.update(origin=category, priorLoss=prior_loss)
    for status in ("takeaway", "pickup", "delayed", "other"):
        scoreline["from" + status.capitalize()] = int(category == status)
    return scoreline, markers


def leg(path, detail=True):
    s = json.loads((path / "score.json").read_bytes())
    info = json.loads((path / "duel.json").read_bytes())
    if info["opening"] != s["start"] or s["controlled"] != [0, 5]:
        raise ValueError("Not a duel")
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        raw = {k: f[k] for k in ("b", "f", "ticks", "commands")}
    t = raw["ticks"]
    b, h = score.samples([SimpleNamespace(b=u, f=v) for u, v in zip(raw["b"], raw["f"], strict=True)], t)
    x = t[:, 4:10]
    owner = score.custody(x, b, h)
    tip = g.blade(b)[0]
    values = {}
    events = {}
    for position, i in (("carrier", info["carrier"]), ("defender", 5 - info["carrier"])):
        values[position], events[position] = skater(owner, x, b, h, tip, i, s, raw, detail)
    return dict(meta=info, initial=s["initial"], ticks=len(t), events=events, **values)


def totals(legs):
    out = dict(n=len(legs), ticks=sum(r["ticks"] for r in legs))
    for k in ("carrier", "defender"):
        d = Counter()
        for r in legs:
            d.update(r[k])
        out[k] = dict(d)
    return out


def report(source):
    rows = {p.parent.name: leg(p.parent) for p in sorted(source.glob("*/duel.json"))}
    group = {"all": totals(rows.values())}
    for key in sorted({r["meta"]["kind"] for r in rows.values()}):
        group[key] = totals([r for r in rows.values() if r["meta"]["kind"] == key])
    return dict(group=group, byStart=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = report(args.source)
    for key, v in result["group"].items():
        print(
            key,
            v["n"],
            [
                (z, v["defender"][z])
                for z in (
                    "hold",
                    "direct",
                    "strip",
                    "relief",
                    "lastResort",
                    "control",
                    "danger",
                    "gf",
                    "ga",
                )
            ],
            flush=True,
        )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
