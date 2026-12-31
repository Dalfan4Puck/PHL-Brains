"""Compare handling after a change of possession on the same 30 Hz positional tracker."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from phl_brains.ctu import geometry as g
from research import replays
from research.mentor import rhythm
from . import pool

N = 15
MEASURES = (
    "distance",
    "ahead",
    "bladeGap",
    "bladeHeight",
    "bladeSpeed",
    "puckRange",
    "bladeRange",
    "meanSpeed",
    "fastEscape",
    "outside",
    "behind",
    "separation",
    "sideways",
    "inStride",
    "faceTravel",
    "rivalBlade",
    "acrossBody",
    "initialGap",
    "gainGap",
    "endGap",
    "initialBody",
    "translation",
    "turn",
    "handling",
    "opponentReach",
)


def gap_parts(puck, body, rival):
    """Split the exact change of a 3D distance. An accounting identity, not a causal model."""

    def lift(x):
        a = np.zeros((len(x), 3), dtype=np.float64)
        a[:, [0, 2]] = x
        return a

    me = lift(body[:, :2])
    other = lift(rival[:, :2])
    forward = body[:, 4:6].astype("f8")
    forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(1e-7)
    right = forward[:, ::-1] * np.array([1, -1])
    p = puck[:, :3].astype("f8")
    blade = rival[:, 7:10].astype("f8")
    vector = p - blade
    size = np.linalg.norm(vector, axis=1)
    axis = (vector + vector[0]) / (size + size[0]).clip(1e-9)[:, None]
    hand = p - me
    # Rotate the original body-relative offset with the puck carrier.
    rel = hand[0, [0, 2]]
    arc = lift(forward * (rel @ forward[0]) + right * (rel @ right[0]))

    def amount(x):
        return float(((x - x[0]) * axis).sum(1).mean())

    parts = dict(
        translation=amount(me - other),
        turn=amount(arc),
        handling=amount(hand - arc),
        opponentReach=amount(other - blade),
    )
    if abs(sum(parts.values()) - (size.mean() - size[0])) > 1e-6:
        raise ValueError("Inconsistent distance components")
    return dict(
        initialGap=float(size[0]),
        gainGap=float(size.mean() - size[0]),
        endGap=float(size[-1]),
        initialBody=float(np.linalg.norm(me[0] - other[0])),
        **parts,
    )


def measure(p, b, start, i, opponent):
    stop = start + N
    body = b[start:stop, i]
    puck = p[start:stop][:, [0, 2]] - body[:, :2]
    blade = body[:, [7, 9]] - body[:, :2]
    gap = g.length(body[:, 7:10] - p[start:stop, :3])
    forward = body[:, 4:6]
    right = forward[:, ::-1] * np.array([1, -1], "f")
    separation = g.length(body[:, :2] - b[start:stop, opponent, :2])
    ahead = (puck * forward).sum(1)
    distance = g.length(puck)
    speed = g.length(body[:, 2:4])
    skating = body[:, 2:4] / speed.clip(0.5)[:, None]
    rival = b[start:stop, opponent, :2] - body[:, :2]
    rival_gap = b[start:stop, opponent, 7:10] - p[start:stop, :3]
    hand = g.length(np.diff(blade, axis=0)) * 30
    rail = g.board(body[:1, :2])[0][0]
    bucket = str(np.searchsorted([4, 6, 8], speed.mean(), side="right")) + "-" + str(int(rail < 3))
    return dict(
        bucket=bucket,
        distance=float(distance.mean()),
        ahead=float(ahead.mean()),
        sideways=float(np.abs((puck * right).sum(1)).mean()),
        inStride=float((puck * skating).sum(1).mean()),
        faceTravel=float((forward * skating).sum(1).mean()),
        **gap_parts(p[start:stop], body, b[start:stop, opponent]),
        rivalBlade=float(g.length(rival_gap).mean()),
        acrossBody=float(((rival * puck).sum(1) < 0).mean()),
        bladeGap=float(gap.mean()),
        bladeHeight=float(body[:, 8].mean()),
        bladeSpeed=float(np.median(hand)),
        puckRange=float(np.ptp((puck * right).sum(1))),
        bladeRange=float(np.ptp((blade * right).sum(1))),
        meanSpeed=float(speed.mean()),
        fastEscape=int(speed[-1] >= 5 and separation[-1] > 4),
        separation=float(separation[-1] - separation[0]),
        outside=float((distance > 3).mean()),
        behind=float((ahead < 0).mean()),
    )


def changes(p, b, roles):
    spells = rhythm.carries(p, b, roles)
    skaters = [s for s, z in enumerate(roles) if z in (1, 2)]
    for j, (a, end, i) in enumerate(spells):
        if not j:
            continue
        was, until, rival = spells[j - 1]
        if i // 5 == rival // 5 or until - was < 8 or a - until > 15:
            continue
        if g.length(b[a, i, :2] - b[a, rival, :2]) > 4:
            continue
        if any(g.length(b[a, k, :2] - p[a, [0, 2]]) < 3 for k in skaters if k not in (i, rival)):
            continue
        next_label = "loose" if end + 15 <= len(p) else "short"
        if j + 1 < len(spells):
            arrival, _, other = spells[j + 1]
            if arrival - end < 15:
                next_label = "same" if i == other else ("pass" if other // 5 == i // 5 else "opponent")
        result = dict(
            start=int(a), actor=int(i), length=int(end - a), next=next_label, available=int(len(p) - a)
        )
        if end - a >= N:
            result.update(measure(p, b, a, i, rival))
        yield result


def people(arrays):
    replays.ARRAYS = arrays
    clips = []
    for num in pool.GROUPS["exchange"]:
        game = replays.load(f"G{num:03d}")
        if str(game.build) != "1692":
            raise ValueError("Expected build 1692")
        for q in game.stretches():
            b = np.zeros((q.stop - q.start, 10, 20), "f")
            b[:, :, :13] = game.body[q]
            b[:, :, 19] = game.flag[q, :, 3]
            for item in changes(game.puck[q], b, rhythm.HUMANS):
                item.update(game=num, start=item["start"] + int(q.start))
                clips.append(item)
    return clips


def bots(path):
    rows = []
    for file in sorted(path.glob("????-*/duel.json")):
        entry = json.loads(file.read_bytes())
        f = file.parent
        receipt = json.loads((f / "score.json").read_bytes())
        if receipt["controlled"] != [0, 5] or entry["opening"] != receipt["start"]:
            raise ValueError("Wrong match")
        with np.load(f / "tape.npz", allow_pickle=False) as data:
            x = data["b"][1:]
            p = data["f"][1:, 4:10]
        b = np.zeros((*x.shape[:2], 20), "f")
        b[:, :, :2] = x[:, :, [4, 6]]
        b[:, :, 2:4] = x[:, :, [11, 13]]
        b[:, :, 4:6] = g.body_axes(x)[1]
        b[:, :, 7:10] = g.blade(x)[0]
        b[:, :, 19] = x[:, :, 3]
        for item in changes(np.rint(p * 1000) / 1000, np.rint(b * 1000) / 1000, receipt["roles"]):
            item["opening"] = f.name
            item["initial"] = "carrier" if item["actor"] == entry["carrier"] else "defender"
            rows.append(item)
    return rows


def stats(rows):
    keep = [q for q in rows if q["length"] >= N]
    return dict(
        wins=len(rows),
        half=len(keep),
        one=sum(q["length"] >= 30 for q in rows),
        endedEarly=sum(q["available"] < N for q in rows),
        next=dict(Counter(q["next"] for q in rows)),
        bySpeedWall=dict(Counter(q["bucket"] for q in keep)),
        mean={k: round(float(np.mean([q[k] for q in keep])), 4) for k in MEASURES} if keep else {},
    )


def compare(humans, skaters):
    bins = defaultdict(list)
    for r in humans:
        if r["length"] >= N:
            bins[r["bucket"]].append(r)
    use = [r for r in skaters if r["length"] >= N and r["bucket"] in bins]
    out = dict(matched=len(use), summary=stats(skaters))
    if not use:
        return out
    weights = Counter(r["bucket"] for r in use)
    out["minBin"] = min(len(bins[b]) for b in weights)
    for k in MEASURES:
        expected = sum(n * np.mean([r[k] for r in bins[key]]) for key, n in weights.items()) / len(use)
        measured = np.mean([r[k] for r in use])
        out[k] = [round(float(v), 4) for v in [expected, measured]]
    return out


def supported(humans, skaters):
    """Minimum support and game deletion check with fixed bin weights."""
    groups = defaultdict(set)
    counts = Counter()
    for r in humans:
        if r["length"] >= N:
            groups[r["bucket"]].add(r["game"])
            counts[r["bucket"]] += 1
    available = Counter(r["bucket"] for r in skaters if r["length"] >= N)
    bins = sorted(
        k for k, games in groups.items() if len(games) >= 4 and counts[k] >= 5 and available[k] >= 5
    )
    human = [r for r in humans if r["length"] >= N and r["bucket"] in bins]
    use = [r for r in skaters if r["length"] >= N and r["bucket"] in bins]
    games = sorted({r["game"] for r in human})
    out = compare(human, use)
    out.update(bins=bins, human=len(human), sources=len(games))
    if not games:
        return out
    dropped = [compare([r for r in human if r["game"] != game], use) for game in games]
    if any(r["matched"] != len(use) for r in dropped):
        raise ValueError("Lost support")
    out["deleteOne"] = {
        k: [min(r[k][0] for r in dropped), max(r[k][0] for r in dropped)] for k in MEASURES
    }
    out["binsDetail"] = {k: compare(human, [r for r in use if r["bucket"] == k]) for k in bins}
    return out


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    for k in ("arrays", "raw", "dest"):
        q.add_argument(k, type=Path)
    q.add_argument("tags", nargs="+")
    args = q.parse_args()
    human = people(args.arrays)
    analysis = {"ref": stats(human)}
    print("PHL", analysis["ref"]["wins"], analysis["ref"]["half"], flush=True)
    from . import prefix, recount

    for group in args.tags:
        if group not in recount.EXCHANGE:
            raise ValueError("Expected an exchange")
        path = args.raw / group
        recount.check_set(prefix.logs(path), group)
        clips = bots(path)
        analysis[group] = {
            seat: compare(human, [c for c in clips if seat == "all" or c["initial"] == seat])
            for seat in ("all", "defender", "carrier")
        }
        analysis[group]["supported"] = supported(human, clips)
        r = analysis[group]["all"]
        print(
            group, r["matched"], r.get("distance"), r.get("bladeSpeed"), r.get("separation"), flush=True
        )
    with args.dest.open("x") as f:
        json.dump(analysis, f, indent=2, allow_nan=False)
