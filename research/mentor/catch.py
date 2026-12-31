"""Relate the first 50 ms of a pickup to what happens later in the same duel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from phl_brains.ctu import geometry as geo, score
from .audit import planned
from .results import PLAYERS

METRICS = (
    "speed",
    "relative",
    "opening",
    "bladeOpening",
    "bladeSpeed",
    "height",
    "gap5",
    "height5",
    "relative5",
)


def fresh(hit, other):
    """Contact-only check. No custody, speed or distance needed after selection."""
    if len(hit) != 50 or len(other) != 50:
        raise ValueError("Need half a second")
    for k in range(1, 50):
        if other[k]:
            return False
        if k >= 6 and hit[k] and not hit[k - 3 : k].any():
            return True
    return False


def pick(path, slot):
    with np.load(path / "tape.npz", allow_pickle=False) as z:
        t = z["ticks"]
        b, h = score.samples([SimpleNamespace(b=u, f=v) for u, v in zip(z["b"], z["f"], strict=True)], t)
    own = score.custody(t[:, 4:10], b, h) == slot
    taps = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    first = np.flatnonzero(own & taps[:, slot])
    if not first.size:
        return dict(status="noHit")
    i = int(first[0])
    if i + 50 > len(t):
        return dict(status="late", first=i)
    win = slice(i, i + 50)
    hit = taps[win, slot]
    other = np.delete(taps[win], slot, axis=1).any(1) | (h[win, :, 6:8] > 0).any((1, 2))
    held = own[win]
    if not held[:6].all():
        return dict(status="earlyLoss", first=i)
    s = b[win, slot]
    p = t[win, 4:10]
    tip, _ = geo.blade(s)
    gap = geo.length(tip - p[:, :3])
    over = slice(1, 6)
    vp = p[:, [3, 5]]
    vs = s[:, [11, 13]]
    vel = geo.length(vp - vs)
    blade = tip[:, [0, 2]]
    hand = blade - s[:, [4, 6]]
    speed = geo.length(vp)
    actions = json.loads((path / "response.json").read_bytes())["events"]
    shot = any(x["event"] == "shot" and x["actor"] == slot and i <= x["tick"] < i + 50 for x in actions)
    return dict(
        status="ok",
        first=i,
        held=bool(held.all()),
        contactAgain=fresh(hit, other),
        pinned=bool(hit.all()),
        shot=shot,
        face=bool((h[i, slot, 4] > 0) ^ (h[i, slot, 5] > 0)),
        speed=float(speed[over].mean()),
        relative=float(vel[over].mean()),
        skater=float(geo.length(vs[over]).mean()),
        opening=float(gap[5] - gap[0]) * 20,
        gap5=float(gap[5]),
        bladeOpening=float(geo.length(blade[5] - p[5, [0, 2]]) - geo.length(blade[0] - p[0, [0, 2]]))
        * 20,
        bladeSpeed=float(geo.length(np.diff(hand[:6], axis=0)).mean() * 100),
        height=float(tip[0, 1]),
        height5=float(tip[5, 1]),
        relative5=float(vel[5]),
        board=float(geo.board(s[:1, [4, 6]])[0][0]),
        rival=float(geo.length(s[0, [4, 6]] - b[i, 5 - slot, [4, 6]])),
    )


def contrast(group, endpoint, close=False):
    counts = defaultdict(list)
    n = 0
    for key, rows in group.items():
        for a, b in combinations([z for z in rows.values() if z["status"] == "ok"], 2):
            if a[endpoint] == b[endpoint] or (close and abs(a["first"] - b["first"]) > 10):
                continue
            win, loss = (a, b) if a[endpoint] else (b, a)
            counts[key.split("-")[1]].append(
                [float(win[k] < loss[k]) + 0.5 * (win[k] == loss[k]) for k in METRICS]
            )
            n += 1
    if not n:
        return dict(pairs=0)
    all_games = [np.asarray(v) for v in counts.values()]
    total = np.vstack([x.sum(0) for x in all_games])
    sizes = np.array([len(g) for g in all_games])
    idx = np.random.default_rng(2360).integers(len(sizes), size=(10000, len(sizes)))
    replicates = total[idx].sum(1) / sizes[idx].sum(1, keepdims=True)
    props = total.sum(0) / n

    def numbers(center, draws):
        return [round(float(x), 4) for x in [center, *np.percentile(draws, [2.5, 97.5])]]

    return dict(
        pairs=n,
        games=len(sizes),
        values={k: numbers(props[i], replicates[:, i]) for i, k in enumerate(METRICS)},
        vsSpeed={
            k: numbers(props[i] - props[0], replicates[:, i] - replicates[:, 0])
            for i, k in enumerate(METRICS[1:], 1)
        },
    )


def run(root):
    data = {}
    for key, _, seat, slot in planned(root, "comparison"):
        data[key + (":red" if not slot else ":blue")] = {
            k: pick(root / k / "comparison" / seat / key, slot) for k in PLAYERS
        }
    stats = {}
    for k in PLAYERS:
        rows = [v[k] for v in data.values()]
        stats[k] = dict(Counter(x["status"] for x in rows))
        for field in ["held", "contactAgain", "pinned", "shot"]:
            stats[k][field] = sum(x.get(field, False) for x in rows)
    return dict(
        players=stats,
        comparison={
            k: dict(all=contrast(data, k), close=contrast(data, k, True))
            for k in ["held", "contactAgain"]
        },
        bySeat=data,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    q = run(args.root)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(q, f, indent=2, allow_nan=False)
        f.write("\n")
    print(q["players"])
    for k, r in q["comparison"].items():
        for label, z in r.items():
            print(k, label, z["pairs"], z["games"], z["values"])
