"""Blade separation on Uriel's clock. Exploratory, read-only, no actor feedback."""

import argparse
from collections import Counter
import csv
import json
from itertools import permutations
from pathlib import Path
from random import Random
from types import SimpleNamespace
import numpy as np

from phl_brains.ctu import geometry as geo, score
from .audit import planned
from .outcomes import stretches
from .results import PLAYERS

FIELDS = (
    "puck",
    "relative",
    "open3d",
    "openIce",
    "radial",
    "height",
    "heightChange",
    "path",
    "skater",
    "d4",
)


def features(gap):
    """Five locations span four 10 ms intervals. Frozen starting direction."""
    if gap.shape != (5, 3):
        raise ValueError("Need five positions")
    g = gap.astype("d")
    ice = g[:, [0, 2]]
    d = geo.length(g)
    u = geo.length(ice)
    return dict(
        open3d=float(d[-1] - d[0]) * 25,
        openIce=float(u[-1] - u[0]) * 25,
        radial=float((g[-1] - g[0]) @ g[0] / d[0]) * 25 if d[0] else 0.0,
        d4=float(d[-1]),
    )


def windows(t, s, tip, j):
    w = s[j : j + 5]
    p = t[j : j + 5, 4:10].astype("d")
    b = tip[j : j + 5].astype("d")
    v = w[:, [11, 13]].astype("d")

    def mean(x):
        return float(np.mean(geo.length(x)))

    return dict(
        puck=mean(p[:, [3, 5]]),
        relative=mean(p[:, [3, 5]] - v),
        skater=mean(v),
        path=float(geo.length(np.diff(b[:, [0, 2]] - w[:, [4, 6]], axis=0)).sum()),
        height=float(b[-1, 1]),
        heightChange=float(b[-1, 1] - b[0, 1]),
        **features(p[:, :3] - b),
    )


def classify(own, h, horizon):
    if h is None:
        return "no_hit"
    if h < 5:
        return "no_pre"
    if h + 5 > len(own):
        return "short_observation"
    if not own[h : h + 5].all():
        return "lost_early"
    if h + 5 + horizon > len(own):
        return "short_future"
    return "eligible"


def next_pulse(pulse, h):
    return any(pulse[k] and not pulse[k - 3 : k].any() for k in range(h + 5, h + 55))


def immediate(own, tap, blocked, loss, cap=10):
    """First lapse only. A clean controlled retouch after at most cap unowned samples."""
    stop = min(len(own), loss + cap + 1)
    back = np.flatnonzero(own[loss:stop])
    if not len(back):
        return None
    j = loss + int(back[0])
    if not tap[j] or blocked[loss : j + 1].any():
        return None
    end = j + int(np.argmax(np.r_[~own[j:], True]))
    return {"ticks": j - loss, "next": j, "end": end}


def read(path, slot):
    with np.load(path / "tape.npz", allow_pickle=False) as f:
        t = f["ticks"]
        b, hit = score.samples(
            [SimpleNamespace(b=u, f=v) for u, v in zip(f["b"], f["f"], strict=True)], t
        )
    custody = score.custody(t[:, 4:10], b, hit)
    own = custody == slot
    tap = (hit[:, slot, 0] > 0.5) & (hit[:, slot, 1] > 0.003)
    contacts = np.flatnonzero(own & tap)
    h = int(contacts[0]) if len(contacts) else None
    z = {"H": h, "n50": classify(own, h, 50), "n100": classify(own, h, 100)}
    if h is None:
        return z
    n = int(np.argmax(np.r_[~own[h:], True]))
    z.update(run=n, held50=n >= 50, held100=n >= 100, early=n < 5)
    involved = (hit[:, :, 0] > 0) | (hit[:, :, 1] > 0.002)
    involved[:, slot] = False
    blocked = (hit[:, :, 6:8] > 0).any((1, 2)) | involved.any(1) | ((custody >= 0) & ~own)
    z["immediate"] = immediate(own, tap, blocked, h + n)
    if h < 5 or h + 5 > len(t):
        return z
    s = b[:, slot]
    tip = geo.blade(s)[0]
    z.update(
        before=windows(t, s, tip, h - 5),
        after=windows(t, s, tip, h),
        board=float(geo.board(t[h : h + 1, [4, 6]].astype("d"))[0][0]),
        skaterBoard=float(geo.board(s[h : h + 1, [4, 6]].astype("d"))[0][0]),
        samples=[
            [int(k), round(float(tip[k, 1]), 6), round(float(geo.length(t[k, 4:7] - tip[k])), 6)]
            for k in range(h - 5, h + 5)
        ],
    )
    if z["n50"] == "eligible":
        events = json.loads((path / "response.json").read_bytes())["events"]
        z.update(
            still50=n >= 55,
            pulse=next_pulse(tap, h),
            pinned=bool(stretches(tap & own, 50)[h : h + 55].any()),
            shot=any(
                x["event"] == "shot" and x["actor"] == slot and h <= x["tick"] < h + 55 for x in events
            ),
        )
    if z["n100"] == "eligible":
        z["still100"] = n >= 105
    return z


def matrix(seats, ids, endpoint):
    # Ordered pairs of a survival from one game and a failure from another.
    pos = []
    neg = []
    for seat, row in seats.items():
        if endpoint in row:
            (pos if row[endpoint] else neg).append(
                (ids[seat.split("-")[1]], [row["after"][k] for k in FIELDS])
            )
    pairs = np.zeros((len(ids), len(ids), len(FIELDS) + 1))
    for i, x in pos:
        for j, y in neg:
            if i == j:
                continue
            pairs[i, j, 0] += 1
            pairs[i, j, 1:] += np.less(x, y).astype(float) + 0.5 * np.equal(x, y)
    return pairs


def ranks(data, ids, endpoint, runs):
    matrices = np.stack([matrix(rows, ids, endpoint) for rows in data.values()])
    f = len(FIELDS) + 1
    size = len(ids)
    packed = matrices.transpose(1, 2, 0, 3).reshape(size * size, -1)

    def score_rows(draw):
        joint = (draw[:, :, None] * draw[:, None, :]).reshape(len(draw), -1)
        z = (joint @ packed).reshape(len(draw), len(data), f)
        good = (z[:, :, 0] > 0).all(1)
        return (z[good, :, 1:] / z[good, :, :1]).mean(1)

    total = matrices.sum((1, 2))
    by = {
        p: dict(
            pairs=int(t[0]), values=dict(zip(FIELDS, np.round(t[1:] / t[0], 6).tolist(), strict=True))
        )
        for p, t in zip(data, total, strict=True)
        if t[0]
    }
    if len(by) != len(data):
        return dict(byPlayer=by)
    base = score_rows(np.ones((1, size)))[0]
    omit = score_rows(1 - np.eye(size))
    out = dict(
        byPlayer=by,
        overall=dict(zip(FIELDS, np.round(base, 6).tolist(), strict=True)),
        leaveOneOutComplete=len(omit),
    )
    if runs is not None:
        boots = np.concatenate([score_rows(v) for v in np.array_split(runs, 20)])
        out["used"] = len(boots)

        def summary(x):
            return np.round(np.percentile(x, [2.5, 97.5]), 6).tolist()

        out["intervals"] = {k: summary(boots[:, i]) for i, k in enumerate(FIELDS)}
        out["vsPuck"] = {k: summary(boots[:, i] - boots[:, 0]) for i, k in enumerate(FIELDS) if i}
        if len(omit) == size:
            out["omit"] = {
                g: dict(zip(FIELDS, np.round(v, 6).tolist(), strict=True))
                for g, v in zip(ids, omit, strict=True)
            }
    return out


def same_start(data, endpoint, max_delay=None):
    """Descriptive contrasts. Multiple comparisons can contain the same shift."""
    tally = Counter()
    n = 0
    for first, second in permutations(data.values(), 2):
        if first.keys() != second.keys():
            raise ValueError("Unpaired draw")
        for key, a in first.items():
            b = second[key]
            if a.get(endpoint) is not True or b.get(endpoint) is not False:
                continue
            if max_delay is not None and abs(a["H"] - b["H"]) > max_delay:
                continue
            n += 1
            for field in FIELDS:
                x, y = a["after"][field], b["after"][field]
                tally[field] += float(x < y) + 0.5 * (x == y)
    return {"pairs": n, "correct": dict(tally)}


def shared(data):
    """Join with the independent speed table on opening, colour and player."""
    for player, rows in data.items():
        for key, r in rows.items():
            name, colour = key.split(":")
            row = dict(
                opening=name,
                colour=colour,
                player=player,
                H=r["H"],
                run=r.get("run", 0),
                group50=r["n50"],
                group100=r["n100"],
                boardGap=r.get("board"),
            )
            for label, field in [
                ("survive50", "still50"),
                ("survive100", "still100"),
                ("pulse", "pulse"),
                ("push55", "pinned"),
                ("shots55", "shot"),
            ]:
                row[label] = int(r[field]) if field in r else None
            for prefix, tag in [("pre", "before"), ("post", "after")]:
                for field in FIELDS:
                    row[prefix + field[0].upper() + field[1:]] = r.get(tag, {}).get(field)
            yield row


def run(root):
    data = {p: {} for p in PLAYERS}
    for name, _, seat, slot in planned(root, "comparison"):
        key = name + (":blue" if slot else ":red")
        for p in PLAYERS:
            data[p][key] = read(root / p / "comparison" / seat / name, slot)
    ids = {k: i for i, k in enumerate(sorted({s.split("-")[1] for s in data["night"]}))}
    if len(ids) != 41:
        raise ValueError("Need the comparison draw")
    rng = Random(630366)
    draws = np.array(
        [np.bincount([rng.randrange(41) for _ in range(41)], minlength=41) for _ in range(10000)], "d"
    )
    totals = {}
    for p, w in data.items():
        r = list(w.values())
        totals[p] = {
            "n50": dict(Counter(m["n50"] for m in r)),
            "n100": dict(Counter(m["n100"] for m in r)),
        }
        totals[p].update(
            {
                k: sum(m.get(k, False) for m in r)
                for k in ["early", "held50", "held100", "still50", "still100", "pulse", "pinned", "shot"]
            }
        )
    scores = {k: ranks(data, ids, k, draws) for k in ["still50", "still100", "pulse"]}
    for name, f in [
        ("away", lambda x: x.get("board", -1) > 1),
        ("wall", lambda x: x.get("board", 2) <= 1),
        ("free", lambda x: not x.get("shot") and not x.get("pinned")),
    ]:
        part = {p: {s: x for s, x in rows.items() if f(x)} for p, rows in data.items()}
        scores[name] = ranks(part, ids, "still50", None)
    same = {
        k: {"any": same_start(data, k), "within10": same_start(data, k, 10)}
        for k in ["still50", "still100", "pulse"]
    }
    return dict(total=totals, ranks=scores, sameStart=same, byPlayer=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--csv", type=Path, help="Also write a flat table for independent joins")
    args = parser.parse_args()
    if args.csv and (args.csv.exists() or args.csv.resolve() == args.out.resolve()):
        raise FileExistsError(args.csv)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = run(args.packet)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.csv:
        flat = list(shared(result["byPlayer"]))
        with args.csv.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(flat)
    for k, r in result["ranks"].items():
        print(k, r.get("overall"))
