"""Does the possession reader already see the change in relative reach?

Three-decision lead suggestion by Uriel at Calibrated Ghosts.
https://github.com/Dalfan4Puck/PHL-Brains/issues/18#issuecomment-8257939683
The only live input here is a local observer's own sequence. Labels are retrospective.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from phl_brains.ctu.protocol import timing


def distances(o):
    """Local forward projection in metres. The rival observation trails by 100 ms."""
    puck = o[..., 15:17] + o[..., 19:21] / 30
    self_blade = o[..., 24:26] + o[..., 27:29] / 30
    rival = o[..., 86:88] + o[..., 84:86] * (0.1 + 1 / 30)
    return np.linalg.norm(self_blade - puck, axis=-1), np.linalg.norm(rival - puck, axis=-1)


def gap(o):
    """Positive if our blade projects closer to the puck. Horizontal distances in metres."""
    ours, rival = distances(o)
    return rival - ours


def timebase(n):
    return np.cumsum([0] + [timing(k) for k in range(n)])


def data(folder, row):
    # The starting defender can be either Red or Blue.
    slot = int(row["meta"]["carrier"]) // 5
    hits = row["events"]["defender"]["hits"]
    if not hits:
        return
    with np.load(folder / "views.npz", allow_pickle=False) as f:
        eyes = f["obs"]
        reader = [f["read_" + str(k)][:, :3] for k in [0, 1]]
    clock = timebase(len(eyes))
    lead = gap(eyes.astype("f8"))
    for event in hits:
        t = event["tick"]
        if row["ticks"] < t + 100:
            continue
        first = int(np.searchsorted(clock, t, side="right"))
        second = first + 3
        if clock[second] > t + 15:
            raise ValueError("Reading reaches first possible return")
        nxt = next((a - t for a, b in row["events"]["carrier"]["control"] if a >= t), None)
        result = dict(
            hit=t,
            beaten=event["beaten"],
            first=first,
            second=second,
            through=int(clock[second] - 1),
            returned=nxt,
            denial=nxt is None or nxt >= 100,
        )
        for s, j in (("defender", 1 - slot), ("carrier", slot)):
            result[s] = dict(
                lead=lead[[first, second], j].tolist(),
                own=reader[j][[first, second], 1].tolist(),
                rival=reader[j][[first, second], 2].tolist(),
            )
        yield result


def collect(root, reports, name):
    play = json.loads((reports / (name + "All.json")).read_bytes())["byStart"]
    counts = {k: sum(r["defender"][k] for r in play.values()) for k in ("gf", "ga")}
    checks = []
    for key, row in play.items():
        for hit in data(root / name / key, row):
            checks.append(dict(**hit, key=key, opening=row["meta"]["opening"]))
    return dict(**counts, checks=checks)


def auc(y, p):
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return None
    # Count strict wins and give a tied pair half a point. A dense pair
    # table would be quadratic in recording length.
    sorted_neg = np.sort(neg)
    left = np.searchsorted(sorted_neg, pos, side="left")
    right = np.searchsorted(sorted_neg, pos, side="right")
    return float((left + right).mean() / (2 * len(neg)))


def summarize(sheet, exclude="G081"):
    rows = [r for r in sheet["checks"] if r["beaten"] and exclude not in r["opening"].split("-")]
    r = np.array([t["denial"] for t in rows], bool)

    def get(k):
        return np.array([t["defender"][k] for t in rows])

    a, b, c = get("own"), get("rival"), get("lead")
    delta = c[:, 1] - c[:, 0]
    d = delta > 0
    confident = a[:, 1] > 0.5

    def count(mask):
        return [int(r[mask].sum()), int(mask.sum())]

    return dict(
        n=len(rows),
        rising=count(d),
        flatOrFalling=count(~d),
        ownRising=count(d & confident),
        ownFlatOrFalling=count(~d & confident),
        auc={
            k: auc(r, v)
            for k, v in {
                "first": a[:, 0],
                "current": a[:, 1],
                "gain": a[:, 1] - a[:, 0],
                "rival": -b[:, 1],
                "lead": c[:, 1],
                "change": delta,
            }.items()
        },
    )


def main(a):
    out = {}
    for name in a.sets:
        summary = collect(a.raw, a.reports, name)
        summary["stats"] = summarize(summary, a.exclude)
        print(name, summary["gf"], summary["ga"], summary["stats"], flush=True)
        out[name] = summary
    with a.out.open("x") as f:
        json.dump(out, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reports", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("sets", nargs="+")
    p.add_argument("--exclude", default="G081")
    main(p.parse_args())
