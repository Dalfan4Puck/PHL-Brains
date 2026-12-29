"""Check the 30 Hz tracker against recorded stick contacts in the 120 training games.

Needs numpy and packs 1-12. Takes about a minute on four cores.
Run python -m research.labels.run from the repository root.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import json

import numpy as np

from phl_brains.ctu import reference, tracking
from research.replays import games, load

HERE = Path(__file__).resolve().parent
# One game per pack, picked by a formula before anyone looked at a result.
FIRST = ("G004", "G017", "G030", "G033", "G046", "G059", "G062", "G075", "G088", "G091", "G104", "G117")
ROLES = [1, 1, 2, 2, 3] * 2
SKATERS = np.array([0, 1, 2, 3, 5, 6, 7, 8])
WINDOWS = (48, 54, 60, 66, 72)


def spells(p, b, upright):
    """The tracker's control spells, with or without the test for fallen skaters."""
    gap = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
    slip = np.hypot(b[:, :, 2] - p[:, None, 3], b[:, :, 3] - p[:, None, 5])
    near = np.partition(gap, 1, axis=1)
    owner, t = gap.argmin(1), np.arange(len(p))
    ok = ((owner % 5 != 4) & (near[:, 0] < .88) & (near[:, 1] - near[:, 0] > .12)
          & (slip[t, owner] < 8) & (p[:, 1] < .5))
    if upright:
        ok &= b[t, owner, 19] < .5
    return gap, tracking.spells(np.where(ok, owner, -1), gap)[0]


def passes(p, gap, found, window=60):
    """(giver, receiver, last controlled tick, first controlled tick)."""
    out = []
    for (_, end, i), (a, _, j) in zip(found, found[1:]):
        others = [k for k in range(10) if k not in (i, j)]
        if i == j or i // 5 != j // 5 or a - end > window or (gap[end:a, others] < .5).any():
            continue
        far = float(np.hypot(*(p[a, [0, 2]] - p[end - 1, [0, 2]])))
        if far >= 2 and far * 30 / (a - end + 1) >= 3.5:
            out.append((i, j, end - 1, a))
    return out


def contacts(touch):
    """True while a blade touches the puck. Each run of contact is one episode."""
    began, ended = touch[:, :, 0], touch[:, :, 1]
    held = np.cumsum(began - ended, axis=0)
    on = (began > 0) | (ended > 0) | (np.vstack([np.zeros((1, 10)), held[:-1]]) > 0)
    edge = np.diff(np.vstack([np.zeros((1, 10)), on, np.zeros((1, 10))]).astype(int), axis=0)
    runs = [(int(a), int(z) - 1, k) for k in range(10)
            for a, z in zip(np.flatnonzero(edge[:, k] > 0), np.flatnonzero(edge[:, k] < 0))]
    return on, sorted(runs)


def verdict(on, giver, receiver, sent, taken):
    """Do the contacts support this pass?"""
    flight = on[sent + 1:taken]
    if flight[:, [k for k in SKATERS if k // 5 != giver // 5]].any():
        return "opponent touched it"
    if np.delete(flight, [giver, receiver], 1).any():
        return "someone else touched it"
    if not on[max(0, taken - 6):taken + 16, receiver].any():
        return "receiver never touched it"
    if not on[max(0, sent - 9):taken, giver].any():
        return "giver had not touched it"
    return "supported"


def transfers(p, on, runs):
    """Two teammates touch the puck one after the other. Strict ones also hold it briefly."""
    for (_, sent, i), (taken, _, j) in zip(runs, runs[1:]):
        ticks = taken - sent
        if i == j or i // 5 != j // 5 or 4 in (i % 5, j % 5) or not 0 < ticks <= 60:
            continue
        far = float(np.hypot(*(p[taken, [0, 2]] - p[sent, [0, 2]])))
        if far < 2 or far * 30 / ticks < 3.5:
            continue
        before, after = on[max(0, sent - 29):sent + 1], on[taken:taken + 30]
        rivals = [k for k in range(10) if k // 5 != i // 5]
        strict = (before[:, i].sum() >= 3 and after[:, j].sum() >= 3
                  and not before[:, rivals].any() and not after[:, rivals].any())
        yield i, j, sent, taken, bool(strict)


def study(name):
    g, count = load(name), Counter()
    for s in g.stretches():
        p = g.puck[s]
        b = np.zeros((len(p), 10, 20), "f4")
        b[:, :, :13], b[:, :, 19] = g.body[s], g.flag[s][:, :, 3]
        gap, found = spells(p, b, True)
        here = passes(p, gap, found)
        shipped = tracking.track(p, b, ROLES)["skaters"]
        if (sum(r["passes"] for r in shipped) != len(here)
                or sum(r["possession"] for r in shipped) != sum(z - a for a, z, _ in found)):
            raise ValueError(f"{name}: this script no longer matches the tracker.")
        on, runs = contacts(g.touch[s])
        count["frames"] += len(p)
        count["passes"] += len(here)
        for one in here:
            count[verdict(on, *one)] += 1
        for i, j, sent, taken, strict in transfers(p, on, runs):
            hit = any(q[:2] == (i, j) and q[2] <= taken + 3 and q[3] >= sent - 3 for q in here)
            count["loose"] += 1
            count["loose found"] += hit
            count["strict"] += strict
            count["strict found"] += hit and strict
        for w in WINDOWS:
            count[f"window {w}"] += len(passes(p, gap, found, w))
        _, any_posture = spells(p, b, False)
        count["passes without upright test"] += len(passes(p, gap, any_posture))
        count["control"] += sum(z - a for a, z, _ in found)
        count["control without upright test"] += sum(z - a for a, z, _ in any_posture)
    return name, g.build, dict(count)


def share(a, b):
    return f"{a} of {b} ({a / b:.0%})"


def main():
    names = games("train")
    with ProcessPoolExecutor() as pool:
        rows = sorted(pool.map(study, names, chunksize=4))
    published = {g["id"]: g for g in reference.saved()["games"]}
    same = sum(c["passes without upright test"] == sum(t.get("passes", 0) for t in published[n]["teams"])
               and c["control without upright test"] == sum(t["possession"] for t in published[n]["teams"])
               for n, _, c in rows)
    groups = {"first 12 games": [c for n, _, c in rows if n in FIRST],
              "other 108 games": [c for n, _, c in rows if n not in FIRST]}
    report = {}
    for title, group in groups.items():
        total = sum(map(Counter, group), Counter())
        report[title] = {k: total[k] for k in (
            "passes", "supported", "opponent touched it", "someone else touched it",
            "receiver never touched it", "giver had not touched it",
            "strict", "strict found", "loose", "loose found")}
        print(f"\n{title}")
        print("  Detected passes that contacts support:", share(total["supported"], total["passes"]))
        print("  Strict transfers found:", share(total["strict found"], total["strict"]))
        print("  Loose transfers found:", share(total["loose found"], total["loose"]))
    rate = {w: median(c[f"window {w}"] / c["frames"] for _, _, c in rows) for w in WINDOWS}
    report["median pass rate against the 60-sample window"] = {
        w: round(rate[w] / rate[60] - 1, 3) for w in WINDOWS}
    changed = [n for n, _, c in rows if c["control"] != c["control without upright test"]
               or c["passes"] != c["passes without upright test"]]
    report["upright test"] = dict(
        games_that_match_the_published_reference_without_it=same, games_it_changes=len(changed),
        passes=[sum(c["passes without upright test"] for _, _, c in rows), sum(c["passes"] for _, _, c in rows)])
    print("\n", json.dumps({k: v for k, v in report.items() if k not in groups}, indent=1))
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
