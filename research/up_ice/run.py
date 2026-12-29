"""How far do players carry the puck toward the net?

Needs numpy and packs 1-12. Takes about a minute once research/replays.py has cached the games.
Run python -m research.up_ice.run from the repository root. Add the path of a run without its ending,
such as local/review/mine, to count only that run.
"""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from research.replays import games, load

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "progress" / "runs"
HZ, NET = 30, 40.25924
CLOSE, LOW = 0.88, 0.6              # blade to puck seen from above, and height of the puck, metres
SHORT, LONG = 5 / HZ, 0.5           # seconds: the shortest carry, and the shortest we look at closely
DEEP = 15                           # a closer look only at pucks picked up farther than this from the net
HEADINGS = ("away", "across", "toward")
SLOW, FAST = -1, 3                  # m/s toward the net that separate the three
GOAL = 10                           # seconds in which the team may score
DRAWS = 4000
FORWARDS = np.array([1, 1, 1, 1, 0] * 2, bool)
# Published 1v1 runs with goalies on the D starts, and who plays. The later ones came after this study and stay apart
DUELS = {"team-1v1-g": ("Edge", "Rush"), "stride-1v1": ("Stride", "Rush"), "glide-1v1": ("Glide", "Rush"),
         "gather-1v1": ("Gather", "Rush"), "pickup-duel": ("Gather", "Gather"), "route-gather": ("Route", "Gather"),
         "bend-gather": ("Bend", "Gather")}
LATER = {"patient-gather": ("Patient", "Gather"), "advance-gather": ("Advance", "Gather"), "tempo-gather": ("Tempo", "Gather"),
         "cradle-gather": ("Cradle", "Gather"), "lines-rush": ("Gather Lines, 2v2", "Rush"),
         "lines-full": ("Gather Lines, 5v5", "Rush"), "s5-dev": ("Edge, 5v5", "Rush"),
         "cradle-test": ("Cradle, 18 other starts", "Gather"),
         "lines-test": ("Gather Lines, 5v5, 18 other starts", "Rush"),
         "s5-test": ("Edge, 5v5, 18 other starts", "Rush")}


def carries(puck, body, blade, playing):
    """One row for each time a skater has the puck at his blade.

    Columns: slot, seconds, metres gained toward the net, distance at the start, speed toward the net at the start, last frame.
    """
    gap = np.linalg.norm(blade - puck[:, None, [0, 2]], axis=-1)
    gap[:, ~playing] = 99
    owner = np.where((gap.min(1) < CLOSE) & (puck[:, 1] <= LOW), gap.argmin(1), -1)
    rows, i, n = [], 0, len(owner)
    while i < n:
        who, j = owner[i], i
        if who < 0:
            i += 1
            continue
        # one missing frame does not end a carry
        while j + 1 < n and (owner[j + 1] == who or (j + 2 < n and owner[j + 1] < 0 and owner[j + 2] == who)):
            j += 1
        if j - i >= SHORT * HZ:
            net = np.array([0, NET if who < 5 else -NET])
            away = np.linalg.norm(puck[[i, j]][:, [0, 2]] - net, axis=1)
            a, b = (i - 3, i) if i >= 3 else (i, min(j, i + 3))
            to_net = (net - body[a, who]) / np.linalg.norm(net - body[a, who])
            rows.append((who, (j - i) / HZ, away[0] - away[1], away[0], (body[b, who] - body[a, who]) @ to_net * HZ / (b - a), j))
        i = j + 1
    return np.array(rows, float).reshape(-1, 6)


def summary(groups, seconds, seed=0):
    """Metres per minute and per second held, with 95% intervals from redrawing whole groups (games or starts)."""
    each = np.array([[g[:, 1].sum(), g[:, 2].sum(), s] for g, s in zip(groups, seconds)])
    draw = each[np.random.default_rng(seed).integers(len(each), size=(DRAWS, len(each)))].sum(1)
    out = {"carries": int(sum(map(len, groups))), "minutes": round(each[:, 2].sum() / 60, 1),
           "held": round(60 * each[:, 0].sum() / each[:, 2].sum(), 1)}
    for name, top, bottom, k in (("per_minute", 1, 2, 60), ("per_second_held", 1, 0, 1)):
        low, high = np.quantile(k * draw[:, top] / draw[:, bottom], (.025, .975))
        out[name] = [round(float(v), 2) for v in (k * each[:, top].sum() / each[:, bottom].sum(), low, high)]
    return out


def headings(rows):
    """Carries of half a second or more that begin far out, split by where the skater was going. Mean metres per second."""
    rows = rows[(rows[:, 1] >= LONG) & (rows[:, 3] >= DEEP)]
    kind = np.digitize(rows[:, 4], (SLOW, FAST))
    pace = rows[:, 2] / rows[:, 1]
    return {"carries": len(rows), "pace": round(float(pace.mean()), 2),
            **{name: {"share": round(float((kind == k).mean()), 3), "pace": round(float(pace[kind == k].mean()), 2)}
               for k, name in enumerate(HEADINGS)}}


def as_people(groups, share, seed=0):
    """Mean pace if this forward had picked up its pucks skating the way people do. Interval from redrawing starts."""
    cells = []
    for rows in groups:
        rows = rows[(rows[:, 1] >= LONG) & (rows[:, 3] >= DEEP)]
        kind, pace = np.digitize(rows[:, 4], (SLOW, FAST)), rows[:, 2] / rows[:, 1]
        cells.append([(pace[kind == k].sum(), (kind == k).sum()) for k in range(3)])
    cells = np.array(cells, float)
    draw = cells[np.random.default_rng(seed).integers(len(cells), size=(DRAWS, len(cells)))].sum(1)
    draw = draw[(draw[:, :, 1] > 0).all(1)]
    value = lambda c: (c[..., 0] / c[..., 1]) @ np.array(share)
    return [round(float(v), 2) for v in (value(cells.sum(0)), *np.quantile(value(draw), (.025, .975)))]


def turned(film):
    """The same shift with the colors swapped."""
    x = film.copy()
    x[:, [0, 2]] *= -1
    x[:, 3:] = -np.concatenate([film[:, 23:], film[:, 3:23]], 1)
    return x


def shifts(path):
    """Start, film and entry side of every shift in a published run."""
    path = Path(path)
    doc = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
    films = json.loads(gzip.decompress(path.with_name(path.name + ".json.gz").read_bytes()))
    for j, (leg, film) in enumerate(zip(doc["legs"], films)):
        yield leg["start"], np.array(film), np.array(leg["roles"]), 5 * (j % 2)


def bots(runs):
    """Carries of each brain by start. An exact copy of a shift counts once, also with the colors swapped."""
    rows, time, seen = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(float)), set()
    for path, (entry, rival) in runs.items():
        for start, film, roles, me in shifts(path):
            x = film / 100
            people = x[:, 3:].reshape(len(x), 10, 4)
            found = carries(x[:, :3], people[..., :2], people[..., 2:], (roles != 0) & FORWARDS)
            for slot, name in ((me, entry), (5 - me, rival)):
                view = film if slot == 0 else turned(film)
                key = name, view.tobytes()
                if key not in seen:
                    seen.add(key)
                    rows[name][start].append(found[found[:, 0] == slot])
                    time[name][start] += len(film) / HZ
    return {name: ([np.concatenate(v) for v in by.values()], list(time[name].values())) for name, by in rows.items()}


def people():
    """Carries by game, seconds of play for one skater, and whether the team scored soon after each carry."""
    from research.when_to_shoot.run import scorers
    rows, seconds, scored = [], [], []
    for name in games("train"):
        g = load(name)
        goal, mine, time = scorers(g), [], 0
        for k, (a, z) in enumerate(zip(g.start, g.start[1:])):
            if z - a < HZ:
                continue
            body, puck = g.body[a:z].astype(float), g.puck[a:z].astype(float)
            found = carries(puck, body[:, :, :2], body[:, :, 7:10:2], FORWARDS)
            side = np.where(found[:, 0] < 5, 1, -1)
            scored.append((side == goal[k]) & (z - 1 - a - found[:, 5] <= GOAL * HZ))
            mine.append(found)
            time += (z - a) / HZ
        rows.append(np.concatenate(mine))
        seconds.append(time * FORWARDS.sum())
    return rows, seconds, np.concatenate(scored)


def show(name, s, h=None):
    m, p = s["per_minute"], s["per_second_held"]
    line = f"{name:33} {s['carries']:6} carries  held {s['held']:5.1f} s/min  {m[0]:6.1f} m/min [{m[1]:.1f}, {m[2]:.1f}]  {p[0]:5.2f} m per second held [{p[1]:.2f}, {p[2]:.2f}]"
    print(line)
    if h:
        print(f"{'':33} {h['carries']:6} longer ones, {h['pace']:.2f} m/s.  " + ",  ".join(f"{k} {h[k]['share']:.0%}: {h[k]['pace']:.2f}" for k in HEADINGS))


def main():
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            for name, (rows, seconds) in bots({path: ("entry", "rival")}).items():
                show(name, summary(rows, seconds))
        return
    report = {"bots": {}, "people": None}
    played = bots({RUNS / k: v for k, v in DUELS.items()})
    for name, (rows, seconds) in played.items():
        report["bots"][name] = {"all": summary(rows, seconds), "longer": headings(np.concatenate(rows))}
        show(name, *report["bots"][name].values())
    report["later"] = {}
    for run, names in LATER.items():
        for name, (rows, seconds) in bots({RUNS / run: names}).items():
            report["later"][f"{run}: {name}"] = summary(rows, seconds)
            show(f"{run}: {name}", report["later"][f"{run}: {name}"])
    rows, seconds, scored = people()
    every = np.concatenate(rows)
    report["people"] = {"all": summary(rows, seconds), "longer": headings(every)}
    show("People", *report["people"].values())
    # A brain that picked up its pucks skating the way people do, but then carried them as it does now
    mix = [report["people"]["longer"][k]["share"] for k in HEADINGS]
    report["same_headings_as_people"] = {n: as_people(played[n][0], mix) for n, v in report["bots"].items() if v["longer"]["carries"] >= 40}
    print("With the headings of people:", report["same_headings_as_people"])
    far = every[:, 3] >= DEEP
    report["goal_within_10_s"] = {}
    for label, pick in (("lost ground", every[:, 2] < 0), ("gained 0 to 5 m", (every[:, 2] >= 0) & (every[:, 2] < 5)), ("gained 5 m or more", every[:, 2] >= 5)):
        report["goal_within_10_s"][label] = [int((far & pick).sum()), round(float(scored[far & pick].mean()), 4)]
    print("People, goal within 10 s after a carry that", report["goal_within_10_s"])
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
