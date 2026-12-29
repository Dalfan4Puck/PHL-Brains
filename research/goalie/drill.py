"""What beats the house goalie in Codex's shooting drill, and where the numbers in examples/finish/goalie.py come from. Needs numpy.

    python -m research.goalie.drill --fetch    the first time: 65 MB of recorded shots, checked against their SHA-256
    python -m research.goalie.drill            ten seconds

Uses the 347 menus of 16 swings that taught the save rule, and adds its part to results.json.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import numpy as np

from examples.finish import goalie as house
from examples.finish.train import FAR, NEAR
from research.flight import bank, finalists, keeper

from .run import DRAWS, HERE, NET, films, interval

CLOSE, HARD = 8, 32                                         # metres, and metres per second
GAPS, HEIGHTS = ((0, .6), (.6, 1.2), (1.2, 99)), ((0, .4), (.4, .7), (.7, 99))
PIECES, FREE = (3, 8, 15, 25, 40), .09                      # hundredths of a second, and the lowest height of a puck that flies free
TRY = np.diag([1e-3, 1e-2, 1e-2])
LEAVES = (25, 30), (30, 35), (35, 40), (40, 99)             # metres per second at the last touch


def menus(folder, fetch):
    """Both files with the game of every menu."""
    game = finalists.data(folder, fetch=fetch)["game"]
    for count, near in ((FAR, False), (NEAR, True)):
        d = keeper.data(count, folder, near=near, fetch=fetch)
        yield near, d, d["game"] if near else game[d["index"]]


def fly(law, place, speed, seconds, steps=24):
    """The puck in the air: it slows by law[0] of its speed per second, and by law[1] times what is above law[2]."""
    p, v, h = place.copy(), speed.copy(), (seconds / steps)[:, None]
    for _ in range(steps):
        total = np.linalg.norm(v, axis=1, keepdims=True)
        change = -(law[0] + law[1] * np.maximum(total - law[2], 0) / total) * v
        change[:, 1] -= house.G
        new = v + change * h
        p, v = p + (v + new) / 2 * h, new
    return p, v


def air(found):
    """The three numbers of the flight, fitted on the games with even numbers and checked on the others."""
    rows, games = [], []
    for _, d, game in found:
        for i, j in np.argwhere(d["shot"][..., 0] > 0):
            film, a, end = keeper.clip(d, i, j)[:, :6].astype(float), int(d["shot"][i, j, 1]) + 1, int(d["shot"][i, j, 11])
            for n in PIECES:
                if a + n < min(end - 2, len(film)) and film[a:a + n + 1, 1].min() > FREE:
                    rows.append((n / 100, *film[a], *film[a + n]))
                    games.append(game[i])
    r, even = np.array(rows), np.array(games) % 2 == 0

    def miss(law, k):
        p, v = fly(law, r[k, 1:4], r[k, 4:7], r[k, 0])
        return np.concatenate([(p - r[k, 7:10]) / .1, (v - r[k, 10:13]) / .5], 1).ravel()

    law = np.array([.3, 8., 28.])
    for _ in range(40):
        off = miss(law, even)
        weight = (1 + off ** 2) ** -.25                     # far misses count less: the puck may have brushed something
        slope = np.stack([(miss(law + e, even) - off) / e.sum() for e in TRY], 1)
        step = np.linalg.lstsq(slope * weight[:, None], -off * weight, rcond=None)[0]
        law = law + step
        if np.abs(step).max() < 1e-5:
            break
    k = ~even & (r[:, 0] == .25)
    p, v = fly(law, r[k, 1:4], r[k, 4:7], r[k, 0])

    return dict(pieces=len(r), slows=law[0], brakes=law[1], fast=law[2], shipped=[house.SLOWS, house.BRAKES, house.FAST],
                off_after_a_quarter_second=dict(pieces=int(k.sum()), metres=float(np.median(np.linalg.norm(p - r[k, 7:10], axis=1))),
                                                speed=float(np.median(np.linalg.norm(v - r[k, 10:13], axis=1)))),
                seen=slower(found))


def slower(found):
    """How fast the recorded pucks still are 0.3 s after the last touch. No law, only the recording."""
    rows = []
    for _, d, _ in found:
        for i, j in np.argwhere(d["shot"][..., 0] > 0):
            film, a, end = keeper.clip(d, i, j)[:, :6].astype(float), int(d["shot"][i, j, 1]) + 1, int(d["shot"][i, j, 11])
            if a + 30 < min(end - 2, len(film)):
                rows.append((np.linalg.norm(film[a, 3:]), np.linalg.norm(film[a + 30, 3:]), math.hypot(*(film[a + 30] - film[a])[[0, 2]])))
    r = np.array(rows)
    return [dict(leaves=[a, b], shots=int(k.sum()), middle=float(np.median(r[k, 0])), after_03=float(np.median(r[k, 1])), metres=float(np.median(r[k, 2])))
            for a, b in LEAVES for k in [(r[:, 0] >= a) & (r[:, 0] < b)]]


def shots(found):
    """Every shot on target: game, goal, distance, how far its line passes from his body, how high it is there, and its speed.
    Height and gap come from the last touch alone, so they mean the same for a goal and for a save."""
    rows = []
    for near, d, game in found:
        e = d["shot"]
        for i, j in np.argwhere((e[..., 0] > 0) & (e[..., 4] > 0) & np.isin(e[..., 7], (1, 2, 6))):
            a = keeper.clip(d, i, j)[int(e[i, j, 1])].astype(float)
            gap, _, _, high = house.beside((a[18], NET - a[20], a[25], -a[27]), (a[0], NET - a[2]), e[i, j, 9], math.hypot(a[3], a[5]), a[4], a[1])
            rows.append((game[i], e[i, j, 7] != 2, math.hypot(a[0], NET - a[2]), gap, high, e[i, j, 3], 1000 * near + i))
    return np.array(rows, float)


def odds(rows):
    """What changes the odds of a goal at the same distance and the same gap: 0.3 m more height, and a hard shot instead of a softer one."""
    x = np.column_stack([np.ones(len(rows)), np.log(rows[:, 2]), np.minimum(rows[:, 3], 2), rows[:, 4], rows[:, 5] >= HARD])
    w = np.zeros(x.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-x @ w))
        w += np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(w)), x.T @ (rows[:, 1] - p))
    return [math.exp(.3 * w[3]), math.exp(w[4])]


def beats(rows):
    near = rows[rows[:, 2] < CLOSE]
    goal, gap, high = near[:, 1] > 0, near[:, 3], near[:, 4]

    def count(k, goal=goal):
        return [int(goal[k].sum()), int(k.sum())]

    def sure(rows):
        """The two odds, each with its 95% interval from drawing whole games."""
        names, rng = np.unique(rows[:, 0]), np.random.default_rng(1)
        of = {n: rows[rows[:, 0] == n] for n in names}
        drawn = np.array([odds(np.concatenate([of[n] for n in rng.choice(names, len(names))])) for _ in range(DRAWS // 4)])
        return [[v, *interval(drawn[:, k])] for k, v in enumerate(odds(rows))]

    hard, every = rows[:, 5] >= HARD, rows[:, 1] > 0
    return dict(on_target=len(rows), goals=int(every.sum()), games=len(np.unique(rows[:, 0])), close=count(gap >= 0), close_menus=len(np.unique(near[:, 6])),
                beside_him=[dict(metres=[a, b], all=count((gap >= a) & (gap < b)),
                                 low_middle_high=[count((gap >= a) & (gap < b) & (high >= c) & (high < d)) for c, d in HEIGHTS]) for a, b in GAPS],
                height_only=[count((high >= c) & (high < d)) for c, d in HEIGHTS], odds_per_30_cm_higher=sure(near)[0],
                hard=count(hard, every), softer=count(~hard, every), odds_when_hard=sure(rows)[1])


def pace(goalie):
    """His speed in each picture of a film, over 0.2 s."""
    v = np.full(len(goalie), np.nan)
    v[3:-3] = np.hypot(*(goalie[6:] - goalie[:-6]).T) * 5
    return v


def place(found):
    """Where the goalie is and how fast he moves: at the start of the close menus, and in our matches with the puck as near."""
    k = next(d["keeper"][:, 0].astype(float) for near, d, _ in found if near)
    drill = np.column_stack([NET - k[:, 6], np.hypot(k[:, 11], k[:, 13])])
    rows = []
    for r in films():
        away = np.hypot(r["puck"][:, 0], r["puck"][:, 2])
        keep = (r["puck"][:, 2] > .8) & (np.arange(len(away)) >= 30)                                # not the first second of a shift
        rows.append(np.column_stack([away, r["puck"][:, 0] / np.maximum(away, .5), r["goalie"], pace(r["goalie"])])[keep])
    m = np.concatenate(rows)
    m = m[np.isfinite(m).all(1)]
    match, still = m[(m[:, 0] > 2) & (m[:, 0] < 10)], m[(m[:, 0] >= 16) & (m[:, 0] < 30) & (m[:, 4] < .5)]
    calm = match[match[:, 4] < .5]

    def says(out, speed):
        return dict(pictures=len(out), metres_out=float(np.median(out)), faster_than_3=float((speed > 3).mean()))

    def stands(q):
        return dict(out=float(np.median(q[:, 3])), per_sine=float(q[:, 1] @ q[:, 2] / (q[:, 1] @ q[:, 1])))

    return dict(drill=says(*drill.T), match=says(match[:, 3], match[:, 4]), stands=stands(still), stands_when_the_puck_is_close=stands(calm),
                shipped=[house.STANDS, house.TURNS])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    found = list(menus(a.folder, a.fetch))
    target = HERE / "results.json"
    report = json.loads(target.read_text(encoding="utf-8"))
    report["drill"] = json.loads(json.dumps(dict(beats=beats(shots(found)), place=place(found), air=air(found))),
                                 parse_float=lambda v: float(f"{float(v):.4g}"))
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["drill"], indent=1))


if __name__ == "__main__":
    main()
