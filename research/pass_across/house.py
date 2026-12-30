"""The house goalie after a pass across: how late is he, and how many perfect shots would beat him? Without the game.

    python -m research.pass_across.house local/pass-house.npz        needs PyTorch, SciPy and the public house weights
                                                                     (python -m phl_brains match verify fetches them)
The first run plays the goalie, half a minute, and keeps where he stood. The next ones only count and need NumPy.

The puck lies at A for two seconds, slides to B like a perfect pass and stays there. The 72 pairs of places are those of drill.py. The
goalie is the real network with a body that skates without the game (research/late_goalie, by CLAUDE-DEKE). He cannot touch the puck, so
the save rule of examples/finish says whether a shot would beat him from where he stands when it leaves.
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples.finish.goalie import SLOWS
from phl_brains.ctu.geometry import NET
from phl_brains.ctu.protocol import timing

from .drill import AIMS, FLOOR, GROUPS, POSES, SETTLE, SHOT, SPEEDS, WAITS, begin, cases, lift

LONGEST, HOLD = 90, 24                                 # decisions: the longest pass, and how long he is watched after it arrived


def slide(a, b, speed):
    """Puck rows for every decision: from A to B with this speed, then at rest. And the decision at which it arrives."""
    n, way = len(a), np.linalg.norm(b - a, axis=1)
    unit, gone, before, v = (b - a) / way[:, None], np.zeros(n), np.zeros(n), np.full(n, float(speed))
    puck, arrives = np.zeros((n, LONGEST + HOLD + 1, 6)), np.full(n, -1)
    puck[:, :, 1] = FLOOR
    for k in range(LONGEST + HOLD + 1):
        arrives[(arrives < 0) & (k > 0) & (way - gone < (gone - before) / 2)] = k
        on = (arrives < 0)[:, None]
        at, pace = np.where(on, a + unit * gone[:, None], b), np.where(on, unit * v[:, None], 0)
        puck[:, k, 0], puck[:, k, 2], puck[:, k, 3], puck[:, k, 5] = at[:, 0], NET - at[:, 1], pace[:, 0], -pace[:, 1]
        before = gone.copy()
        for _ in range(timing(k)):
            v *= 1 - .01 * SLOWS
            gone = gone + .01 * v
    return puck, arrives


def play():
    from research.late_goalie.house_goalie import Live, opening, quiet_torch
    c = cases()
    a, b, n = c[:, :2], c[:, 2:4], len(c)
    man = np.array([begin(POSES[int(r[4])], r[:2]).b[-1, 0] for r in c], float)       # the only skater, 55 metres away

    def settled(place):
        starts = []
        for i in range(n):
            m = begin(POSES[int(c[i, 4])], place[i])
            m.f[:, 0] = np.arange(-33, 1)
            starts.append(opening(m.f, m.b[:, [0, 9]]))
        g = Live(starts)
        for _ in range(SETTLE):
            g.step(np.array([[x, FLOOR, NET - out, 0, 0, 0] for x, out in place]), man)
        return g

    with quiet_torch():
        kept, ready = dict(cases=c, home=settled(b).place), settled(a)
        for speed in SPEEDS:
            puck, arrives = slide(a, b, speed)
            g, where = ready.fork(range(n)), np.full((n, LONGEST + HOLD + 1, 4), np.nan)
            where[:, 0] = g.place
            for k in range(LONGEST + HOLD):
                on = np.flatnonzero(k < np.where(arrives < 0, LONGEST, arrives) + HOLD)
                g.step(puck[:, k], man, only=on)
                where[on, k + 1] = g.place[on]
            kept[f"{speed:g}"], kept[f"{speed:g} arrives"] = where, arrives
    return kept


def count(d, draws=4000):
    """Late: metres sideways from where he stands when the puck has been lying at B. Shots: the ten of drill.py, all with 30 m/s."""
    from examples.finish import weights
    from examples.finish.goalie import beaten, beside
    c, n, rule = d["cases"], len(d["cases"]), weights()["rule"]
    b, side, metres = c[:, 2:4], np.sign(c[:, 0] - c[:, 2]), np.hypot(*c[:, 2:4].T)
    pick = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), draws) / n
    to = np.array(AIMS)
    rise = np.array([[lift(np.hypot(x - p[0], p[1]), y) for x, y in to] for p in b])

    def row(he):
        chance = np.stack([beaten(*beside(he.T, b.T, to[j, 0], SHOT, rise[:, j], FLOOR), rule) for j in range(len(to))], 1)
        both = {k: [float(v.mean()), *np.quantile(pick @ v, (.025, .975)).tolist()] for k, v in (("all_ten", chance.mean(1)), ("best_one", chance.max(1)))}
        return dict(late=float(((he[:, 0] - d["home"][:, 0]) * side).mean()), **both, by_metres=[float(chance.mean(1)[(metres >= low) & (metres < high)].mean()) for low, high in GROUPS])

    out = {"cases": n, "at rest": row(d["home"])}
    for speed in SPEEDS:
        for wait in WAITS:
            out[f"{speed:g} m/s, {wait / 30:.1f} s"] = row(d[f"{speed:g}"][np.arange(n), d[f"{speed:g} arrives"] + wait])
    return out


def main():
    path = Path(sys.argv[1])
    if not path.exists():
        kept = play()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(f, **kept)
    with np.load(path, allow_pickle=False) as z:
        out = count({k: z[k] for k in z.files})
    file = Path(__file__).with_name("results.json")
    file.write_text(json.dumps({**json.loads(file.read_text() if file.exists() else "{}"), "house_goalie": out}, indent=1) + "\n")
    print("Pass        shot after    he is late    ten perfect shots    the best one of ten")
    for name, r in out.items():
        if name != "cases":
            print(f"{name.replace(', ', '      '):26s}{r['late']:.2f} m        {r['all_ten'][0]:.0%}                  {r['best_one'][0]:.0%}")


if __name__ == "__main__":
    main()
