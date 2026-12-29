"""Which way do people face when they shoot after a carry? Needs numpy and the training packs 1 to 12.

    python -m research.approach.aim

About a minute. We take every hard shot from 5 to 23 metres and look at the shooter five decisions before the puck
speeds up. He must have had the puck for at least six of the eight decisions up to then. Angles carry a sign: + is
toward the side of his stick. The shooter's angle is the one of run.py: from the shoulder to the puck, against the puck
to the net. The numbers go to aim.json.
"""
from pathlib import Path
import json

import numpy as np

from research.approach.practice import holder
from research.approach.run import NET, SKATERS, shots
from research.replays import games, load

BEFORE, WINDOW, HAD = 5, 8, .7          # decisions before the shot, how long we look back, share of them with the puck
NEAR, FAR = 5, 23
CUTS = (-180, -60, -40, -25, -10, 10, 25, 40, 60, 180)
COLUMNS = "net off the nose", "path off the net", "puck to the stick side", "puck ahead", "shooter's angle", "metres to the net"


def look(puck, body, me, hand):
    """One moment in the order of COLUMNS."""
    to = np.array([-body[me, 0], (1 if me < 5 else -1) * NET - body[me, 1]])
    nose, way = body[me, 4:6], body[me, 2:4]
    right = np.array([nose[1], -nose[0]])

    def off(d):
        return np.degrees(np.arctan2(to[0] * d[1] - to[1] * d[0], to @ d)) * hand

    rel = puck[[0, 2]] - body[me, :2]
    side, ahead, net_side, net_ahead = rel @ right * hand, rel @ nose, to @ right * hand, to @ nose
    s = 1 if net_side < side else -1
    angle = np.arctan2(s * (side + .5), ahead - .3) - np.arctan2(s * (net_side - side), net_ahead - ahead)
    return off(nose), off(way), side, ahead, np.degrees(angle), np.hypot(*to)


def found(names):
    """Every shot after a carry: its game, was it on target, and the moment before it."""
    for name in names:
        game = load(name)
        for k, part in enumerate(game.stretches()):
            puck, body = game.puck[part].astype(float), game.body[part].astype(float)
            if len(puck) < 30:
                continue
            gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=2)
            own = holder(puck, body)
            for shot in shots(puck, gap, np.linalg.norm(body[:, :, 2:4], axis=2), SKATERS):
                t, me = shot["frame"] - BEFORE, shot["actor"]
                if t < 30 or not NEAR < shot["depth"] < FAR or (own[t - WINDOW + 1:t + 1] == me).mean() <= HAD:
                    continue
                yield name, shot["target"], look(puck[t], body[t], me, game.hand[k][me])


def table(rows):
    game, hit, v = (np.array(x) for x in zip(*rows))
    parts, rng = [np.flatnonzero(game == g) for g in np.unique(game)], np.random.default_rng(3)
    draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(1000)]

    def share(m):
        return [round(float(x), 3) for x in (m.mean(), *np.quantile([m[d].mean() for d in draws], (.025, .975)))]

    off = v[:, 0]
    return dict(shots=len(v), on_target=share(hit), away_from_the_stick=share(off < -10), straight_ahead=share(abs(off) <= 10),
                stick_side=share(off > 10),
                quartiles={k: [round(float(x), 2) for x in np.percentile(v[:, i], (25, 50, 75))] for i, k in enumerate(COLUMNS)},
                size_of_the_angle=[round(float(x), 1) for x in np.percentile(abs(off), (25, 50, 75))],
                by_angle=[dict(net=[a, b], share=round(float(m.mean()), 3), on_target=round(float(hit[m].mean()), 3),
                               puck_side=round(float(np.median(v[m, 2])), 2), shooters_angle=round(float(np.median(v[m, 4]))))
                          for a, b in zip(CUTS, CUTS[1:]) if (m := (off >= a) & (off < b)).any()])


def main():
    names = games("train")
    out = {"packs 1-8": table(list(found(names[:80]))), "packs 9-12": table(list(found(names[80:120])))}
    Path(__file__).with_name("aim.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, {a: b for a, b in r.items() if a != "by_angle"})
        for row in r["by_angle"]:
            print("  ", row)


if __name__ == "__main__":
    main()
