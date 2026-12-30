"""Does it matter whether the net is on his stick side, and how do people turn to it? About a minute.

    python -m examples.rink all --fetch
    python -m examples.rink lines --fetch
    python -m research.approach.sides

People: every entry of run.py, by the side the net was on one second before the line. And carries of 1.5 seconds that
start 22 to 45 m out with the net well off the nose, to see whether they turn gently or hard.
Cradle: every moment on the recordings D01 to D04 when he has the puck more than 22 m out. His feet add two wishes, to
turn to the net and to curl after the puck (research/cradle/make_cradle.py). Both are worked out here again.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from .run import CLOSE, HZ, LINE, NET, SKATERS, c, from_tape, people, seen

HERE = Path(__file__).resolve().parent
SERIES = {"cradle-gather": "1v1 against Gather", "cradle-lines": "2v2 against Rush", "cradle-full": "5v5 against Rush"}
TURN, CURL, RIDE, ROOM = 1.2, 1.6, .3, 1.7      # from make_cradle.py
SIDES = (("stick side", 1), ("other side", -1))
SETTLED, FOLLOW, HARD = 8, 45, .75              # ticks with the puck before a carry counts, ticks we follow it, rad/s
PACE = (-9, .25), (.25, .6), (.6, .9), (.9, 9)  # mean turn toward the net over the carry, rad/s
AHEAD = 10                                      # degrees: closer to his nose the net is on neither side


def outcomes(found, rng):
    """How entries end by the side of the net one second before the line, in % of entries. Games are drawn again."""
    rows = []
    for e in found:
        if e.at >= HZ and c(e.rows[e.at - HZ:e.at], "own").any():
            rows.append((e.group, np.sign(c(e.rows[e.at - HZ], "face")), e.end == 0, e.end <= 1, e.end == 2,
                         e.end in (2, 3, 6)))
    rows = np.array(rows, float)
    games = [np.flatnonzero(rows[:, 0] == g) for g in np.unique(rows[:, 0])]
    draws = [np.concatenate([games[j] for j in rng.integers(len(games), size=len(games))]) for _ in range(1000)]
    names = "on target", "hard shot", "lost to a rival", "lost, loose or with the goalie"

    def share(index, sign):
        return 100 * rows[index][rows[index, 1] == sign, 2:].mean(0)
    gap = np.percentile([share(d, 1) - share(d, -1) for d in draws], (2.5, 97.5), axis=0)
    every = np.arange(len(rows))
    return {"entries": {k: int((rows[:, 1] == s).sum()) for k, s in SIDES},
            **{n: {**{k: round(share(every, s)[i], 1) for k, s in SIDES}, "difference": gap[:, i].round(1).tolist()}
               for i, n in enumerate(names)}}


def carries(rows):
    """Where the puck lies and how he turns. Turning is in radians a second, + is toward the net."""
    out = {}
    for name, sign in SIDES:
        q = rows[sign * c(rows, "face") > AHEAD]
        net = np.clip(np.radians(c(q, "face")), -TURN, TURN)
        curl = np.clip(CURL * (c(q, "puck_side") - RIDE), -ROOM, ROOM)
        turn = sign * c(q, "turn")
        out[name] = {"seconds": round(len(q) / HZ, 1),
                     "puck on the backhand, %": round(100 * float((c(q, "puck_side") < 0).mean())),
                     "he turns": round(float(turn.mean()), 2),
                     "wish to turn to the net": round(float(sign * net.mean()), 2),
                     "wish to curl after the puck": round(float(sign * curl.mean()), 2)}
    return out


def turns(name):
    """Two lists for one game. Carries: side, mean turn, hardest 0.2 s, hard and whole turning toward the net, still has
    the puck, a rival had it. Single hard turns: side, seconds, seconds with the puck before, still has it after."""
    from research.replays import load
    game, carried, single = load(name), [], []
    for k, part in enumerate(game.stretches()):
        p, b, flag = game.puck[part].astype(float), game.body[part].astype(float), game.flag[part]
        gap = np.linalg.norm(b[:, :, 7:10] - p[:, None, :3], axis=2)
        own = np.where(gap.min(1) < CLOSE, gap.argmin(1), -1)
        for me in np.flatnonzero(SKATERS):
            end, has = 1 if me < 5 else -1, own == me
            away = np.hypot(b[:, me, 0], end * NET - b[:, me, 1])
            there = has & (away > LINE) & (away < 45)
            there[-FOLLOW:] = False
            if not there.any():
                continue
            q = seen(p, b, flag, gap, own, me, end, game.hand[k][me], SKATERS)
            face, turn, down = c(q, "face"), c(q, "turn"), c(q, "fallen") > 0
            settled, after = np.convolve(has, np.ones(SETTLED + 1), "full")[:len(p)] > SETTLED + .5, 0
            for t in np.flatnonzero(there & settled & (abs(face) > 25) & (abs(face) < 100)):
                now = slice(t, t + FOLLOW)
                if t < after or down[now].any():
                    continue
                side, after = np.sign(face[t]), t + FOLLOW
                toward, owner = side * turn[now], own[now]
                hardest = np.convolve(toward, np.ones(6) / 6, "valid").max()
                carried.append((side, toward.mean(), hardest, toward[toward > HARD].sum(), np.maximum(toward, 0).sum(),
                                (owner[-8:] == me).mean() > .5, (owner[owner >= 0] // 5 != me // 5).any()))
            for side in (1, -1):
                hard = side * turn > HARD
                for t in np.flatnonzero(there & hard & ~np.r_[False, hard[:-1]] & (side * face > 20)):
                    stop = t + int(np.argmin(np.r_[hard[t:], False]))
                    if stop - t < 3 or stop + 10 > len(p) or down[t:stop].any():
                        continue
                    before = has[max(0, t - HZ):t + 1][::-1]
                    before = len(before) if before.all() else int(np.argmin(before))
                    single.append((side, (stop - t) / HZ, before / HZ, has[stop + 3:stop + 10].mean() > .5))
    return carried, single


def bursts():
    from research.replays import games
    with ProcessPoolExecutor(2) as pool:
        found = pool.map(turns, games("train"), chunksize=6)
        carried, single = (np.array(sum(part, []), float) for part in zip(*found))
    out = {}
    for name, sign in SIDES:
        q, one = carried[carried[:, 0] == sign], single[single[:, 0] == sign]
        out[name] = {"carries": len(q), "mean turn toward the net": round(q[:, 1].mean(), 2),
                     "hardest 0.2 s, quarters": np.percentile(q[:, 2], (25, 50, 75)).round(2).tolist(),
                     "turning done faster than 0.75 rad/s, %": round(100 * q[:, 3].sum() / q[:, 4].sum()),
                     "by mean turn: carries, still has it %, a rival had it %": [
                         [int(k.sum()), *(100 * q[k, 5:].mean(0)).round().astype(int).tolist()]
                         for low, high in PACE for k in [(q[:, 1] >= low) & (q[:, 1] < high)]],
                     "single hard turns": len(one),
                     "seconds, quarters": np.percentile(one[:, 1], (25, 50, 75)).round(2).tolist()}
        for label, column, steps in (("by length", 1, (0, .2, .7, 99)),
                                     ("by seconds with the puck before", 2, (0, .2, .4, 99))):
            kept = [one[(one[:, column] >= low) & (one[:, column] < high), 3] for low, high in zip(steps, steps[1:])]
            out[name][f"{label}: from, turns, still has it 0.2 s later %"] = [
                [low, len(k), round(100 * k.mean())] for low, k in zip(steps, kept)]
    return out


def recorded(folder):
    from examples.rink import readings
    out = {}
    for series, label in SERIES.items():
        kept = []
        for j, leg, tape in readings(series, folder):
            if leg["check"]:
                continue
            roles = np.array(leg["roles"])
            game, me = from_tape(tape, roles), 5 * ((j - 1) % 2)
            gap = np.linalg.norm(game.body[:, :, 7:10] - game.puck[:, None, :3], axis=2)
            gap[:, roles == 0] = 99
            own = np.where(gap.min(1) < CLOSE, gap.argmin(1), -1)
            q = seen(game.puck, game.body, game.flag, gap, own, me, 1 if me < 5 else -1, game.hand[0][me],
                     SKATERS & (roles > 0))
            kept.append(q[(c(q, "own") > 0) & (c(q, "range") > LINE) & (c(q, "fallen") < .5)])
        out[label] = carries(np.concatenate(kept))
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", type=Path, default=Path("local/rink"))
    found = people()
    before = [e.rows[max(0, e.at - 45):e.at] for e in found]
    before = np.concatenate([q[c(q, "own") > 0] for q in before])
    human = {name: {k: v for k, v in part.items() if "wish" not in k} for name, part in carries(before).items()}
    out = {"entries of people": outcomes(found, np.random.default_rng(1)),
           "people, 1.5 seconds before the line": human, "how people turn to the net": bursts(),
           "Cradle, more than 22 m out": recorded(p.parse_args().folder)}
    (HERE / "sides.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
