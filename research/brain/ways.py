"""200 starts one second before a skater comes to a loose puck, cut from people's games. The yardstick for the stick begins there.

    from research.brain.ways import ways
    for name, opening, side in ways(): ...         a line-up, a finished Opening, and the side whose skater was on his way

    python -m research.brain.ways --write          chooses the set again. Needs the packs with G059 to G084 and G090 to G104

In whole shifts a brain comes to a loose puck three or four times a minute. Here it does so in nearly every start, so a count that takes
an hour in shifts takes some minutes. The rule for "comes to a loose puck" is that of research/loose_puck (CODEX): he crosses the circle
of 3 m round a puck that nobody has had for a third of a second, and no rival is within 5 m of it. Here nobody has had it for the whole
second. Half of the pucks are slow, as in the shifts of our brains.
The games are those of the openings to learn from (openings.py), never D01 to D06, never an exam, and not near the test starts
of research/more_starts. The others are cut away like there: the men nearest to the puck stay.
"""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import openings as deck
from . import starts as lib

FILES = [Path(__file__).resolve().parent / f"ways-{i}.npz" for i in (1, 2)]      # each under a megabyte
LINES = {"1v1": (50, 0), "2v1": (25, 25), "2v2": (50, 0), "3v3": (50, 0)}      # starts where the bigger side comes, and where the smaller one does
SPEED = (0, 3, 100), (3, 8, 70), (8, 99, 30)    # how fast the puck is when he crosses the circle, and how many starts. About the mix of run 1's brain in the game
BEFORE, PAST = 30, deck.PAST


def found(name):
    """The open ways of one game, one second before the circle: tick, slot, speed class of the puck. In a random order that is always the same."""
    from research.loose_puck.arrivals import approaches, human, ownership
    from research.replays import load
    game, out = load(name), []
    kept = lib.reserved(game)
    for k, play in enumerate(human(game)):
        if len(play.puck) < PAST + BEFORE + 60:
            continue
        p, b = [np.rint(z.astype(float) * 1000) / 1000 for z in (play.puck, play.body)]
        busy = np.r_[0, np.cumsum(ownership(p, b, play.flags, play.roles)[0] >= 0)]
        for r in approaches(play):
            t = r["frame"]
            tick = int(game.start[k]) + t - BEFORE
            if r["open"] and t >= PAST + BEFORE and busy[t] == busy[t - BEFORE] and not kept[tick]:
                out.append((tick, r["slot"], next(j for j, (a, b, _) in enumerate(SPEED) if a <= r["puck_speed"] < b)))
    return out


def choose(seed=0):
    from research.replays import ARRAYS
    rng, games = np.random.default_rng(seed), [f"G{g:03d}" for g in deck.SETS["learn"]]
    pool = {g: [v[i] for i in rng.permutation(len(v))] for g in games for v in [found(g)]}
    print(sum(map(len, pool.values())), "open ways with a loose puck for a second in", len(games), "games", flush=True)
    jobs = [(line, small) for line, n in LINES.items() for small, k in enumerate(n) for _ in range(k)]
    fast = rng.permutation([j for j, (_, _, n) in enumerate(SPEED) for _ in range(n)])
    jobs, out, taken, films = [(*jobs[i], fast[i]) for i in rng.permutation(len(jobs))], [], {g: [] for g in games}, {}
    order = [games[i] for i in rng.permutation(len(games))]
    for j, (line, small, speed) in enumerate(jobs):
        big, few = lib.lineup(line)
        for g in order[j % len(order):] + order[:j % len(order)]:
            for way in [w for w in pool[g] if w[2] == speed]:
                tick, slot, _ = way
                pool[g].remove(way)
                if any(abs(tick - t) < deck.APART for t in taken[g]):
                    continue
                if g not in films:
                    with np.load(ARRAYS / f"{g}.npz", allow_pickle=False) as z:
                        films[g] = z["ice"], np.cumsum(z["skaters"], -1).transpose(2, 0, 1), z["start"], z["hand"]
                ice, people, begin, hand = films[g]
                ice, v = ice[tick - PAST + 1:tick + 1], people[tick - PAST + 1:tick + 1]
                far = np.hypot(*(people[tick + BEFORE, :, :2] - films[g][0][tick + BEFORE, [0, 2]]).T)
                far[slot] = -1
                pick, turn = np.full(10, -1), (slot >= 5) != bool(small)                 # red has the extra men
                for first, side, n in zip((0, 5), (5, 0) if turn else (0, 5), (big, few)):
                    pick[first:first + n] = side + np.argsort(far[side:side + 4], kind="stable")[:n]
                    pick[first + 4] = side + 4
                there = pick >= 0
                v = np.where(there[:, None], v[:, pick], 0) * (deck.HALF_TURN if turn else 1)
                ice = ice * ([-1, 1, -1, -1, 1, -1] if turn else 1)
                if not deck.legal(v / np.r_[np.full(16, 1000.), np.ones(13)], ice / 1000, there):
                    continue
                roles = np.where(there, np.array([1, 1, 2, 2, 3] * 2)[pick], 0)
                roles[[0, 5]] = 1
                focus = int(np.flatnonzero(pick == slot)[0])
                k = np.searchsorted(begin, tick, "right") - 1
                out.append(dict(line=line, game=int(g[1:]), tick=tick, focus=focus, roles=roles.astype("i1"), hand=np.where(there, hand[k][pick], 0).astype("i1"), puck=ice.astype("i4"), people=v.astype("i4")))
                taken[g].append(tick)
                break
            else:
                continue
            break
        else:
            raise ValueError("Not enough ways")
    return out


def write(files=FILES):
    some = choose()
    for i, path in enumerate(files):
        part = some[i::len(files)]
        d = {k: np.array([q[k] for q in part]) for k in part[0]}
        d["people"], d["puck"] = np.diff(d["people"], axis=1, prepend=0).transpose(3, 0, 2, 1), np.diff(d["puck"], axis=1, prepend=0).transpose(2, 0, 1)
        np.savez_compressed(path, **d)
        print(path.name, len(part), "starts,", path.stat().st_size, "bytes")


@lru_cache(maxsize=1)
def ways():
    """Every start as (line-up, Opening, side of the skater on his way), in an order in which every part of the list is a fair part."""
    from phl_brains.ctu.openings import Opening
    parts = []
    for path in FILES:
        with np.load(path, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files})
    order = np.argsort(np.concatenate([np.arange(len(p["line"])) * len(parts) + i for i, p in enumerate(parts)]))
    d = {k: np.concatenate([p[k] for p in parts], axis=int(k in ("people", "puck"))) for k in parts[0]}
    people, puck = np.cumsum(d["people"], -1).transpose(1, 3, 2, 0)[order], np.cumsum(d["puck"], -1).transpose(1, 2, 0)[order]
    d = {k: v[order] for k, v in d.items() if k not in ("people", "puck")}
    out = []
    for row, line in enumerate(d["line"]):
        v, there = people[row].astype("f8"), d["roles"][row] > 0
        v[..., :16] /= 1000
        fill = np.where(there, np.arange(10), np.where(np.arange(10) % 5 == 4, 9, 0))      # an empty place borrows a man for the rebuilding, like openings.py
        b = deck.rb.rebuild(v[:, fill], np.tile(d["hand"][row][fill].astype("f8"), (PAST, 1)), deck.rules()).astype("f4") * there[:, None]
        f = np.zeros((PAST, 12), "f4")
        f[:, 0], f[:, 4:10] = np.arange(1 - PAST, 1), puck[row] / 1000
        deck.rb.validate(b[-1])
        name = f"WAY-{line}-G{d['game'][row]:03d}-{d['tick'][row]}"
        out.append((str(line), Opening(name, "loose", int(d["focus"][row]), f, b, d["roles"][row], np.array([0, 0, 0, 1, 0, 0, 0], "f4"), f"{line}-g"), int(d["focus"][row]) // 5))
    return out


if __name__ == "__main__":
    ask = ArgumentParser(description=__doc__)
    ask.add_argument("--write", action="store_true")
    if ask.parse_args().write:
        write()
    from collections import Counter
    print(Counter((line, "red" if side == 0 else "blue") for line, _, side in ways()))
