"""Every tenth of a second with the puck on a stick, seen through the eyes of the pass part (research/brain/passer.py), and what came of it.

    python -m research.pass_moments.rows people people.npz 1-84           people's games. research/replays.py fetches the packs
    python -m research.pass_moments.rows tapes tapes.npz NAME ...         our tapes with the house player's own log of choices
                                          [--tapes FOLDER] [--logs FOLDER]

NAME is one of the eight bench packs, whose log lies in examples/bench.csv, or a pack of research.brain.passes.recorded (link-NAME, stock-NAME).
For those --logs is the folder that logs.py fills: it asks the house player again on the tapes. Starts D01 and D02 are left out.

One row: table (see NAMES), him 21, mate 4 x 16, how 4 x 6 x 8, ok 4, the numbers of passer.facts().
"""
from argparse import ArgumentParser
from pathlib import Path
import csv

import numpy as np

from research.brain import passer, passes

CLOSED = "D01", "D02"
STEP, WINDOW, LATER = 3, 15, 150                    # samples between two rows, before a pass, and until a shot counts
SOON = 90                                           # samples until the place is looked at again
# The place of the puck in goals: for us minus against within ten seconds. Fitted on G001 to G084, as in passes.py
SCORES = [-1.52, .493, .159, -.246, -.128, .451, .718, -1.626]
CONCEDES = [-3.747, .462, -.335, .432, .31, -.529, -.838, .869]
ACTIONS = "carry", "hold", "handle", "pass", "shoot"
NAMES = ("source leg side t seat many few far x "           # the game or 1000 + pack, stretch or 100 * start + shift, side, sample, who, how many, where
         "now after1 after3 after5 ours1 ours3 shot5 on5 against5 won left "      # the worth of the place now and later, whose puck, shots, the goal at the end
         "to wait speed arrived kept "                      # the pass that leaves within half a second: to whom, when, how fast, what became of it
         "planned plan_to plan_wait custom").split()        # the same out of the house player's log


def clip(tape, roles):
    """The state of the game's own tapes as a Clip."""
    from phl_brains.ctu.geometry import blade, body_axes
    b = tape["b"]
    tip, move = blade(b)
    body = np.concatenate((b[..., [4, 6, 11, 13]], body_axes(b)[1], b[..., [17]], tip, move), -1)
    return passes.Clip(tape["f"][:, 4:10], body * (b[..., 0:1] != 0), roles, b[..., 3])


def shots(g):
    """Every shot at a net: sample, side, on target. It leaves a stick with 11 m/s or more and its line comes within 0.8 m of the net."""
    out, when = [], np.flatnonzero(g.touch >= 0)
    for side, team, _, _ in g.teams:
        q, v, *_ = passes.view(g, side)
        for k, t in enumerate(when):
            after = int(when[k + 1]) if k + 1 < len(when) else -1
            if g.touch[t] not in team or after == t + 1 or t + 2 >= g.n:
                continue
            s = min(t + 2, after - 1) if after > 0 else t + 2
            u, at = v[s], q[s]
            ahead = at[1] / -u[1] if u[1] < -1 else passes.FAR
            if ahead < 2.5 and np.hypot(*u) > 11 and at[1] < 30:
                wide, high = abs(at[0] + u[0] * ahead), g.puck[s, 1] + g.puck[s, 4] * ahead - 4.905 * ahead ** 2
                if wide < passes.HALF + .8 and high < passes.HEIGHT + .6:
                    out.append((t, side, wide < passes.HALF and high < passes.HEIGHT))
    return np.array(out, float).reshape(-1, 3)


def worth(g, side, team, foes):
    """For every sample: goals for us minus against, by the man on the puck (or nearest to it) and where he is."""
    q, _, men, pace, _, tips = passes.view(g, side)
    near = g.gap.copy()
    near[:, [4, 9]] = passes.FAR
    t, who = np.arange(g.n), np.where(g.owner >= 0, g.owner, near.argmin(1))
    say = lambda x: passes.odds(x, SCORES) - passes.odds(x, CONCEDES)
    us = say(passes.stand(q, pace[t, who], men, tips, foes))
    them = say(passes.stand(passes.turned(q), -pace[t, who], passes.turned(men), passes.turned(tips), team))
    return np.where(np.isin(who, team), us, -them)


def held(seat, slack=12):
    """Decisions that the same man has had the puck. Short breaks do not count, as in Passer.step."""
    out, who, since, last = np.zeros(len(seat)), -1, 0, -99
    for t, s in enumerate(seat):
        if s >= 0:
            if s != who or t - last > slack:
                who, since = s, t
            out[t], last = t - since, t
    return out


def rows(g, flag, hand, source, leg, won=0, log=None):
    """All rows of one stretch of play. won: 1 or -1 when it ended with a goal of that side. log: the house player's choices."""
    import torch
    from research.brain.see import look
    f = lambda x: torch.tensor(np.asarray(x, "f4"))
    n, out, tried, fired = g.n, [], passes.find(g), shots(g)
    slip = np.linalg.norm(g.body[:, :, 2:4] - g.puck[:, None, [3, 5]], axis=2)
    has = (g.gap < .88) & (slip < 8) & (g.puck[:, 1:2] < .5) & g.on
    has[:, [4, 9]] = False
    for side, team, foes, _ in g.teams:
        a = 0 if side > 0 else 5
        gap = np.where(has[:, a:a + 4], g.gap[:, a:a + 4], 99)
        seat = np.where(gap.min(1) < 99, gap.argmin(1), -1)
        t = np.flatnonzero((seat >= 0) & (np.arange(n) >= 3))
        t = t[t % STEP == 0]
        if len(team) < 2 or not len(t):
            continue
        many, zero = len(t), torch.zeros(len(t))
        obs = look(f(g.puck[t]), f(g.body[t]), f(flag[t]), f(np.tile(hand, (many, 1))), torch.tensor(np.tile(g.roles, (many, 1)).astype("i8")),
                   f(g.body[t - 3]), f(flag[t - 3]), zero, zero)[:, a // 5].numpy()
        who, him, mate, how, ok, _ = passer.facts(obs, held(seat)[t] / 30)
        assert (who == seat[t]).all()
        v, last = worth(g, side, team, foes), np.maximum.accumulate(np.where(g.owner >= 0, np.arange(n), 0))
        ours = np.isin(g.owner[last], team).astype(float)
        later = lambda d, z: np.where(t + d < n, z[np.minimum(t + d, n - 1)], np.nan)
        soon = lambda z: np.where(t + LATER < n, np.searchsorted(z, t + LATER, "right") > np.searchsorted(z, t), np.nan)
        mine, theirs = (np.sort(fired[fired[:, 1] == k, 0]) for k in (side, -side))
        good = np.sort(fired[(fired[:, 1] == side) & (fired[:, 2] > 0), 0])
        real, plan = np.full((many, 5), np.nan), np.tile([0., -1, -1], (many, 1))
        real[:, :2] = -1
        for e in np.flatnonzero(tried["side"] == side)[::-1]:                 # backwards: the next pass wins
            s = tried["sample"][e]
            hit = (seat[t] + a == tried["giver"][e]) & (t <= s) & (t > s - WINDOW)
            real[hit] = np.column_stack([np.full(hit.sum(), tried["mate"][e] - a), s - t[hit], *(np.full(hit.sum(), tried[k][e]) for k in ("speed", "arrived", "kept"))])
        for r in log[(log[:, 2] == 3) & np.isin(log[:, 1], team)][::-1] if log is not None else ():
            hit = (seat[t] + a == r[1]) & (abs(t - r[0]) <= WINDOW)
            plan[hit] = np.column_stack([np.ones(hit.sum()), np.full(hit.sum(), r[4] - a), r[0] - t[hit]])
        q, same = passes.view(g, side)[0][t], lambda x: np.full(many, x)
        table = np.column_stack([same(source), same(leg), same(side), t, seat[t], same(len(team)), same(len(foes)), np.hypot(*q.T), q[:, 0],
                                 v[t], later(30, v), later(90, v), later(150, v), later(30, ours), later(90, ours), soon(mine), soon(good), soon(theirs),
                                 same(won * side), n - 1 - t, real, plan, same(seat[t] == 0)])
        out.append((table.astype("f4"), him.astype("f2"), mate.astype("f2"), how.astype("f2"), ok))
    return out


def ended(g, full=900):
    """1 or -1 when a shift on our tapes stops early: the puck lies in the net that this side attacks."""
    return 0 if g.n >= full else int(np.sign(g.puck[-1, 2]))


def person(number):
    from research.replays import load
    from research.when_to_shoot.run import scorers
    g, out = load(f"G{number:03d}"), []
    won = scorers(g)
    for k, (a, b) in enumerate(zip(g.start, g.start[1:])):
        if b - a >= 60:
            there = (g.body[a:b, :, 4:6] ** 2).sum(-1).max(0) > 0
            roles = np.where(there, np.array([2, 2, 2, 2, 3] * 2), 0)
            out += rows(passes.Clip(g.puck[a:b], g.body[a:b], roles, g.flag[a:b, :, 3]), g.flag[a:b], g.hand[k], number, k, won[k])
    return out


def bench():
    """His log of the eight bench packs, as far as it is needed here: decision, seat, action, receiver."""
    logs = {}
    for r in csv.DictReader(open(Path(__file__).parents[2] / "examples/bench.csv")):
        logs.setdefault((r["pack"], int(r["leg"])), []).append([int(r["command"]), int(r["actor"]), ACTIONS.index(r["action"]), 0, int(r["receiver"])])
    return {k: np.array(v, float) for k, v in logs.items()}


def taped(name, number, folder, logs, known):
    if name.startswith(("link-", "stock-")):
        for leg, start, g in passes.recorded(name, Path(folder)):
            path = Path(logs) / f"{name}-leg-{leg:02d}.npz"
            if start not in CLOSED and path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    yield rows(g, g.flag, g.hand, 1000 + number, leg + 100 * int(start[1:]), ended(g), np.concatenate((z["red"], z["blue"])))
        return
    from examples.rink import readings
    from research.brain.see import compact
    for leg, facts, tape in readings(name, folder):
        if facts["start"] not in CLOSED:
            g, (_, flag, hand) = clip(tape, facts["roles"]), compact(tape["b"])
            yield rows(g, flag, hand[0], 1000 + number, leg + 100 * int(facts["start"][1:]), ended(g), known.get((name, leg), np.zeros((0, 5))))


def read(files):
    """Files of rows as one dict: every column of the table, and him, mate, how, ok."""
    parts = []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            columns = {k: z["table"][:, i].astype("f4") for i, k in enumerate(z["NAMES"].tolist())}
            parts.append(columns | {k: z[k].astype("f4") for k in ("him", "mate", "how")} | {"ok": z["ok"]})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("people", "tapes"))
    p.add_argument("out")
    p.add_argument("names", nargs="+")
    p.add_argument("--tapes", default="local")
    p.add_argument("--logs", default="local")
    a = p.parse_args()
    if a.what == "people":
        spans = [[int(x) for x in q.split("-")] for q in a.names]
        parts = [person(n) for s in spans for n in range(s[0], s[-1] + 1)]
    else:
        known = bench()
        parts = [r for k, name in enumerate(a.names) for r in taped(name, k, a.tapes, a.logs, known)]
    parts = [x for part in parts for x in part]
    z = {k: np.concatenate([x[i] for x in parts]) for i, k in enumerate(("table", "him", "mate", "how", "ok"))}
    np.savez(a.out, NAMES=np.array(NAMES), packs=np.array(a.names), **z)
    print(f"{len(z['ok'])} moments from {', '.join(a.names)}")


if __name__ == "__main__":
    main()
