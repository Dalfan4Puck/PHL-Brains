"""Openings for the real game, cut from people's games: eleven line-ups, one set to learn from and two for exams.

    from research.brain.openings import openings
    deck = openings("4v1", 12, seed=0)             finished phl_brains.ctu.openings.Opening objects, ready for the runner
    deck = openings("5v5", 6, kind="rush")
    deck = openings("3v2", split="exam")           the fixed list for the exam: all kinds of moments
    deck = openings("3v2", split="danger")         the fixed list for a short exam: rushes, breakaways, rebounds, pucks before the net

The ids of both exam lists begin with EXAM (EXAM-D- for the short one). Never learn from them.

    python -m research.brain.openings              builds and checks all of them, and shows how many there are of every kind
    python -m research.brain.openings --write learn     chooses a set again. Needs the library of starts.py and packs 6 to 11

The files openings-learn-1.npz and so on hold the last 34 pictures of the puck and of everybody who stays, in millimetres. The
packs lack the lean of the bodies, the shafts of the sticks and the spin of the puck. research/more_starts/rebuild.py fills the
first two when you ask for an opening. Such openings have worked in the game before (research/teamplay/link/ordinary.py).

The set to learn from: G059 to G084 and G090 to G104, the build that we play today. The exams: G085 to G089, which are in no
lesson. Everything from G105 on and the 240 openings of research/more_starts are left out. In the short exam the same moment
can come back with other men, cut to another line-up. Its game and tick stand in the id.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from research.brain import starts as lib
from research.more_starts import rebuild as rb
from research.more_starts.run import BOARDS, BODIES, KEEPER

HERE = Path(__file__).resolve().parent
LINES = "1v0", "1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"
SETS = {"learn": (*range(59, 85), *range(90, 105)), "exam": lib.EXAM, "danger": lib.EXAM}
PARTS = {"learn": 4, "exam": 3, "danger": 2}    # files of less than a megabyte
# The fingerprints of the exams. They never change once somebody has played them
FIXED = {"exam": "9bedfc9ed653f174dd7813cb3acbbb6aa004a1a964cbbe7bbd164be3f82406aa",
         "danger": "f1af76fe96329af08ec95c0eb9c6651a0ac8ecdfbc17d26e8eca45cce3b829dc"}
PAST, APART = 34, 300                           # pictures of an opening, ticks between two openings from one game
# So many of every line-up: to learn from, for the exam, for the short exam. Rushes and loose pucks more often than in people's
# play, and some with a man who is stuck
MIX = {"rush": (6, 4, 8), "breakaway": (1, 1, 5), "rebound": (1, 1, 5), "loose front": (2, 1, 6), "loose open": (5, 4, 0),
       "loose boards": (3, 2, 0), "loose corner": (3, 2, 0), "loose behind": (2, 2, 0), "breakout": (3, 2, 0), "carry": (3, 2, 0),
       "pressure": (2, 2, 0), "battle": (3, 2, 0), "pass": (2, 2, 0), "stuck": (2, 1, 0), "jammed": (2, 2, 0)}
INSTEAD = {"stuck": "jammed", "jammed": "loose boards", "breakaway": "rush", "rebound": "loose front", "loose front": "rush"}    # when a kind runs out
HALF_TURN = np.ones(29)
HALF_TURN[[0, 1, 2, 3, 4, 5, 7, 9, 10, 12, 13, 15]] = -1            # place, speed, facing and blade, seen from the other end


def fitting(d, line, kind, taken, rng):
    """The moments of a kind for a line-up in a random order, the real ones first: row, and 1 if the sides change."""
    red, blue = lib.lineup(line)
    counts, focus = (d["play"][:, :4].sum(1), d["play"][:, 4:].sum(1)), lib.focus_of(d)
    ok = (d["kind"] == lib.KINDS.index(kind)) & ~taken
    real = np.stack((ok & (counts[0] == red) & (counts[1] == blue), ok & (counts[1] == red) & (counts[0] == blue)), 1)
    every = np.stack((ok, ok), 1)
    if not blue:
        every &= np.stack((focus < 5, focus >= 5), 1)
    real = every if (red, blue) == (4, 4) else real & every
    for true, group in ((True, real), (False, every & ~real)):
        for row, turn in rng.permutation(np.argwhere(group)):
            yield row, turn, true


def legal(v, ice, there):
    """Nobody overlaps, lies on the ice or stands in the boards, the goalies are at home and the puck is not in a net."""
    now = v[-1, there]
    place = now[:, :2]
    apart = np.linalg.norm(place[:, None] - place[None], axis=2) + 99 * np.eye(len(place))
    keeper = np.flatnonzero(there) % 5 == 4
    home = np.hypot(place[keeper, 0], np.abs(place[keeper, 1]) - lib.NET)
    x, y, z = ice[-1, :3]
    in_net = abs(x) < 1.9 and lib.NET < abs(z) < 41.6 and y < 1.7
    return (apart.min() >= BODIES and lib.boards(*place.T).min() >= BOARDS and home.max(initial=0) <= KEEPER and not in_net
            and not v[:, there, 19].any())


def per_line(split):
    """How many openings of each kind every line-up has in this set."""
    return {k: n[list(SETS).index(split)] for k, n in MIX.items() if n[list(SETS).index(split)]}


def choose(folder=lib.DEFAULT, split="learn", games=None, mix=None, seed=0, lines=LINES, apart=()):
    """The moments of a set for every line-up, all of them at least ten seconds apart. The short exam needs more than five games
    hold, so there only the openings of one line-up are apart, also from those of the long exam. mix: so many of each kind, for
    every line-up the same or {line-up: {kind: n}}. apart: (game, tick) of other moments to stay ten seconds away from."""
    from research.replays import ARRAYS, load
    d, rng = lib.library(folder), np.random.default_rng(seed)
    games, mix = games or SETS[split], mix or per_line(split)
    closed, found, films = ~np.isin(d["game"], games), [], {}
    for game, tick in apart:
        closed |= (d["game"] == game) & (abs(d["tick"] - tick) < APART)
    taken = closed.copy()
    puck, body = (d[k][:, 0] / lib.SCALE[k] for k in ("puck", "body"))
    near = lib.nearest(puck, body, lib.focus_of(d))
    in_play = near.copy()
    in_play[:, lib.SKATERS] += np.where(d["play"], 0, 1000.)        # in a real moment those in the play stay
    for line in lines:
        red, blue = lib.lineup(line)
        if split == "danger":
            taken, long = closed.copy(), stored("exam")
            for game, tick in zip(long["game"][long["line"] == line], long["tick"][long["line"] == line]):
                taken |= (d["game"] == game) & (abs(d["tick"] - tick) < APART)
        for kind, count in mix.get(line, mix).items():
            tries = fitting(d, line, kind, taken, rng)
            while count:
                try:
                    row, turn, true = next(tries)
                except StopIteration:
                    if kind == "loose open":
                        raise ValueError(f"Not enough moments for {line}")
                    kind = INSTEAD.get(kind, "loose open")
                    tries = fitting(d, line, kind, taken, rng)
                    continue
                if taken[row]:
                    continue
                name, tick = f"G{d['game'][row]:03d}", int(d["tick"][row])
                if name not in films:
                    load(name)                                      # leaves the arrays of the game in local/arrays
                    with np.load(ARRAYS / f"{name}.npz", allow_pickle=False) as z:
                        films[name] = z["ice"], np.cumsum(z["skaters"], -1).transpose(2, 0, 1)
                ice, people = (q[tick - PAST + 1:tick + 1] for q in films[name])
                rank = (in_play if true else near)[row]
                if (red, blue) == (4, 4):                           # a full team: forwards first
                    rank = rank + 1e4 * (d["jobs"][row] == 2)
                pick = np.full(10, -1)
                for first, side, n in zip((0, 5), (5, 0) if turn else (0, 5), (red, blue)):
                    pick[first:first + n] = side + np.argsort(rank[side:side + 4], kind="stable")[:n]
                    if blue or first:                               # nobody attacks the red goalie in 1v0
                        pick[first + 4] = side + 4
                there = pick >= 0
                v = np.where(there[:, None], people[:, pick], 0) * (HALF_TURN if turn else 1)
                ice = ice * ([-1, 1, -1, -1, 1, -1] if turn else 1)
                if not legal(v / np.r_[np.full(16, 1000.), np.ones(13)], ice / 1000, there):
                    continue
                roles = np.where(there, d["jobs"][row][pick], 0)
                if (red, blue) != (4, 4):
                    roles[[0, 5]] = 1, blue > 0
                focus = np.flatnonzero(pick == lib.focus_of(d)[row])
                found.append(dict(line=line, kind=kind, game=d["game"][row], tick=tick, real=true, focus=int(focus[0]) if len(focus) else 0,
                                  roles=roles.astype("i1"), hand=np.where(there, d["hand"][row][pick], 0).astype("i1"), puck=ice.astype("i4"),
                                  people=v.astype("i4")))
                taken |= (d["game"] == d["game"][row]) & (abs(d["tick"] - tick) < APART)
                count -= 1
    return found


def write(folder=lib.DEFAULT, split="learn", out=HERE, **how):
    if split in FIXED and list(Path(out).glob(f"openings-{split}-*.npz")):
        raise ValueError("This exam is there already, and it never changes. Results on two different lists cannot be compared")
    found = choose(folder, split, **how)
    for i in range(PARTS[split]):
        save(found[i::PARTS[split]], Path(out) / f"openings-{split}-{i + 1}.npz")


def save(part, path):
    d = {k: np.array([q[k] for q in part]) for k in part[0]}
    # Steps from picture to picture, one column after the other, pack into half the space
    d["people"] = np.diff(d["people"], axis=1, prepend=0).transpose(3, 0, 2, 1)
    d["puck"] = np.diff(d["puck"], axis=1, prepend=0).transpose(2, 0, 1)
    np.savez_compressed(path, **d)
    print(path.name, len(part), "openings,", path.stat().st_size, "bytes")


@lru_cache(maxsize=6)
def stored(split="learn", files=None, word="openings"):
    parts = []
    for path in sorted(HERE.glob(f"{word}-{split}-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            parts.append({k: f[k] for k in f.files})
    if len(parts) != (files or PARTS[split]):
        raise FileNotFoundError(f"Files {word}-{split}-*.npz are missing in research/brain. Get a complete checkout")
    axis = dict(people=1, puck=1)
    d = {k: np.concatenate([p[k] for p in parts], axis=axis.get(k, 0)) for k in parts[0]}
    d["people"] = np.cumsum(d["people"], -1).transpose(1, 3, 2, 0)
    d["puck"] = np.cumsum(d["puck"], -1).transpose(1, 2, 0)
    return d


def fingerprint(split="exam"):
    """SHA-256 of what is stored: whole numbers, the same on every machine."""
    h = sha256()
    for k, v in sorted(stored(split).items()):
        h.update(k.encode() + ("|".join(v.tolist()).encode() if v.dtype.kind == "U" else v.astype("<i4").tobytes()))
    return h.hexdigest()


rules = lru_cache(maxsize=1)(lambda: rb.learn(sum(rb.six(), [])))


def finished(row, split="learn"):
    """One stored moment as an Opening."""
    return built(stored(split), row, {"learn": "", "exam": "EXAM-", "danger": "EXAM-D-"}[split])


def built(d, row, prefix=""):
    from phl_brains.ctu.openings import Opening
    v, there = d["people"][row].astype("f8"), d["roles"][row] > 0
    v[..., :16] /= 1000
    # The rebuilding wants ten players. An empty place borrows somebody of its own sort and is emptied again
    fill = np.where(there, np.arange(10), np.where(np.arange(10) % 5 == 4, 9, 0))
    hand = d["hand"][row][fill].astype("f8")
    b = rb.rebuild(v[:, fill], np.tile(hand, (PAST, 1)), rules()).astype("f4") * there[:, None]
    f = np.zeros((PAST, 12), "f4")
    f[:, 0], f[:, 4:10] = np.arange(1 - PAST, 1), d["puck"][row] / 1000
    if not (np.isfinite(b).all() and np.isfinite(f).all()):
        raise ValueError("Invalid pose")
    rb.validate(b[-1])
    line = str(d["line"][row])
    name = prefix + f"{line}-G{d['game'][row]:03d}-{d['tick'][row]}"
    return Opening(name, str(d["kind"][row]), int(d["focus"][row]), f, b, d["roles"][row], np.array([0, 0, 0, 1, 0, 0, 0], "f4"),
                   "5v5" if line == "5v5" else f"{line}-g")


def openings(mode, n=None, seed=0, kind=None, split="learn"):
    """n different openings of a line-up in a random order, or all of them. kind is a name out of MIX or several of them.

    split="exam" and split="danger" give the lists of the exams, always in the same order, whatever the seed: n takes the first n.
    Every side of a lopsided line-up can be yours. Let the brain play each opening twice, with the sides changed."""
    d = stored(split)
    line = mode.removesuffix("-g")
    line = "5v5" if line == "4v4" else line     # the game counts the goalie of a full line
    if line not in LINES:
        raise ValueError(f"No line-up {mode}. Choose from {', '.join(LINES)}")
    kinds = [kind] if isinstance(kind, str) else list(kind or MIX)
    if not set(kinds) <= set(MIX):
        raise ValueError(f"No kind {kind}. Choose from {', '.join(MIX)}")
    rows = np.flatnonzero((d["line"] == line) & np.isin(d["kind"], kinds))
    if n is not None and n > len(rows):
        raise ValueError(f"Only {len(rows)} openings for {mode} {kind or ''}")
    rows = rows[np.argsort(by_lot(d, rows))] if split in FIXED else np.random.default_rng(seed).permutation(rows)
    return [finished(i, split) for i in rows[:n]]


def by_lot(d, rows):
    """An order by lot that is the same for ever."""
    return [sha256(f"{d['line'][i]}-{d['game'][i]}-{d['tick'][i]}".encode()).hexdigest() for i in rows]


def report(split):
    d = stored(split)
    decks = {line: openings(line, split=split) for line in LINES}
    if len({p.digest() for deck in decks.values() for p in deck}) != len(d["line"]):
        raise ValueError("Two openings are the same")
    print(f"\n{split}: {len(d['line'])} openings, all built and checked. Fingerprint {fingerprint(split)}\n")
    print("| Kind |", " | ".join(LINES), "|\n|---|" + "--:|" * len(LINES))
    for kind in MIX:
        print(f"| {kind} |", " | ".join(str(Counter(p.kind for p in decks[line])[kind]) for line in LINES), "|")
    print("| real, not cut |", " | ".join(str(int(d["real"][d["line"] == line].sum())) for line in LINES), "|")


def main():
    p = ArgumentParser(description="Openings for the real game")
    p.add_argument("--write", choices=SETS, help="choose this set again from the library of starts.py")
    p.add_argument("--folder", type=Path, default=lib.DEFAULT, help="the library of starts.py")
    args = p.parse_args()
    if args.write:
        write(args.folder, args.write)
    for split in SETS:
        if list(HERE.glob(f"openings-{split}-*.npz")):
            report(split)


if __name__ == "__main__":
    main()
