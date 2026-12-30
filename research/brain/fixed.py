"""Fixed lists of shifts: the same openings, in the same order, with the same colours, for everybody and for ever.

    from research.brain.fixed import fixed
    for number, line, side, opening in fixed("hands", 60):      side 0: our players are red, 1: blue. Red has the extra men
        ...

    "hands"     120 shifts to choose between players while we build. Ids begin with HANDS-
    "hundred"   100 shifts, only for the exam in hundred.py. Ids begin with EXAM-H-
    "ladder"     24 starts of one against one, for matches that play every start from both sides. Ids begin with LADDER-

    python -m research.brain.fixed                 builds and checks all openings and shows how even the lists are
    python -m research.brain.fixed --make hands    chooses a list again. Needs the library of starts.py and packs 6 to 11

Begin at number 1 and go as far as you have time. Every beginning of a list is fair: each ten shifts hold every line-up once, our
side is red five times and blue five times, with more men three times and with fewer three times, and the next ten turn that
round. The kinds of moments and who is at the puck are spread as evenly as we could.

THE DICE OF A SHIFT COME FROM ITS NUMBER. Give your player the number as its seed, not a running count. Then everybody who plays
number 17 throws the same dice, also after a stop, and two players can be compared shift by shift.

Never learn from these starts and never tune on them. The moments are new: at least ten seconds away from all openings that the
loops practise from, from each other and from the other lists. But the games, G059 to G084 and G090 to G104, are games of people
that our brains learn from.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from research.brain import openings as deck
from research.brain import starts as lib

HERE = Path(__file__).resolve().parent
TEN = "1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"
LISTS = {"hands": (TEN, 12, "HANDS-", 1), "hundred": (TEN, 10, "EXAM-H-", 2), "ladder": (("1v1",), 24, "LADDER-", 3)}   # line-ups, starts of each, ids, seed
# The fingerprints of the lists. A list never changes once somebody has played it
FIXED = {"hands": "fe2d9e3d3d6327ad9c2af8a768781c9be62c3bf7042c0d7ff799d9d9567f6eac",
         "hundred": "b44e0bbabd36ab9c334688eb92e54e811111dfc16079babf9b95c86a5006c25a",
         "ladder": "4e730e90df246f41e5a6320e0c5158e48c969c477b0c837898274e7efaf08044"}


def stored(name):
    if name not in LISTS:
        raise ValueError(f"No list {name}. Choose from {', '.join(LISTS)}")
    return deck.stored(name, 1, "fixed")


def fixed(name, n=None):
    """The shifts of a list, or its first n: (number from 1, line-up, our side, Opening). It builds an opening when its turn comes."""
    d = stored(name)
    if n is not None and not 0 < n <= len(d["line"]):
        raise ValueError(f"The list {name} has {len(d['line'])} shifts")
    for row in range(n or len(d["line"])):
        yield row + 1, str(d["line"][row]), int(d["side"][row]), deck.built(d, row, LISTS[name][2])


def find(start):
    """The shift with this id out of any list: its number, line-up, our side and Opening."""
    for name, (_, _, word, _) in LISTS.items():
        d = stored(name) if start.startswith(word) else dict(line=[], game=[], tick=[])
        for row, (line, game, tick) in enumerate(zip(d["line"], d["game"], d["tick"])):
            if start == f"{word}{line}-G{game:03d}-{tick}":
                return row + 1, str(line), int(d["side"][row]), deck.built(d, row, word)
    raise ValueError(f"No shift {start} in the lists")


def shares(total):
    """So many of each kind of moment, in the mix that the loops practise from."""
    weight = np.array([n[0] for n in deck.MIX.values()], float)
    exact = total * weight / weight.sum()
    count = np.floor(exact).astype(int)
    count[np.argsort(count - exact, kind="stable")[:total - count.sum()]] += 1
    return dict(zip(deck.MIX, count.tolist()))


def facts(lines, kind, focus, side):
    """What has to be even, one column each: the number that a shift adds, zero on average over a fair list."""
    more = np.array([(a > b) - (a < b) for a, b in map(lib.lineup, lines)]) * (1 - 2 * side)
    puck = np.where(focus // 5 == side, 1, -1)
    kinds = (np.asarray(kind)[:, None] == np.array(list(deck.MIX))).astype(float)
    return np.concatenate((3 * (kinds - kinds.mean(0)), np.stack((puck, puck * (more > 0), puck * (more < 0), puck * (more == 0)), 1),
                           kinds * (1 - 2 * side[:, None]), (np.asarray(lines)[:, None] == np.array(TEN)) * puck[:, None]), 1)


def unfair(table):
    """How uneven the beginnings of a list are, all of them added up."""
    return float((np.cumsum(table, 0) ** 2).sum())


def arrange(found, rng, tries=40000):
    """An order in which every beginning is fair, by many small changes that must not make it worse. Returns rows and sides."""
    lines = list(dict.fromkeys(q["line"] for q in found))
    of = {line: rng.permutation([i for i, q in enumerate(found) if q["line"] == line]) for line in lines}
    rounds, kind, focus, name = len(of[lines[0]]), *(np.array([q[k] for q in found]) for k in ("kind", "focus", "line"))
    if len(lines) == 1:                             # one line-up: the colours in turn
        rows, side = of[lines[0]].copy(), np.arange(rounds) % 2
    else:
        rows, side = np.zeros((rounds, len(lines)), int), np.zeros((rounds, len(lines)), int)
        even = [line for line in lines if len(set(lib.lineup(line))) == 1]
        for r in range(rounds):
            if r % 2 == 0:
                red = {*rng.permutation(even)[:len(even) // 2], *rng.permutation([q for q in lines if q not in even])[:(len(lines) - len(even)) // 2]}
            ours = {line: int((line in red) == bool(r % 2)) for line in lines}
            turn = [rng.permutation([line for line in lines if ours[line] == s]) for s in (0, 1)]
            for k in range(len(lines)):
                line = turn[k % 2][k // 2]
                rows[r, k], side[r, k] = of[line][r], ours[line]
        rows, side = rows.ravel(), side.ravel()
    width, best = len(lines), None
    for k in range(tries):
        new, a, b = rows.copy(), *rng.integers(len(rows), size=2)
        if name[rows[a]] == name[rows[b]] or a // width == b // width and side[a] == side[b]:       # two shifts of a line-up, or two places in one ten
            new[[a, b]] = new[[b, a]]
        else:
            continue
        cost = unfair(facts(name[new], kind[new], focus[new], side))
        if best is None or cost <= best:
            rows, best = new, cost
    return rows, side


def make(name, folder=lib.DEFAULT, out=HERE):
    path = Path(out) / f"fixed-{name}-1.npz"
    if path.exists():
        raise ValueError("This list is there already, and it never changes. Results on two different lists cannot be compared")
    lines, each, _, seed = LISTS[name]
    kinds = [k for k, n in shares(len(lines) * each).items() for _ in range(n)]
    mix = {line: Counter(kinds[i::len(lines)]) for i, line in enumerate(lines)}
    others = [deck.stored("learn")] + [stored(k) for k in LISTS if (Path(out) / f"fixed-{k}-1.npz").exists()]
    apart = [(int(g), int(t)) for d in others for g, t in zip(d["game"], d["tick"])]
    found = deck.choose(folder, games=deck.SETS["learn"], mix=mix, seed=seed, lines=lines, apart=apart)
    rows, side = arrange(found, np.random.default_rng(seed))
    deck.save([dict(found[i], side=np.int8(s)) for i, s in zip(rows, side)], path)


def fingerprint(name):
    """SHA-256 of what is stored: whole numbers, the same on every machine."""
    h = sha256()
    for k, v in sorted(stored(name).items()):
        h.update(k.encode() + ("|".join(v.tolist()).encode() if v.dtype.kind == "U" else v.astype("<i4").tobytes()))
    return h.hexdigest()


def report(name):
    d, plays = stored(name), list(fixed(name))
    if len({p.digest() for *_, p in plays}) != len(plays):
        raise ValueError("Two openings are the same")
    ours = d["focus"] // 5 == d["side"]
    print(f"\n{name}: {len(plays)} shifts, all built and checked. Fingerprint {fingerprint(name)}")
    print("The first   our side red-blue   we are at the puck   kinds of moments")
    for n in range(10, len(plays) + 1, 10):
        print(f"{n:9}   {(d['side'][:n] == 0).sum():8}-{(d['side'][:n] == 1).sum():<8} {ours[:n].sum():12} of {n:<10} "
              + ", ".join(f"{k} {c}" for k, c in Counter(d["kind"][:n].tolist()).most_common()))


def main():
    p = ArgumentParser(description="Fixed lists of shifts")
    p.add_argument("--make", choices=LISTS, help="choose this list from the library of starts.py")
    p.add_argument("--folder", type=Path, default=lib.DEFAULT, help="the library of starts.py")
    args = p.parse_args()
    if args.make:
        make(args.make, args.folder)
    for name in LISTS:
        if (HERE / f"fixed-{name}-1.npz").exists():
            report(name)


if __name__ == "__main__":
    main()
