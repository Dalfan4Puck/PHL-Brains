"""Score the film of a match by danger. Standard library only.

    python -m research.danger.danger progress/runs/s5-dev.json.gz

Danger is the chance that a team scores in the next three seconds, judged from
the puck, the bodies and the blades. Added up over a shift, it reads as expected
goals. run.py fitted the constants on 120 human games.
"""
from math import atan2, exp, hypot, log
from pathlib import Path
import gzip
import json
import sys

from phl_brains.evidence import cluster_interval

HZ, NET, HALF = 30, 40.25924, 1.7191    # frames a second, then the goal line and half a net in metres
AHEAD = 3                               # seconds
WEIGHTS = (
    -2.034,     # start
    0.8405,     # log of the angle between the posts, seen from the puck
    -0.1483,    # each metre of distance from the net beyond 20
    0.07679,    # each m/s of the puck toward the net
    -0.8811,    # log of the gap from the puck to our nearest blade, plus half a metre
    0.3875,     # the same for their nearest blade
    -0.1603,    # each of their skaters who is closer to the net than the puck
    0.1047,     # each m/s that the eight skaters move toward the net, on average
)
SCALE = 0.986                           # makes danger add up to the goals in those games
ABSENT = [0, 0, 0, 133]                 # a film's row for a player who is not on the ice


def features(before, now, side):
    """The seven numbers for red (side 1, attacks +z) or blue (side -1). Rows are in centimetres."""
    x, _, z, *people = (side * v / 100 for v in now)
    x0, _, z0, *people0 = (side * v / 100 for v in before)
    away = NET - z
    far = hypot(x, away)
    view = atan2(HALF - x, away) + atan2(HALF + x, away) if away > 0 else 0
    pace = (away * (z - z0) - x * (x - x0)) * HZ / max(far, 0.3)
    gap, back, flow = {True: 99, False: 99}, 0, 0
    for i in (0, 1, 2, 3, 5, 6, 7, 8):      # not the goalies, 4 and 9
        ours = (i < 5) == (side > 0)
        (bx, bz, tx, tz), (bx0, bz0) = people[4 * i:4 * i + 4], people0[4 * i:4 * i + 2]
        deep = hypot(bx, NET - bz)
        gap[ours] = min(gap[ours], hypot(tx - x, tz - z))
        back += not ours and deep < far
        flow += ((NET - bz) * (bz - bz0) - bx * (bx - bx0)) * HZ / max(deep, 0.3) / 8
    return (log(max(view, 0.02)), max(far - 20, 0), min(max(pace, -10), 10), log(gap[True] + 0.5),
            log(gap[False] + 0.5), back, min(max(flow, -10), 10))


def chance(before, now, side):
    return 1 / (1 + exp(-WEIGHTS[0] - sum(w * f for w, f in zip(WEIGHTS[1:], features(before, now, side)))))


def danger(film):
    """Expected goals for red and for blue. The first frame has no speed, so it does not count."""
    if any(film[0][i:i + 4] == ABSENT for i in range(3, 43, 4)):
        raise ValueError("Danger only knows five against five. A player is missing from this film.")
    return [SCALE / HZ / AHEAD * sum(chance(a, b, side) for a, b in zip(film, film[1:])) for side in (1, -1)]


def score(path):
    """(start, danger for, danger against) for the first listed brain. It is red in every other shift."""
    films = [danger(f) for f in json.loads(gzip.decompress(Path(path).read_bytes()))]
    if len(films) % 2:
        raise ValueError("Every start needs two shifts, with the sides swapped.")
    record = Path(path).with_suffix("")
    legs = json.loads(record.read_text(encoding="utf-8"))["legs"] if record.exists() else None
    names = [f"{leg['start']} {leg['kind']}" for leg in legs[::2]] if legs else map(str, range(1, len(films)))
    return [(name, a[0] + b[1], a[1] + b[0]) for name, a, b in zip(names, films[::2], films[1::2])]


def main(path):
    rows = score(path)
    ours, theirs = (sum(r[i] for r in rows) for i in (1, 2))
    print("Danger for and against the first listed brain, in expected goals\n")
    for name, a, b in [("Start", "For", "Against"), *rows, ("Total", ours, theirs)]:
        print(f"{name:<14}" + (f"{a:>8}{b:>9}{'Gap':>8}" if a == "For" else f"{a:8.2f}{b:9.2f}{a - b:+8.2f}"))
    print(f"\nShare of all danger {ours / (ours + theirs):.0%}.", end=" ")
    span = cluster_interval([[a - b] for _, a, b in rows])
    if span:
        low, high = (len(rows) * v for v in span)
        print(f"95% interval for the total gap {low:+.2f} to {high:+.2f}, from {len(rows)} starts.")
        print("It includes zero, so this film does not show who is better." if low < 0 < high else
              "It leaves out zero. Check that nobody picked this film for its result.")
    else:
        print("One start cannot show who is better.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    try:
        main(sys.argv[1])
    except ValueError as error:
        raise SystemExit(str(error))
