"""A shooter that sees the goalie and can wait for a real chance. Practice only. NumPy."""

from pathlib import Path

from examples.release import _read

ROOT = Path(__file__).resolve().parent
WEIGHTS = "ba71f09d43ddfc7fc5da804f077dbdb19c732577699b8d4e34636a76ceea2075"
SIZES = (397, 461, 429, 397, 397, 461)      # what each pair of Drive's networks knows about a swing, and 13 plain numbers
SWINGS = 19424                                  # measured swings that show how far off a forecast can be


def signature(swings):
    table = {}
    for i, n in enumerate(SIZES):
        table[f"{i}.w"], table[f"{i}.c"] = ("<f4", (n, 8)), ("<f4", (8,))
    return table | {"like": ("<f2", (swings, 5)), "miss": ("<f2", (swings, 7)), "shot": ("|b1", (swings,)),
                    "side": ("<f4", (4,)), "out": ("<f4", (4,)), "pace": ("<f4", (3,)), "back": ("<f4", (2,)), "rule": ("<f4", (12,))}


def weights():
    return _read(ROOT / "finish.npz", WEIGHTS, signature(SWINGS))
