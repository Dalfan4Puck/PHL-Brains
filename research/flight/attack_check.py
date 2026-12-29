"""Recount all attacks without running a game, including carries lost before the shot."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from examples.drive.duels import verified
from examples.release import _read
from research.flight import bank, keeper
from .attack import LIMIT, AFTER, inputs, outcomes

FILES = {
    "drive": [10424554, "ab20d4417555220aa24837445fb2105d9bb1ad4d8d43bbb7f4cd83eb1eac22f1", 13814, 58830],
    "same": [10551519, "4108ca58892bc7025acd78168b3dc39be1eb063a87774ddc9dffce0e5ce78a53", 13873, 59799],
    "wait25": [14902260, "88f2dac554c00622c6da6ce0adf4f55303d9f2aacd784ef31f01cf2c30031c5b", 21182, 80916],
}


def schema(n, p, t):
    return {
        "row": ("<i4", (n,)),
        "game": ("<i4", (n,)),
        "first": ("<i4", (n,)),
        "attempts": ("<i4", (n,)),
        "shot": ("<f4", (n, 12)),
        "obs": ("<f8", (p, 160)),
        "ctrl": ("<f4", (p, 8)),
        "flags": ("|u1", (p, 2)),
        "data": ("<f4", (t, 43)),
        "pos": ("<i4", (n + 1,)),
        "ticks": ("<i4", (n + 1,)),
    }


def validate(d, source=None):
    n = len(d["row"])
    p = len(d["obs"])
    t = len(d["data"])
    spec = schema(n, p, t)
    if set(d) != set(spec):
        raise ValueError("Mismatched fields")
    for k, (typ, shape) in spec.items():
        a = d[k]
        if a.dtype != np.dtype(typ) or a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Invalid " + k)
    if n == 0 or len(np.unique(d["row"])) != n or np.any((d["row"] < 0) | (d["row"] >= 468)):
        raise ValueError("Unexpected starts")
    if not np.isin(d["game"], np.arange(105, 113)).all():
        raise ValueError("Unexpected game")
    for a, nrows in [(d["pos"], p), (d["ticks"], t)]:
        if a[0] != 0 or a[-1] != nrows or (a < 0).any() or np.any(np.diff(a) <= 0):
            raise ValueError("Invalid offsets")
    length = np.diff(d["pos"])
    duration = np.diff(d["ticks"])
    base = np.rint(length * 10 / 3)
    if (
        length.max() > LIMIT + 13
        or (duration < base).any()
        or (duration > base + round(AFTER * 10 / 3)).any()
    ):
        raise ValueError("Unexpected decision or physics clock")
    first = d["first"]
    if (first < -1).any() or (first >= length).any() or (first >= LIMIT).any():
        raise ValueError("Invalid request time")
    if not np.isin(d["flags"], [0, 1]).all() or not np.isin(d["data"][:, 16:18], [0, 1]).all():
        raise ValueError("Flags must be binary")
    idx = np.repeat(np.arange(n), length)
    k = np.arange(p) - d["pos"][idx]
    if (abs(d["obs"][:, 0] - k / 30) > 1.0e-7).any():
        raise ValueError("Bad observation time")
    if not np.array_equal((first[idx] >= 0) & (k >= first[idx]), d["flags"][:, 0] > 0):
        raise ValueError("Broken swing")
    if not np.all(abs(d["ctrl"]) <= [1, 1, 1, 1, 1, 4, 80, 92.5]):
        raise ValueError("Out of range command")
    shot = d["shot"]
    if (d["attempts"] < 0).any() or not np.array_equal(shot[:, 0], d["attempts"] > 0):
        raise ValueError("Shot count mismatch")
    if (
        not np.isin(shot[:, 7], np.arange(len(keeper.RESULTS))).all()
        or not np.isin(shot[:, [4, 5, 6, 8]], [0, 1]).all()
    ):
        raise ValueError("Bad outcome")
    for k in [1, 11]:
        v = shot[:, k]
        if (
            (v != np.rint(v)).any()
            or (v >= duration).any()
            or (v < -1).any()
            or not np.array_equal(v >= 0, shot[:, 0] > 0)
        ):
            raise ValueError("Bad shot clock")
    if np.any(shot[:, 11] < shot[:, 1]) or not np.array_equal(shot[:, 7] > 0, shot[:, 0] > 0):
        raise ValueError("Bad shot end")
    if source is not None:
        _, start = source
        if not np.array_equal(d["game"], start["game"][d["row"]]):
            raise ValueError("Wrong games")
        actual = d["obs"][d["pos"][:-1], 11:13]
        if np.max(abs(actual - start["body"][d["row"]][:, [4, 6]])) > 0.01:
            raise ValueError("Wrong skater")
    return d


def read(name, folder=bank.DEFAULT, fetch=False):
    size, h, p, t = FILES[name]
    file = "attack-" + name + ".npz"
    verified(folder, file, fetch, assets={file: (size, h)}, base=bank.BASE)
    d = validate(_read(Path(folder) / file, h, schema(468, p, t)), inputs(folder, fetch))
    if not np.array_equal(d["row"], np.arange(468)) or (d["flags"][:, 0] > d["flags"][:, 1]).any():
        raise ValueError("Not the original held-swing comparison")
    return d


def pairs(a, b, atol=0.02):
    """Same timing and similar inputs through the first swing. Diagnostic only."""
    if not all(np.array_equal(a[k], b[k]) for k in ("game", "row")):
        raise ValueError("Wrong pairs")
    equal = a["first"] == b["first"]
    clean = equal.copy()
    for i in np.flatnonzero(equal):
        j, k = a["pos"][i], b["pos"][i]
        n = int(a["first"][i])
        shot = n >= 0
        if not shot:
            n = min(int(a["pos"][i + 1] - j), int(b["pos"][i + 1] - k), LIMIT)
        for field, size in [("obs", n + int(shot)), ("ctrl", n), ("flags", n)]:
            x, y = a[field][j : j + size], b[field][k : k + size]
            if x.shape != y.shape or np.any(abs(x.astype(float) - y) > atol):
                clean[i] = False
    return equal, clean


def summary(name, d):
    print(name, len(d["row"]), "starts")
    m = outcomes(d)
    print("  ".join(f"{key} {int(v.sum())}" for key, v in m.items()))
    print("Goals per game", *[int(m["goals"][d["game"] == g].sum()) for g in np.unique(d["game"])])


def compare(a, b):
    left = outcomes(a)
    right = outcomes(b)
    eq, steady = pairs(a, b)
    print(int(eq.sum()), "same time including no swing,", int(steady.sum()), "within tolerance")
    print("Measure · gained / lost · counts in similar pairs")
    for k in ["goals", "direct", "hard", "quickHard", "placed", "on"]:
        x, y = left[k], right[k]
        print(k, int((~x & y).sum()), int((x & ~y).sum()), int(x[steady].sum()), int(y[steady].sum()))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    base = read("drive", args.folder, args.fetch)
    summary("Drive", base)
    for name in ("same", "wait25"):
        d = read(name, args.folder, args.fetch)
        summary(name, d)
        if name == "same":
            compare(base, d)


if __name__ == "__main__":
    main()
