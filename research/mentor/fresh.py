"""Draw new loose-puck openings from public replay arrays outside G001–040."""

from pathlib import Path
import argparse
import numpy as np
from research.brain import starts, openings
from research import replays

FRESH = Path("local/mentor/fresh.npz")
MIX = {"loose front": 3, "loose open": 8, "loose boards": 5, "loose corner": 5, "loose behind": 3}
REPLICATION = tuple(range(59, 85)) + tuple(range(90, 105))
CYCLE = ("open", "boards", "corner", "open", "behind", "boards", "front")
GROUPS = {
    "comparison": (REPLICATION, 69000, {"per game": len(REPLICATION)}),
    "replication": (REPLICATION, 52000, {"per game": len(REPLICATION)}),
    "fresh": (range(41, 49), 31042, MIX),
    "challenge": (range(49, 59), 41059, dict(zip(MIX, (6, 12, 9, 8, 5), strict=True))),
}


def check_games(pairs):
    """Require exactly one retrieval per game and no reuse near an existing learning start."""
    learn = openings.stored("learn")
    if sorted(n for n, _ in pairs) != list(REPLICATION):
        raise ValueError("Expected one retrieval from each game")
    for n, t in pairs:
        old = learn["tick"][learn["game"] == n].astype(int)
        if (abs(old - int(t)) < openings.APART).any():
            raise ValueError("Too close to an existing start")


def singles(folder, numbers, seed, *, previous=None):
    learn = openings.stored("learn")
    found = []
    used = {} if previous is None else {int(q.id[5:8]): int(q.id[9:]) for q in previous}
    for i, n in enumerate(numbers):
        apart = [(n, int(t)) for t in learn["tick"][learn["game"] == n]]
        if n in used:
            apart.append((n, used[n]))
        kind = "loose " + CYCLE[(i + (3 if n in used else 0)) % len(CYCLE)]

        def choose(kind, game=n, apart=apart):
            return openings.choose(
                folder,
                split="learn",
                games=[game],
                mix={kind: 1},
                seed=seed + game,
                lines=["1v1"],
                apart=apart,
            )[0]

        row = choose(kind)
        if row["kind"] != kind and row["kind"] != "loose open":
            row = choose("loose open")
        if n in used and abs(int(row["tick"]) - used[n]) < openings.APART:
            raise ValueError("Close to previous retrieval")
        found.append(row)
    check_games([(int(r["game"]), int(r["tick"])) for r in found])
    return found


def games(path=None, group="fresh"):
    numbers, _, mix = GROUPS[group]
    n = sum(mix.values())
    with np.load(path or FRESH.with_name(group + ".npz"), allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if len(d["game"]) != n or not np.isin(d["game"], list(numbers)).all():
        raise ValueError("Wrong games")
    if group in ("replication", "comparison"):
        check_games(list(zip(d["game"], d["tick"], strict=True)))
        if not set(d["kind"]).issubset(MIX):
            raise ValueError("Expected loose retrievals")
    result = sorted([openings.built(d, k) for k in range(n)], key=lambda x: x.id)
    if len({p.id for p in result}) != n:
        raise ValueError("Duplicate opening")
    return result


def draw(folder, arrays, dest, group="fresh"):
    if dest.exists() or folder.exists():
        raise FileExistsError("Use fresh outputs")
    dest.parent.mkdir(exist_ok=True, parents=True)
    numbers, seed, mix = GROUPS[group]
    numbers = list(numbers)
    if not all((arrays / f"G{n:03d}.npz").is_file() for n in numbers):
        raise ValueError("Need the source replay arrays")
    replays.ARRAYS = arrays
    starts.build(folder, games=numbers, quiet=True)
    openings_ = (
        singles(
            folder, numbers, seed, previous=games(group="replication") if group == "comparison" else None
        )
        if group in ("replication", "comparison")
        else openings.choose(folder, split="learn", games=numbers, mix=mix, seed=seed, lines=["1v1"])
    )
    d = {k: np.stack([row[k] for row in openings_]) for k in openings_[0]}
    with dest.open("xb") as f:
        np.savez_compressed(f, **d)
    for i, g in enumerate(games(dest, group)):
        print(i, g.id, g.kind, g.focus, g.digest()[:12])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arrays", type=Path)
    p.add_argument("--group", choices=GROUPS, default="fresh")
    p.add_argument("--out", type=Path)
    p.add_argument("--index", type=Path)
    a = p.parse_args()
    series = GROUPS[a.group][0]
    draw(
        a.index
        or FRESH.with_name("comparison-index" if a.group == "comparison" else f"starts{series[0]}"),
        a.arrays,
        a.out or FRESH.with_name(a.group + ".npz"),
        a.group,
    )
