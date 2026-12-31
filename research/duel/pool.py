"""Select real carries under nearby pressure. Rotation exchanges goals, never hands."""

import argparse
from pathlib import Path
import numpy as np
from research.brain import starts as lib, openings

GROUPS = {
    "learn": tuple(i for i in range(1, 41) if i % 8),
    "check": tuple(range(8, 41, 8)),
    "probe": tuple(range(41, 49)),
    "return": tuple(range(41, 49)),
    "rematch": tuple(range(8, 41, 8)) + tuple(range(41, 49)),
    "screen": tuple(range(49, 59)),
    "angle": tuple(range(8, 41, 8)) + tuple(range(41, 59)),
    "exchange": tuple(range(59, 85)) + tuple(range(90, 105)),
    "draw": tuple(range(59, 85)) + tuple(range(90, 105)),
}
SEEDS = {
    "learn": 718100,
    "check": 718200,
    "probe": 718300,
    "screen": 718400,
    "rematch": 721700,
    "angle": 774400,
    "draw": 718500,
    "exchange": 784500,
    "return": 719300,
}
KINDS = ("trailing", "close", "facing")


def candidates(d, games):
    t = np.flatnonzero(np.isin(d["game"], games) & np.isin(d["who"], lib.SKATERS))
    puck = d["puck"][t, 0] / lib.SCALE["puck"]
    b = d["body"][t, 0] / lib.SCALE["body"]
    i = d["who"][t].astype(int)
    row = np.arange(len(t))
    x = b[row, i]
    side = np.where(i < 5, 1, -1)
    rank = lib.nearest(puck, b, i)
    other = rank + 1000 * ((np.arange(10) < 5) == (i[:, None] < 5))
    j = other.argmin(1)
    y = b[row, j]
    p = puck[:, [0, 2]]

    def norm(q):
        return np.linalg.norm(q, axis=1)

    gap = norm(x[:, 7:10] - puck[:, :3])
    slip = norm(x[:, 2:4] - puck[:, [3, 5]])
    far = norm(y[:, :2] - p)
    open_net = np.column_stack((-p[:, 0], side * lib.NET - p[:, 1]))
    depth = norm(open_net)
    axis = open_net / depth[:, None].clip(0.1)
    advance = (axis * x[:, 2:4]).sum(1)
    # Relative to the carrier's body. A behind defender may still be ahead of the puck.
    lead = (axis * (y[:, :2] - x[:, :2])).sum(1)
    rival = norm(y[:, 7:10] - puck[:, :3])
    good = (
        (gap < 0.54)
        & (slip < 6.8)
        & (rival > gap + 0.23)
        & (puck[:, 1] < 0.26)
        & (abs(puck[:, 4]) < 3.0)
    )
    good &= (p[:, 1] * side < 38.0) & (depth > 5) & (norm(x[:, 2:4]) > 2.6) & (norm(x[:, 2:4]) < 13.4)
    good &= (far < 9.2) & (rival < 10.5) & (norm(x[:, :2] - y[:, :2]) > 1.65)
    good &= (lib.boards(*p.T) > 0.15) & (lib.frame(*p.T) > 0.7)
    good &= (np.abs(lead) < 9.5) & (norm(x[:, 7:10] - puck[:, :3]) > 0.09)
    kind = np.full(len(t), -1)
    kind[(lead > 1.15) & (advance > 2.4)] = 2
    kind[(lead < -0.65) & (advance > 2.7) & (far < 7.7)] = 0
    kind[(np.minimum(far, rival) < 3.9) & (kind < 0)] = 1
    return [(int(t[k]), int(i[k]), int(j[k]), int(kind[k])) for k in np.flatnonzero(good & (kind >= 0))]


def extract(d, entries, arrays, group, count, separation, salt=0):
    rng = np.random.default_rng(SEEDS[group] + salt)
    games = GROUPS[group]
    by_game = {n: [] for n in games}
    for row in entries:
        by_game[int(d["game"][row[0]])].append(row)
    rows = []
    for n in games:
        name = f"G{n:03d}"
        with np.load(arrays / (name + ".npz"), allow_pickle=False) as z:
            disk = z["ice"]
            people = np.cumsum(z["skaters"], -1, dtype=np.int32).transpose(2, 0, 1)
        queues = [[] for _ in KINDS]
        r = by_game[n]
        for u in rng.permutation(len(r)):
            queues[r[u][-1]].append(r[u])
        used = []
        first = len(rows)
        while len(rows) - first < count and any(queues):
            for kind in rng.permutation(len(KINDS)):
                if len(rows) - first >= count:
                    break
                while queues[kind]:
                    idx, a, b, k = queues[kind].pop()
                    tick = int(d["tick"][idx])
                    if tick < openings.PAST - 1 or any(abs(tick - x) < separation for x in used):
                        continue
                    pick = np.full(10, -1)
                    pick[[0, 4, 5, 9]] = [a if a < 5 else b, 4, b if b >= 5 else a, 9]
                    there = pick >= 0
                    hand = np.where(there, d["hand"][idx][pick], 0)
                    if np.any(hand[there] == 0):
                        continue
                    sl = slice(tick - openings.PAST + 1, tick + 1)
                    v = np.where(there[:, None], people[sl][:, pick], 0)
                    ice = disk[sl]
                    if not openings.legal(
                        v / np.r_[np.full(16, 1000.0), np.ones(13)], ice / 1000, there
                    ):
                        continue
                    w = dict(
                        line="1v1",
                        kind=KINDS[k],
                        game=n,
                        tick=tick,
                        focus=0 if a < 5 else 5,
                        roles=np.array([1, 0, 0, 0, 3] * 2, "i1"),
                        hand=hand.astype("i1"),
                        puck=ice.astype("i4"),
                        people=v.astype("i4"),
                    )
                    try:
                        o = openings.built({key: np.array([v]) for key, v in w.items()}, 0)
                    except (ValueError, FloatingPointError):
                        continue
                    if not np.isfinite(o.b).all():
                        continue
                    rows.append(w)
                    used.append(tick)
                    break
    rng.shuffle(rows)
    return {k: np.stack([q[k] for q in rows]) for k in rows[0]}


def opposite(d, mask):
    out = {k: v.copy() for k, v in d.items()}
    swap = np.r_[5:10, 0:5]
    for k in ("roles", "hand"):
        out[k][mask] = d[k][mask][:, swap]
    out["people"][mask] = (d["people"][mask][:, :, swap] * openings.HALF_TURN).astype("i4")
    out["puck"][mask] = d["puck"][mask] * [-1, 1, -1, -1, 1, -1]
    out["focus"][mask] = 5 - d["focus"][mask]
    return out


def load(src, group):
    with np.load(src, allow_pickle=False) as f:
        d = dict(f)
    if any(k not in GROUPS[group] for k in d["game"]) or not np.isin(d["focus"], [0, 5]).all():
        raise ValueError("Wrong starts")
    if len(set(zip(d["game"], d["tick"]))) != len(d["game"]):
        raise ValueError("Repeated starts")
    return d


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("arrays", type=Path)
    a.add_argument("moments", type=Path)
    a.add_argument("group", choices=GROUPS)
    a.add_argument("dest", type=Path)
    a.add_argument("--per-game", type=int, default=12)
    a.add_argument("--apart", type=int, default=160)
    a.add_argument("--salt", type=int, default=0)
    a.add_argument("--exclude", type=Path, help="Reserve space around earlier iteration plays")
    args = a.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    if not (args.moments / "moments.npz").exists():
        from research import replays

        replays.ARRAYS = args.arrays
        lib.build(args.moments, games=GROUPS[args.group], quiet=True)
    d = lib.library(args.moments)
    entries = candidates(d, GROUPS[args.group])
    print("Candidates", np.bincount([x[-1] for x in entries]))
    if args.group in ("rematch", "angle", "exchange"):
        if args.exclude is None:
            raise ValueError("Use the folder with the earlier opening pools")
        reserved = ["draw"] if args.group == "exchange" else ["check", "probe", "return"]
        if args.group == "angle":
            reserved.extend(["rematch", "screen"])
        earlier = [load(args.exclude / (name + ".npz"), name) for name in reserved]
        used = {n: [] for n in GROUPS[args.group]}
        for q in earlier:
            for game, at in zip(q["game"], q["tick"]):
                used[game].append(int(at))
        entries = [
            r
            for r in entries
            if all(abs(int(d["tick"][r[0]]) - u) >= args.apart for u in used[d["game"][r[0]]])
        ]
    if args.group == "return":
        if args.exclude is None:
            raise ValueError("Supply the earlier probe positions")
        held = load(args.exclude, "probe")
        entries = [
            r
            for r in entries
            if not np.any(
                (held["game"] == d["game"][r[0]])
                & (abs(held["tick"].astype(np.int64) - int(d["tick"][r[0]])) < args.apart)
            )
        ]
    pool = extract(d, entries, args.arrays, args.group, args.per_game, args.apart, args.salt)
    print(
        "Used",
        len(pool["game"]),
        np.unique(pool["kind"], return_counts=True),
        np.unique(pool["game"], return_counts=True),
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **pool)
