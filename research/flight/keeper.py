"""Validate a set of fixed shots with a reactive house keeper and account for late triggers."""

from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from phl_brains.ctu import geometry
from . import bank, finalists

FILES = {
    "near-140.npz": (22858790, "6f16933dabab5669d8fc6f6a4d598fd9a828058f1014bb04bed64e7668cd90ce", 194351),
    "goalie-207.npz": (41236879, "0b389dc0521b0f45efffd94e06124a0659ccf3148fdcb33d1aeafa53eed3c2b5", 353393),
    "near-198.npz": (31748424, "224508a9e6f2912c163d068e0a5460172b2bd515ecc95d35c1785acc3fef47df", 270270),
    "goalie-287.npz": (59374436, "83a80b802894cb7956b6075d5472a01627fb95ed89df7347d05557a169d5cc98", 507225),
    "goalie-135.npz": (26111033, "d7e60ce5ac47363e951f8089434dfb72d080f79cc6b1862c104620ffd1cb9b68", 224275),
    "near-82.npz": (13173817, "7cdc7d357fa60a0d22f0a23ef14f6e7a9e55435b2b4ce160088e38aa59e09e84", 111739),
    "goalie-24.npz": (3841737, "5c9de55cb2fa2c819a382b15f5c7c5f4aab8edc9206beac8fd7a377cf4a91091", 33737),
    "goalie-64.npz": (11396871, "90c429f0d0715b1d344c5b1cea9b459d905e39e3a3864bb42742b20ba27fdb6d", 99014),
    "near-40.npz": (6351087, "181dc2b4dad66c2832b4bfa86149767c26156bd290dec87440edfa2b2e284cfe", 53757),
}
RESULTS = ("none", "goal", "keeper", "iron", "blocked", "wide", "plane", "timeout")
SHOT = (
    "exists",
    "tick",
    "depth",
    "speed",
    "on",
    "placed",
    "corner",
    "result",
    "has_xy",
    "x",
    "height",
    "end",
)


def signature(n, ticks, near=False):
    def row(*tail, dtype="<f4"):
        return (dtype, (n, *tail))

    def cell(*tail, dtype="<f4"):
        return row(16, *tail, dtype=dtype)

    base = dict(index=row(dtype="<i4"))
    if near:
        base.update(
            game=row(dtype="<i4"),
            obs=row(160),
            spin=row(),
            order=cell(dtype="<i4"),
            arms=cell(13, 3),
            pick=row(dtype="<i4"),
        )
    else:
        base["row"] = row(dtype="<i4")
    base.update(
        distance=row(),
        initial=row(38),
        near=row(dtype="i1"),
        delayed=cell(38),
        keeper=cell(38),
        start=cell(41),
        drift=cell(3),
        stable=cell(dtype="i1"),
        intervened=cell(dtype="i1"),
        attempts=cell(dtype="<i4"),
        goal=cell(dtype="i1"),
        shot=cell(12),
        offset=("<i4", (n * 16 + 1,)),
        data=("<f4", (ticks, 46)),
    )
    return base


def validate(d):
    n = len(d["index"])
    p = d["offset"]
    near = "obs" in d
    for name, (typ, shape) in signature(n, len(d["data"]), near).items():
        value = d[name]
        if value.dtype != np.dtype(typ) or value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid " + name)
        if typ == "i1" and not np.isin(value, [0, 1]).all():
            raise ValueError("Invalid flag")
    if n < 1 or np.any(d["index"] < 0) or np.any(d["index"] >= (198 if near else 287)):
        raise ValueError("No such decision")
    if near:
        if not np.isin(d["pick"], np.arange(16)).all() or not np.isin(d["order"], np.arange(1280)).all():
            raise ValueError("Invalid arm")
        if not np.isin(d["game"], list(range(59, 85)) + list(range(90, 101))).all():
            raise ValueError("Expected training games")
    elif np.any((d["row"] < 0) | (d["row"] >= 468)):
        raise ValueError("Unknown start")
    if len(np.unique(d["index"])) != n or p[0] != 0 or p[-1] != len(d["data"]) or np.any(np.diff(p) < 1):
        raise ValueError("Bad row or tape offsets")
    stable = (d["drift"] < [0.02, 0.55, 0.005]).all(-1)
    nearby = np.hypot(d["initial"][:, 4], d["initial"][:, 6] - 40.25924) <= 5.0
    if not np.array_equal(d["stable"], stable) or not np.array_equal(d["near"], nearby):
        raise ValueError("Bad starting pose")
    s = d["shot"]
    if not np.isin(s[:, :, 7], np.arange(len(RESULTS))).all() or not np.array_equal(
        d["attempts"] > 0, s[:, :, 0]
    ):
        raise ValueError("Invalid attempt")
    live = s[:, :, 0] > 0
    spans = np.diff(p).reshape(n, 16)
    if np.any(live & ((s[:, :, 1] < 0) | (s[:, :, 11] < s[:, :, 1]) | (s[:, :, 11] >= spans))):
        raise ValueError("Shot tick outside the trace")
    if not np.isin(d["data"][:, 16], [0.0, 1.0]).all():
        raise ValueError("Invalid trigger")
    if not np.isin(s[:, :, [0, 4, 5, 6, 8]], [0.0, 1.0]).all() or (d["attempts"] < 0).any():
        raise ValueError("Invalid classification")
    if (
        not np.array_equal(s[:, :, 7] > 0, live)
        or not np.equal(np.rint(s[:, :, [1, 11]]), s[:, :, [1, 11]]).all()
    ):
        raise ValueError("Inconsistent event")
    goal = np.maximum.reduceat(d["data"][:, 16], p[:-1]).reshape(n, 16) > 0.5
    if not np.array_equal(goal, d["goal"]):
        raise ValueError("Goal trigger mismatch")
    return d


def data(n=287, folder=bank.DEFAULT, *, near=False, fetch=False):
    key = ("near-" if near else "goalie-") + str(n) + ".npz"
    if key not in FILES:
        raise ValueError("No such table")
    spec = signature(n, FILES[key][2], near)
    from examples.drive.duels import verified
    from examples.release import _read

    verified(folder, key, fetch, assets={key: FILES[key][:2]}, base=bank.BASE)
    return validate(_read(Path(folder) / key, FILES[key][1], spec))


def clip(d, j, choice):
    if not 0 <= j < len(d["index"]) or not 0 <= choice < 16:
        raise ValueError("Unknown row or option")
    start = j * 16 + choice
    a, b = d["offset"][start : start + 2]
    return d["data"][a:b]


def triggers(d):
    """Return a zero-based trigger tick for each simulation, or -1."""
    p = d["offset"]
    ix = np.flatnonzero(d["data"][:, 16] > 0.5)
    row = np.searchsorted(p[1:], ix, side="right")
    buf = np.full(len(p) - 1, len(d["data"]), dtype=np.int64)
    np.minimum.at(buf, row, ix - p[row])
    return np.where(buf < len(d["data"]), buf, -1).reshape(-1, 16)


def measures(d):
    # A center crossing may precede the scoreboard by a sample or two.
    # A late rebound can score too. Keep the two outcomes separate.
    s = d["shot"]
    result = s[:, :, 7]
    t = triggers(d)
    goal = t >= 0
    plane = (result == 6) & goal & (t >= s[:, :, 11]) & (t - s[:, :, 11] <= 2)
    direct = goal & ((result == 1) | plane)
    return dict(
        goals=goal,
        direct=direct,
        late_plane=plane,
        other=goal & ~direct,
        hard=direct & (s[:, :, 3] >= 32),
        placed=direct & (s[:, :, 5] > 0),
        corner=direct & (s[:, :, 6] > 0),
        attempts=s[:, :, 0] > 0,
        on=s[:, :, 4] > 0,
        save=(result == 2) & ~goal & (s[:, :, 4] > 0),
    )


def keeper_fields(obs, lag):
    """Convert the delayed keeper to the 12 public sensors, in the skater's frame."""
    right = np.column_stack((obs[:, 14], obs[:, 13]))
    front = np.column_stack((-obs[:, 13], obs[:, 14]))

    def project(a):
        return (a * right).sum(1), (a * front).sum(1)

    body = lag[:, [4, 6]] - obs[:, 11:13]
    velocity = lag[:, [11, 13]]
    tip = geometry.blade(lag)[0]
    stick = tip[:, [0, 2]] - obs[:, 11:13]
    r, f = project(body)
    sr, sf = project(stick)
    stick_gap = np.sqrt((sr - obs[:, 15]) ** 2 + (sf - obs[:, 16]) ** 2 + (tip[:, 1] - obs[:, 18]) ** 2)
    puck_gap = np.hypot(r - obs[:, 15], f - obs[:, 16])
    return np.column_stack(
        (
            r,
            f,
            geometry.length(body),
            geometry.length(velocity),
            *project(velocity),
            sr,
            sf,
            stick_gap,
            puck_gap,
            lag[:, 3],
            np.zeros(len(lag)),
        )
    ).astype("f")


def inputs(d, menu=None):
    """Return only the observation and feasible choices at the decision. No outcome labels."""
    if "obs" in d:
        return d["obs"].copy(), d["arms"], d["spin"]
    if menu is None:
        raise ValueError("Load the original menus with finalists.data()")
    ix = d["index"]
    if not np.array_equal(d["row"], menu["row"][ix]):
        raise ValueError("Wrong source order")
    if not np.array_equal(d["start"][:, 0, :2], menu["obs"][ix, :2].astype("f")):
        raise ValueError("Wrong observation")
    obs = menu["obs"][ix].astype("f")
    # Use the same delayed sighting for all 16 alternatives. Never select the best reset afterwards.
    obs[:, 128:140] = keeper_fields(obs, d["delayed"][:, 0])
    return obs, menu["arms"][ix], menu["spin"][ix]


def common(d):
    return (d["near"] > 0) & d["stable"].all(1) & ~d["intervened"].any(1)


def report(d, menu=None):
    n = len(d["index"])
    idx = np.arange(n)
    base = d["pick"] if "pick" in d else menu["pick"][d["index"]]
    f = measures(d)
    print("Starts / choices / same starts after exclusions", n, n * 16, int(common(d).sum()))
    print("All outcomes followed by Drive picks")
    print(*f)
    for keep in (np.ones(n, bool), common(d)):
        print("Starts", int(keep.sum()))
        print(*(int(v[keep].sum()) for v in f.values()))
        print(*(int(v[idx, base][keep].sum()) for v in f.values()))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--count", type=int)
    p.add_argument("--near", action="store_true")
    args = p.parse_args()
    if args.count is None:
        args.count = 198 if args.near else 287
    d = data(args.count, args.folder, fetch=args.fetch, near=args.near)
    menu = None if args.near else finalists.data(args.folder, fetch=args.fetch)
    inputs(d, menu)
    report(d, menu)


if __name__ == "__main__":
    main()
