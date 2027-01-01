"""One 24 s shift per development game, in both colours and with independent skaters."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from research.brain import starts as lib
from . import pool, recount, run

GROUP = "exchange"
CLEARANCE = 720
SALT = 5362
SECONDS = 24
METHOD = "two-way-1"


def previous(root):
    games = {n: [] for n in pool.GROUPS[GROUP]}
    for group in ("draw", "exchange"):
        d = pool.load(root / (group + ".npz"), group)
        if len(d["game"]) != 123:
            raise ValueError("Need both complete earlier draws")
        for game, tick in zip(d["game"], d["tick"], strict=True):
            games[int(game)].append(int(tick))
    if any(len(set(times)) != 6 for times in games.values()):
        raise ValueError("Need six different earlier starts per game")
    return games


def allowed(history, game, tick):
    return all(abs(int(tick) - prior) >= CLEARANCE for prior in history[int(game)])


def board(pool_file):
    manifest = []
    for d, i, side, _, seed in run.schedule(pool_file, GROUP, True):
        manifest.append((seed, side * 5, f"1v1-G{d['game'][i]:03d}-{d['tick'][i]}", str(d["kind"][i])))
    data = json.dumps(sorted(manifest), separators=(",", ":")).encode("ascii")
    return sha256(data).hexdigest()


def course(a):
    prior = previous(a.earlier)
    if not (a.moments / "moments.npz").exists():
        from research import replays

        replays.ARRAYS = a.arrays
        lib.build(a.moments, games=pool.GROUPS[GROUP], quiet=True)
    d = lib.library(a.moments)
    kinds = {g: n % 3 for n, g in enumerate(pool.GROUPS[GROUP])}
    use = [
        (i, u, v, z)
        for i, u, v, z in pool.candidates(d, pool.GROUPS[GROUP])
        if z == kinds[int(d["game"][i])] and allowed(prior, d["game"][i], d["tick"][i])
    ]
    selected = pool.extract(d, use, a.arrays, GROUP, 1, CLEARANCE, SALT)
    missing = set(prior) - set(selected["game"])
    if missing or len(selected["game"]) != len(prior):
        raise ValueError(f"Could not seat all games {sorted(missing)}")
    for g, t, k in zip(selected["game"], selected["tick"], selected["kind"], strict=True):
        if not allowed(prior, g, t) or pool.KINDS[kinds[int(g)]] != k:
            raise ValueError("Ineligible position")
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **selected)
    print("starts", len(selected["game"]), Counter(map(str, selected["kind"])))
    print("schedule", board(a.dest))
    print("archive", run.digest(a.dest))


def combine(packs):
    (b, settings), (i, inside), (s, shot) = packs
    if not (set(s) <= set(i) <= set(b)) or any(
        not np.array_equal(b[k], v) for subset in (i, s) for k, v in subset.items()
    ):
        raise ValueError("Different underlying player weights")
    turn = settings["steering"]
    check = inside["steering"]
    release = shot["release"]
    if (
        set(turn) != {"base", "carry", "check"}
        or not check.get("inside")
        or check != {k: turn[k] for k in ("base", "check")} | {"inside": True}
        or turn["base"] != recount.SWITCH
        or release["parent"] != recount.SWITCH
    ):
        raise ValueError("Different turn or shooting parent")
    base = {k: v for k, v in shot.items() if k != "release"}
    if settings != dict(base, steering=turn, balance=settings["balance"]) or inside != dict(
        base, steering=check
    ):
        raise ValueError("Different underlying decisions")
    return dict(settings, steering=dict(turn, inside=True), release=release, combination=METHOD)


def equip(a):
    from . import actor

    packs = []
    for path, want in (
        (a.balance, recount.BALANCE),
        (a.inside, recount.INSIDE),
        (a.shot, recount.SHOOTING),
    ):
        if run.digest(path) != want:
            raise ValueError("Unexpected source")
        with np.load(path, allow_pickle=False) as f:
            arrays = dict(f)
        packs.append((arrays, json.loads(arrays.pop("settings").tobytes())))
    settings = combine(packs)
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1"), **packs[0][0]
        )
    actor.load(a.dest)
    print("Two-way", run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for action, names in (
        (course, ("arrays", "moments", "earlier", "dest")),
        (equip, ("balance", "inside", "shot", "dest")),
    ):
        cmd = sub.add_parser(action.__name__)
        for name in names:
            cmd.add_argument(name, type=Path)
        cmd.set_defaults(fn=action)
    a = p.parse_args()
    a.fn(a)
