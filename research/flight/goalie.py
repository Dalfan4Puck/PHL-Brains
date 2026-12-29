"""Run Drive's possible releases against a reactive goalie using local Puck, CTU and house weights.

The two players are initialized from anonymous movement history. The shooter's
approach is fixed. The keeper sees the regular house inputs and may move freely.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from phl_brains.ctu import cli, geometry, score, finish, skater
from phl_brains.ctu.openings import Opening
from examples.drive import check
from examples.drive.duels import verified
from examples.release import _read
from . import bank, finalists, keeper
from .local import open_ice

HISTORY = {
    "goalie-starts.npz": (3732361, "7f4d7b477fa7ac3a62e0d682880f2f7b6380794ef59585ee6b453c8d36a40323"),
    "near-starts.npz": (1591891, "e4cb6bfcb43d59b1520ce291947be5dfad1ce633e0c40f7515ffdac107f5d767"),
}


def history(folder=bank.DEFAULT, *, near=False, fetch=False):
    file = "near-starts.npz" if near else "goalie-starts.npz"
    n = 198 if near else 468
    spec = dict(f=("<f4", (n, 34, 12)), b=("<f4", (n, 34, 2, 48)))
    if near:
        spec.update(
            game=("<i4", (n,)), feet=("<f4", (n, 5)), previous=("<f4", (n, 2)), distance=("<f4", (n,))
        )
    verified(folder, file, fetch, assets=HISTORY, base=bank.BASE)
    h = _read(Path(folder) / file, HISTORY[file][1], spec)
    b = h["b"]
    f = h["f"]
    if not (b[:, :, :, 0] == [1, -1]).all() or not (b[:, :, :, 2] == [0, 1]).all() or b[:, :, :, 46:].any():
        raise ValueError("Unexpected players")
    if not (f[:, :, 0] == np.arange(-33, 1)).all() or f[:, :, [1, 2, 3, 10, 11]].any():
        raise ValueError("Unexpected history")
    if near:
        if not np.isin(h["game"], list(range(59, 85)) + list(range(90, 101))).all():
            raise ValueError("Training games only")
        if np.any((h["distance"] < 2) | (h["distance"] > 8)) or np.max(abs(h["feet"])) > 1:
            raise ValueError("Outside close set")
    return h


def opening(h, j):
    """Center the recorded pair in the house slots for a skater and opposing goalie."""
    b = np.zeros((34, 10, 48), "f")
    b[:, [0, 9]] = h["b"][j]
    roles = np.zeros(10, "i4")
    roles[[0, 9]] = [1, 3]
    return Opening(
        "Shot" + str(j), "shot", 0, h["f"][j].copy(), b, roles, np.array([0, 0, 0, 1, 0, 0, 0], "f"), "1v0-g"
    )


class Keep:
    """Inject the goalie controls without modifying the shooter or the game."""

    def __init__(self, ice, team, scene):
        self.ice = ice
        self.team = team
        self.scene = scene
        self.pose = None

    def begin(self, f, b, spin):
        self.team.skating.assign(1)
        self.team.begin(self.scene)
        self.pose = self.scene.reset(self.ice)
        self.trace = []
        self.history = [self.pose]
        if not np.array_equal(f[4:10], self.scene.f[-1, 4:10]) or not np.array_equal(
            b[0], self.scene.b[-1, 0]
        ):
            raise ValueError("Wrong history")
        return self.pose

    def interval(self, n, u, wrists):
        k = int(self.pose.f[0])
        goal = self.team.step(self.pose)
        if set(self.team.guards) != {9}:
            raise ValueError(self.team.guards.keys())
        at = self.team.skating.wrists(self.pose, k, goal)
        custom = dict(wrists)
        if 9 in at:
            custom[9] = at[9]
        cmd = u.copy()
        cmd[9] = goal[9]
        self.pose, raw = self.ice.interval(n, cmd, custom)
        self.trace.append(raw)
        self.history.append(self.pose)
        return self.pose, raw


def choices(keep, actor, d, j):
    pose = keep.begin(keep.scene.f[-1], keep.scene.b[-1], keep.scene.spin)
    cmd = pose.hold()[0]
    cmd[:5] = d["moves"][j, 0]
    old = (*map(float, d["previous"][j]), 9.0, float(cmd[6]), float(cmd[7]), 0.0, 0.0, float(cmd[5]))
    x = skater.view(pose.b, pose.b, pose.f[4:10], keep.scene.roles, 0, cmd, 30, 900)
    return finalists.options(x, old, actor.base, actor.strike)


def shot(keep, actor, d, j, t, idx, prior, tape):
    chosen = finalists.play(keep, actor, d, j, "hold", t, idx, prior, tape)
    raw = np.vstack(keep.trace)
    b, h = score.samples(keep.history, raw)
    event = np.array([0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1], "f")
    start = int(np.rint(10 * t / 3.0))
    order = list(finish.attempts(raw, b, h))
    trials = [e for e in order if e["actor"] == 0 and e["tick"] >= start]
    if trials:
        e = trials[0]
        event = np.array(
            [
                1,
                e["tick"],
                e["depth"],
                e["speed"],
                int(e["onTarget"]),
                int(e["placed"]),
                int(e["corner"]),
                keeper.RESULTS.index(e["result"]),
                int(e["xy"] is not None),
                *(e["xy"] or (0, 0)),
                e["end"],
            ],
            "f",
        )
    k = b[:, 9]
    tip = geometry.blade(k)[0]
    info = np.column_stack(
        (chosen[4], k[:, 4:18], k[:, 19:22], tip, h[:, 9, [0, 1, 6, 7]], b[:, 0, [4, 6]], raw[:, 619:621])
    ).astype("f")
    assert np.isfinite(info).all()
    # Current and delayed goalie view, restricted to the sandbox sensor values.
    lag = keep.history[max(0, t - 3)].b[9]
    pose = keep.history[t].b[9]
    diff = abs(chosen[2][t] - tape["obs"][tape["pos"][j] + t])
    metric = [
        diff[[11, 12, 15, 16, 18, 24, 25, 26, 29, 30, 31]].max(),
        diff[[3, 4, 19, 20, 21, 27, 28]].max(),
        diff[[13, 14]].max(),
    ]
    return dict(
        data=info,
        decision=chosen[2][t],
        event=event,
        lag=lag[:38],
        body=pose[:38],
        delta=metric,
        size=len(raw),
        goal=bool(np.any(raw[:, 11] > 0)),
        early=bool((h[:start, 9, [0, 1, 6, 7]] > 0.002).any()),
        attempts=len(trials),
    )


def sources(folder, near, fetch):
    h = history(folder, near=near, fetch=fetch)
    if near:
        d = dict(
            moves=np.repeat(h["feet"][:, None], 26, axis=1),
            puck=h["f"][:, -1, 4:10],
            body=h["b"][:, -1, 0],
            previous=h["previous"],
        )
        tape = dict(obs=np.zeros((len(d["puck"]), 41), "f"), pos=np.arange(len(d["puck"]) + 1))
        return h, d, tape, None, np.arange(len(h["game"])), h["distance"]
    d = finalists.starting(folder, fetch)
    if not np.array_equal(d["puck"], h["f"][:, -1, 4:10]) or not np.array_equal(d["body"], h["b"][:, -1, 0]):
        raise ValueError("Start positions do not match")
    tape = finalists.recording(folder, fetch)
    a = finalists.data(folder, fetch=fetch)
    z = a["obs"]
    distance = np.hypot(z[:, 30] - z[:, 15], z[:, 31] - z[:, 16])
    return h, d, tape, a, np.argsort(distance, kind="stable"), distance


def run_one(ice, team, actor, source, k):
    h, d, tape, a, order, dist = source
    j = int(a["row"][k]) if a is not None else int(k)
    keep = Keep(ice, team, opening(h, j))
    if a is None:
        prior = choices(keep, actor, d, j)
        t = 0
        tape["obs"][j] = prior["obs"][:41]
    else:
        prior = {key: a[key][k] for key in ("obs", "arms", "spin", "order", "pick")}
        t = int(a["decision"][k])
    rows = [shot(keep, actor, d, j, t, idx, prior, tape) for idx in range(16)]
    cols = {
        key: np.vstack([v[key] for v in rows]) if key == "data" else np.array([v[key] for v in rows])
        for key in rows[0]
    }
    result = dict(idx=k, initial=h["b"][j, -1, 1, :38], distance=dist[k], **cols)
    if a is None:
        result.update(game=h["game"][j], **prior)
    else:
        result["row"] = j
    return result


def join(rows):
    d = {key: np.stack([z[key] for z in rows]) for key in rows[0] if key != "data"}
    b = d["initial"]
    net = np.hypot(b[:, 4], b[:, 6] - 40.25924)
    stable = (d["delta"] < [0.02, 0.55, 0.005]).all(-1)
    offset = np.r_[0, d["size"].cumsum()].astype("<i4")
    data = np.vstack([z["data"] for z in rows])
    result = dict(index=d["idx"])
    if "row" in d:
        result["row"] = d["row"]
    else:
        result.update({key: d[key] for key in ("game", "obs", "spin", "order", "arms", "pick")})
    result.update(
        distance=d["distance"],
        initial=b,
        near=net <= 5.0,
        delayed=d["lag"],
        keeper=d["body"],
        start=d["decision"],
        drift=d["delta"],
        stable=stable,
        intervened=d["early"],
        attempts=d["attempts"],
        goal=d["goal"],
        shot=d["event"],
        offset=offset,
        data=data,
    )
    spec = keeper.signature(len(rows), len(data), "obs" in d)
    return keeper.validate({k: result[k].astype(dtype, copy=False) for k, (dtype, shape) in spec.items()})


def play(source, dest, offset=0, limit=1):
    import torch
    from phl_brains.ctu import house

    order = source[4]
    if not 0 <= offset < len(order) or limit < 1:
        raise ValueError("No such set of starts")
    cli.numerics()
    rows = []
    with torch.inference_mode():
        team = house.load()
        actor = check.practice()
        with open_ice(dest) as ice:
            for pos, k in enumerate(order[offset : offset + limit], offset):
                rows.append(run_one(ice, team, actor, source, k))
                print("Completed", pos, "source index", int(k), flush=True)
    result = join(rows)
    resets = 17 if source[3] is None else 16
    if ice.total != len(result["data"]) + resets * 55 * len(rows):
        raise ValueError("Missing physics ticks")
    with (dest / "result.npz").open("xb") as out:
        np.savez_compressed(out, **result)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--near", action="store_true")
    p.add_argument("--play", type=Path, required=True, help="Fresh directory for local CTU output")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=1, help="Number of starts, 16 physics runs per start")
    args = p.parse_args()
    source = sources(args.folder, args.near, args.fetch)
    result = play(source, args.play, args.offset, args.limit)
    keeper.report(result, source[3])


if __name__ == "__main__":
    main()
