"""Teach the shooter on measured swings, and test it on games that it did not learn from. Needs NumPy and SciPy.

    python -m examples.finish.train FOLDER                 the report below, a minute or two
    python -m examples.finish.train FOLDER --save          and new weights in finish.npz
    python -m examples.finish.train FOLDER --look          the saved weights on the goalie menus that no training has used
Add --fetch to download the measurements into FOLDER first (about 200 MB, checked against their SHA-256). --look needs two more files.
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from examples.drive.check import practice
from phl_brains import FIELDS
from research.flight import bank, finalists, keeper

from . import ROOT, SWINGS, signature, weights
from . import goalie as house
from .chance import chance, forecast, layers, like, rink, sees
from .player import HURRY, LEAST, hurry, may

NET = 40.25924
FAR, NEAR = 207, 140                        # goalie menus used here. The last 80 far ones and 58 close ones stay unseen
STRENGTH, FOLDS, WIDEST = 300, 8, 60
FIRST = np.r_[.06, 33, 3, 1.1, -1.55, 1.27, 1.25, 1.1, .85, .7, .6, .5]     # where the search for the save rule starts, and how far it goes
SPREAD = np.r_[.05, 15, 1.5, .3, .5, np.full(7, .3)]


def launch(obs, px, high, pz, vx, vy, vz, tick):
    """What a swing did, in the numbers of chance.forecast. The puck at its last touch, z toward the net."""
    side, x, out, _ = rink(obs)
    side, x, out, left = side[:, None], x[:, None], out[:, None], NET - pz
    aim = np.degrees(np.arctan2(vx, vz) - np.arctan2(-px, left))
    return np.stack([aim * side, tick, np.hypot(vx, vz), vy, (px - x) * side, left - out, high], -1)


def table(name, obs, arms, spin, game, ok, shot, did, **more):
    return dict(name=name, obs=obs.astype(float), arms=arms, spin=spin, game=game, ok=ok, did=np.where(shot[..., None], did, 0),
                shot=shot & (np.abs(did[..., 0]) < WIDEST), **more)


def empty_net(part, folder, fetch):
    d, a = bank.outcomes(22, part, folder, fetch=fetch)
    r, b, back = a["row"], a["launch"].astype(float), .03           # launch is measured 30 ms after the last touch
    vy = b[..., 4] + house.G * back
    did = launch(d["obs"][r].astype(float), b[..., 0] - b[..., 3] * back, b[..., 1] - (b[..., 4] + vy) / 2 * back,
                 b[..., 2] - b[..., 5] * back, b[..., 3], vy, b[..., 5], a["release"][..., 7].astype(float))
    return table(part, d["obs"][r], d["arms"][r], d["spin"][r], d["game"][r], (a["stable"] > 0) & (a["censored"] == 0),
                 (a["release"][..., 1] > 0) & (b[..., 5] > 5), did)


def with_goalie(count, near, folder, fetch):
    d = keeper.data(count, folder, near=near, fetch=fetch)
    menu = None if near else finalists.data(folder, fetch=fetch)
    obs, arms, spin = keeper.inputs(d, menu)
    e, at = d["shot"], np.zeros((count, 16, 46))
    wait = np.zeros(count) if near else np.rint(menu["decision"][d["index"]] * 10 / 3)
    for i, j in np.argwhere(e[..., 0] > 0):
        film = keeper.clip(d, i, j)
        at[i, j] = film[min(int(e[i, j, 1]), len(film) - 1)]
    did = launch(obs.astype(float), *np.moveaxis(at[..., :6], -1, 0), e[..., 1] + 1 - wait[:, None])
    game, pick = (d["game"], d["pick"]) if near else (menu["game"][d["index"]], menu["pick"][d["index"]])
    return table("near" if near else "far", obs, arms, spin, game, d["stable"] > 0, (e[..., 0] > 0) & (at[..., 5] > 5), did,
                 pick=pick, shots=e, at=at, goal=keeper.measures(d)["direct"], keeper=sees(obs.astype(float)), lag=0. if near else .1)


def ridge(x, y):
    mean, spread = x.mean(0), x.std(0) + 1e-3
    z = (x - mean) / spread
    w = np.linalg.solve(z.T @ z + STRENGTH * np.eye(z.shape[1]), z.T @ (y - y.mean(0))) / spread[:, None]
    return w, y.mean(0) - mean @ w


def flat(tables, name):
    return np.concatenate([t[name].reshape(-1, *t[name].shape[2:]) for t in tables])


def lines(known, did, shot, ok, rows):
    """The straight-line layers, learned from these rows. Where the puck goes needs a shot, whether there is one does not."""
    w = {}
    for i, z in enumerate(known):
        a, b = rows & ok & shot, rows & ok
        (w1, c1), (w2, c2) = ridge(z[a].astype(float), did[a]), ridge(z[b].astype(float), shot[b][:, None].astype(float))
        w[f"{i}.w"], w[f"{i}.c"] = np.hstack([w1, w2]).astype("f4"), np.r_[c1, c2].astype("f4")
    return w


def teach(tables):
    """The layers, and for every measured swing how far off they were when its game was left out."""
    known = [np.concatenate([t["known"][i].reshape(-1, t["known"][i].shape[-1]) for t in tables]) for i in range(6)]
    did, shot, ok = (flat(tables, k) for k in ("did", "shot", "ok"))
    game = np.concatenate([np.repeat(t["game"], t["ok"].shape[1]) for t in tables])
    out = np.concatenate([np.repeat(rink(t["obs"])[2], t["ok"].shape[1]) for t in tables])
    said, parts = np.zeros((len(did), 8)), []
    for f in range(FOLDS):
        parts.append(lines(known, did, shot, ok, game % FOLDS != f))
        rows = game % FOLDS == f
        said[rows] = forecast(parts[-1], [z[rows] for z in known])
    library = dict(like=like(said, out)[ok].astype("f2"), miss=(did - said[:, :7])[ok].astype("f2"), shot=shot[ok])
    return lines(known, did, shot, ok, np.ones(len(did), bool)) | library, parts, game[ok], (did, said, shot & ok, np.concatenate(
        [np.full(t["ok"].size, i) for i, t in enumerate(tables)]))


def steps(tables):
    """How the goalie moves from the skater's picture of him to the last touch."""
    rows = []
    for t in tables:
        for i, j in np.argwhere(t["shot"] & t["ok"]):
            a = t["at"][i, j]
            rows.append((*t["keeper"][i], t["did"][i, j, 1] / 100 + t["lag"], a[0], NET - a[2], a[18], NET - a[20], a[25], -a[27]))
    x, out, vx, vout, s, px, pout, x1, out1, vx1, vout1 = np.array(rows).T
    s, side, back = np.minimum(s, .5), house.TURNS * px / np.maximum(np.hypot(px, pout), .5) - x, house.STANDS - out
    solve = lambda y, *a: np.linalg.lstsq(np.column_stack(a), y, rcond=None)[0].astype("f4")
    return dict(side=solve(x1 - x, vx * s, vx * s * s, side * s, side * s * s), out=solve(out1 - out, vout * s, vout * s * s, back * s, back * s * s),
                pace=solve(vx1, vx, side, side * s), back=solve(vout1, vout, back * s))


def on_target(tables):
    """One row per shot on target: its gap, time, his drift, the height, whether it went in, and the menu."""
    rows = []
    for k, t in enumerate(tables):
        e = t["shots"]
        for i, j in np.argwhere((e[..., 0] > 0) & (e[..., 4] > 0) & np.isin(e[..., 7], (1, 2, 6))):
            a = t["at"][i, j]
            gap = house.beside((a[18], NET - a[20], a[25], -a[27]), (a[0], NET - a[2]), e[i, j, 9], np.hypot(a[3], a[5]), a[4], a[1])
            rows.append((*map(float, gap), e[i, j, 7] != 2, 1000 * k + i, t["game"][i]))
    return np.array(rows)


def rule(shots):
    """The save rule. A menu counts like four shots at most, because its shots are alike."""
    from scipy.optimize import minimize
    *x, y, menu, _ = shots.T
    _, which, many = np.unique(menu, return_inverse=True, return_counts=True)
    share = np.minimum(1, 4 / many[which])

    def loss(w):
        p = house.beaten(*x, np.r_[np.abs(w[:3]), w[3:]])
        return (-(share * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() + .5 * (((w - FIRST) / SPREAD) ** 2).sum()
                + .5 * (((np.diff(w[5:]) - np.diff(FIRST[5:])) / .15) ** 2).sum())

    w = minimize(loss, FIRST, method="Powell", options=dict(maxiter=60, xtol=1e-3, ftol=1e-6)).x
    return np.r_[np.abs(w[:3]), w[3:]].astype("f4")


def auc(p, y):
    order = np.argsort(np.argsort(p))
    n = int(y.sum())
    return (order[y > 0].sum() - n * (n - 1) / 2) / (n * (len(y) - n))


def shoots(t, full):
    """The menus in which the player would shoot at once: he may, and the best chance reaches his bar."""
    x = [dict(zip(FIELDS, o)) for o in t["obs"].tolist()]
    return np.array([may(v) and p >= LEAST * (HURRY if hurry(v) else 1) for v, p in zip(x, full.max(1))])


def report(name, full, empty, t, rows=slice(None)):
    i = np.arange(len(full))[rows]
    goal, choice = t["goal"], full.argmax(1)
    new, old = goal[i, choice[i]].astype(int), goal[i, t["pick"][i]].astype(int)
    print(f"{name}: {len(i)} menus. Drive {old.sum()} goals, best on an open net {goal[i, empty.argmax(1)[i]].sum()}, sees the goalie {new.sum()} "
          f"(+{(new > old).sum()} -{(new < old).sum()}), random {goal[i].mean(1).sum():.1f}, best possible {goal[i].any(1).sum()}. "
          f"It expected {full[i].sum():.0f} goals from all swings, {goal[i].sum()} came. AUC {auc(full[i].ravel(), goal[i].ravel()):.3f}")
    return full.max(1)[i], new, old, t["game"][i], shoots(t, full)[i]


def chances(rows):
    p, new, old, game, fire = (np.concatenate(v) for v in zip(*rows))
    for a, b in ((0, .1), (.1, .3), (.3, .5), (.5, 1.01)):
        k = (p >= a) & (p < b)
        print(f"   best chance {a:.0%} to {min(b, 1):.0%}: {k.sum()} menus, it says {p[k].sum():.1f} goals, {new[k].sum()} came. Drive's own picks there: {old[k].sum()}")
    if not fire.any():
        return print("   the player would not shoot in any of them")
    by = np.array([[new[k].sum(), p[k].sum()] for k in (fire & (game == g) for g in np.unique(game[fire]))])
    came, said = by[np.random.default_rng(0).integers(len(by), size=(10000, len(by)))].sum(1).T
    low, high = np.quantile(came / said, (.025, .975))
    print(f"   where the player would shoot: {fire.sum()} menus, it says {p[fire].sum():.1f}, {new[fire].sum()} came, Drive's own picks {old[fire].sum()}. "
          f"Came / said {new[fire].sum() / p[fire].sum():.2f}, 95% by whole games {low:.2f} to {high:.2f}")


def part(t, rows):
    """The same table with these starts only."""
    return {k: v[rows] if isinstance(v, np.ndarray) and len(v) == len(rows) else v for k, v in t.items() if k != "known"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--look", action="store_true")
    a = parser.parse_args()
    actor = practice()

    def ready(t):
        return t | dict(known=layers(actor, t["obs"], t["arms"], t["spin"]))

    if a.look:
        w, rows = weights(), []
        for count, near, seen in ((198, True, NEAR), (287, False, FAR)):
            t = ready(with_goalie(count, near, a.folder, a.fetch))
            empty, full = chance(w, t["obs"], t["known"], t["keeper"], t["lag"])
            rows.append(report(f"{t['name']}, never seen", full, empty, t, slice(seen, None)))
            chances(rows[-1:])
        print("both together")
        return chances(rows)
    tables = [ready(t) for t in (empty_net("check", a.folder, a.fetch), empty_net("train156", a.folder, a.fetch),
                                 with_goalie(FAR, False, a.folder, a.fetch), with_goalie(NEAR, True, a.folder, a.fetch))]
    w, parts, games, (did, said, fine, which) = teach(tables)
    for i, t in enumerate(tables):
        k = fine & (which == i)
        miss = np.median(np.abs(did[k] - said[k, :7]), 0)
        print(f"{t['name']}: off by {miss[0]:.1f} degrees, {miss[1]:.1f} ticks, {miss[2]:.1f} m/s, {miss[4]:.2f} and {miss[5]:.2f} m (medians, games left out)")
    goalies, rows = tables[2:], []
    shots = on_target(goalies)
    held, saves = np.zeros(len(shots)), []                      # the save rule and the goalie's movement, each without the games of its fold
    for f in range(FOLDS):
        out = shots[:, -1] % FOLDS == f
        saves.append(steps([part(t, t["game"] % FOLDS != f) for t in goalies]) | dict(rule=rule(shots[~out])))
        held[out] = house.beaten(*shots[out, :4].T, saves[f]["rule"])
    print(f"the save rule: {len(shots)} shots on target, {int(shots[:, 4].sum())} goals, {held.sum():.0f} expected, AUC {auc(held, shots[:, 4]):.3f} (games left out)")
    w |= steps(goalies) | dict(rule=rule(shots))
    print("reacts after {:.2f} s, gains {:.0f} m/s2 up to {:.1f} m/s, keeps {:.1f} of his drift. Covers".format(*w["rule"][:4]),
          ", ".join(f"{c:.2f} m at {h} m" for c, h in zip(w["rule"][5:], house.HEIGHTS)))
    for t in goalies:
        empty, full = np.zeros(t["ok"].shape), np.zeros(t["ok"].shape)
        for f in range(FOLDS):
            k = np.flatnonzero(t["game"] % FOLDS == f)
            other = games % FOLDS != f
            if len(k):
                empty[k], full[k] = chance(w | parts[f] | saves[f], t["obs"][k], [z[k] for z in t["known"]], t["keeper"][k], t["lag"], lambda _: other)
        rows.append(report(f"{t['name']}, games left out", full, empty, t))
        chances(rows[-1:])
    print("both together")
    chances(rows)
    if a.save:
        file, page = ROOT / "finish.npz", ROOT / "__init__.py"
        np.savez_compressed(file, **{k: np.asarray(w[k], np.dtype(kind)) for k, (kind, _) in signature(len(w["shot"])).items()})
        text = page.read_text(encoding="utf-8")
        text = re.sub(r'WEIGHTS = "\w+"', f'WEIGHTS = "{sha256(file.read_bytes()).hexdigest()}"', text)
        page.write_text(re.sub(r"SWINGS = \d+ ", f"SWINGS = {len(w['shot'])} ", text), encoding="utf-8")
        print("saved", file.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
