"""Show the same carrier a check from either side. Controlled observations first, real rink separately."""

from pathlib import Path
import argparse
import numpy as np
import torch
from research.brain import openings
from phl_brains.ctu import skater
from . import flank, pool, run, scrimmage

LOOK = 7


def change(d, i, fore, lateral, delay):
    """Rotate a whole real skater track as a rigid body into an approaching lane."""
    c = int(d["focus"][i])
    j = 5 - c
    b = d["people"][i]
    at = b[-1, c, :2]
    facing = flank.unit(b[-1, c, 4:6])
    direction = flank.unit(b[-1, c, 2:4])
    puck = d["puck"][i]
    if facing @ direction < 0.87 or np.linalg.norm(b[-1, c, 2:4]) < 3000:
        return
    defender = b[-1, j]
    if (
        np.linalg.norm(defender[2:4]) < 4200
        or flank.unit(defender[4:6]) @ flank.unit(defender[2:4]) < 0.82
    ):
        return
    across = facing[[1, 0]] * np.array([1, -1])
    records = []
    for side in (-1, 1):
        where = at + facing * fore + side * lateral * across
        aim = at + b[-1, c, 2:4] * delay + facing * 880
        a = b.copy()
        a[:, j] = flank.reposition(b[:, j], where, flank.unit(aim - where))
        vel = a[-1, j, 2:4]
        if (vel * across).sum() * side > -1750:
            return
        if not openings.legal(
            a / np.r_[np.full(16, 1000.0), np.ones(13)], puck / 1000, d["roles"][i] > 0
        ):
            return
        before = a[-LOOK - 3 :]
        distance = np.linalg.norm(before[:, j, [7, 9]] - puck[-LOOK - 3 :, [0, 2]], axis=1)
        apart = before[:, j, :2] - before[:, c, :2]
        if distance.min() < 910 or distance[-1] > 5300 or (side * (apart @ across) < 2000).any():
            return
        records.append(a)
    return records


def make(sources, seed, count, held=True):
    rng = np.random.default_rng(seed)
    rows = []
    cases = [
        (i, j) for i, d in enumerate(sources) for j, g in enumerate(d["game"]) if (g % 7 == 0) == held
    ]
    seen = {}
    for idx in rng.permutation(len(cases)):
        i, j = cases[idx]
        d = sources[i]
        g, t = int(d["game"][j]), int(d["tick"][j])
        if g not in pool.GROUPS["learn"]:
            raise ValueError("Practice only")
        past = seen.setdefault(g, [])
        if any(abs(t - u) < 55 for u in past):
            continue
        for _ in range(5):
            pair = change(
                d, j, rng.uniform(-1550, 2400), rng.uniform(2940, 4670), rng.uniform(0.22, 0.55)
            )
            if pair is None:
                continue
            rows.append((i, j, pair))
            past.append(t)
            break
        if len(rows) >= count:
            break
    if not rows:
        raise ValueError("No eligible practice")
    for k in (0, 1):
        q = {name: np.stack([sources[i][name][j] for i, j, _ in rows]) for name in sources[0]}
        q["people"] = np.stack([pair[k] for _, _, pair in rows])
        q["kind"] = np.full(len(rows), "constructed left" if not k else "constructed right")
        yield q


def sensors(op):
    """Paired short histories. No actual hockey strength is measured in this diagnostic."""
    slot = op.focus
    z = []
    for k, i in enumerate(range(-LOOK, 0)):
        r = skater.view(
            op.b[i], op.b[i - skater.LAG], op.f[i, 4:10], op.roles, slot, np.zeros(8), k, 180
        )
        z.append([r[name] for name in skater.FIELDS[:152]])
    return np.asarray(z, "f")


def verify(left, right):
    for k in left:
        if k not in ("people", "kind") and not np.array_equal(left[k], right[k]):
            raise ValueError("Different initial conditions")
    c = left["focus"]
    i = np.arange(len(c))
    z = left["people"].copy()
    z[i, :, 5 - c] = right["people"][i, :, 5 - c]
    if (
        not np.array_equal(z, right["people"])
        or set(left["kind"]) != {"constructed left"}
        or set(right["kind"]) != {"constructed right"}
    ):
        raise ValueError("Keep the carrier and both goalie positions")
    for i in range(len(c)):
        x, y = [sensors(openings.built(q, i)) for q in (left, right)]
        fixed = np.r_[0:41, 43:80, 92:152]
        if not np.allclose(x[:, fixed], y[:, fixed], rtol=0, atol=0.00001):
            raise ValueError("Unmatched views")
        if x[-1, 80] > -1.0 or y[-1, 80] < 1.0:
            raise ValueError("Unclear pressure side")


def build(a):
    pair = list(make([pool.load(p, "learn") for p in a.source], a.seed, a.count, not a.train))
    verify(*pair)
    a.dest.mkdir(parents=True)
    for name, d in zip(("left", "right"), pair):
        with (a.dest / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, **d)
    print("Pairs", len(d["game"]), "games", np.unique(d["game"]))


def decisions(team, name, q, seed):
    player = team.new(name, seed)
    player.reset()
    u = []
    o = np.zeros((4, 152), "f")
    for z in q:
        o[0] = z
        u.append(player.step(o, scrimmage.ROLES)[0, :8].copy())
    return np.stack(u)


@torch.inference_mode()
def probe(a):
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    d = [pool.load(a.source / (f + ".npz"), "learn") for f in ("left", "right")]
    verify(*d)
    x = np.stack([[sensors(openings.built(q, i)) for q in d] for i in range(len(d[0]["game"]))])
    ctrl = []
    for model in a.models:
        actions = np.stack(
            [[decisions(team, str(model), view, 640080 + i) for view in v] for i, v in enumerate(x)]
        )
        diff = actions[:, 0] - actions[:, 1]
        away = diff[:, :, 0].mean(1)
        horizontal = diff[:, -1, 7]
        print(
            model.name,
            len(x),
            int((diff[:, :, 0] != 0).any(1).sum()),
            int((away > 0).sum()),
            int((away < 0).sum()),
            round(float(away.mean()), 4),
            round(float(horizontal.mean()), 3),
            round(float(abs(horizontal).mean()), 3),
            flush=True,
        )
        ctrl.append(actions)
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            commands=np.stack(ctrl),
            signals=x,
            models=[run.digest(p) for p in a.models],
            game=d[0]["game"],
            tick=d[0]["tick"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    b = modes.add_parser("build")
    b.add_argument("dest", type=Path)
    b.add_argument("source", nargs="+", type=Path)
    b.add_argument("--train", action="store_true")
    b.add_argument("--seed", type=int, default=119234)
    b.add_argument("--count", type=int, default=112)
    b.set_defaults(fn=build)
    u = modes.add_parser("probe")
    for name in ("brain", "wrist", "source", "out"):
        u.add_argument(name, type=Path)
    u.add_argument("models", type=Path, nargs="+")
    u.set_defaults(fn=probe)
    a = p.parse_args()
    a.fn(a)
