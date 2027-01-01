"""Does a different stride break a carry we could have kept? Refit from paired interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import avoid, escape, rating, recount, run, stride, turns

COUNT = 9
STEPS = 545
SEED = 913656
COST = 0.055
PENALTY = 0.52
COL = turns.FIELDS.index
REPLIES = ("original", "pursuit")


def samples(path):
    rows, info = rating.practice(
        path,
        turns.FIELDS,
        escape.ACTIONS,
        total=2100,
        expected=(turns.N + 1, 2, len(turns.FIELDS)),
        horizon=escape.HORIZON,
    )
    if info["models"][:4] != [run.NIGHT3, run.SIX, recount.SWITCH, recount.ANGLECUT]:
        raise ValueError("Wrong practice or players")
    y = rows["scores"]
    good = (rows["drift"] <= 0.20) & (abs(y[:, 0, :, 7:9] - y[:, -1, :, 7:9]).max((1, 2)) <= 0.08)
    good &= (y[:, 0, :, COL("goal")] == y[:, -1, :, COL("goal")]).all(1)
    data = {k: v[good] for k, v in rows.items()}
    games = data["route"][:, 0]
    info.update(
        fit=int((games % 7 != 0).sum()), held=int((games % 7 == 0).sum()), excluded=int((~good).sum())
    )
    if not info["fit"] or not info["held"]:
        raise ValueError("Incomplete split")
    return data, games, info


def reward(y, changes, protect):
    q = avoid.targets(y)
    if protect:
        v = y[..., COL("kept")]
        # Compare independently with each ordinary repeat. Losing a continuing
        # hold is costly even if the player gets it back a short time later.
        diff = v[:, :-1, None] - v[:, None, [0, -1]]
        net = np.where(diff < 0, diff * 2, diff).mean(2)
        q[:, :, :, 0] += 0.46 * net
    # If an alternative never changed a request, give no label for any
    # incidental change of the physics. Retain the raw outcome at evaluation.
    q = np.where(changes[:, :-1, :, None] > 0, q, 0)
    result = q.mean(2)
    result[:, :, 0] = 0.75 * result[:, :, 0] + 0.25 * q[:, :, :, 0].min(2)
    return result.astype("f")


def stats(y):
    d = {name: y[..., i].astype("f8") for i, name in enumerate(turns.FIELDS)}
    out = {k: int(d[k].sum()) for k in ("kept", "taken", "lost", "held", "escape", "shot", "keyChanges")}
    for name in ("own", "them", "skating", "moving", "pressureMoves", "pushed", "wall", "stalled"):
        out[name] = int(np.rint((d[name] * d["duration"]).sum()))
    out.update(
        gf=int((d["goal"] > 0).sum()),
        ga=int((d["goal"] < 0).sum()),
        margin=out["own"] - out["them"],
        metres=round(float(d["progress"].sum()), 3),
    )
    return out


def report(y, changes, action, games):
    out = {}
    for j, role in enumerate(REPLIES):
        base, repeat = y[:, 0, j], y[:, -1, j]
        picked = y[np.arange(len(y)), action, j]
        changed = changes[np.arange(len(y)), action, j] > 0
        holds = picked[:, COL("kept")] - base[:, COL("kept")]
        own = (picked[:, 7] - picked[:, 8]) * picked[:, COL("duration")]
        ref = (base[:, 7] - base[:, 8]) * base[:, COL("duration")]
        # Paired diagnostic on the small number of training games withheld.
        u = np.unique(games)
        groups = np.asarray([games == t for t in u], dtype="f8")
        weights = np.random.default_rng(9181).multinomial(
            len(u), np.full(len(u), 1 / len(u)), size=10000
        )
        delta = (
            weights @ (groups @ np.column_stack([holds, own - ref])) / (weights @ groups.sum(1))[:, None]
        )
        lo, hi = np.percentile(delta, [2.5, 97.5], axis=0)
        out[role] = dict(
            n=len(y),
            changed=int(changed.sum()),
            before=stats(base),
            after=stats(picked),
            repeat=stats(repeat),
            choices=np.bincount(action, minlength=turns.N).tolist(),
            gained=int((holds > 0).sum()),
            lost=int((holds < 0).sum()),
            games=len(u),
            keptInterval=[float(lo[0]), float(hi[0])],
            ticksInterval=[float(lo[1]), float(hi[1])],
        )
    return out


def qualify(report, control):
    for kind in REPLIES:
        d = report[kind]
        after = d["after"]
        if d["changed"] < 10:
            return False
        for label in ("before", "repeat"):
            base = d[label]
            if (
                after["margin"] <= base["margin"]
                or after["skating"] < base["skating"]
                or after["taken"] > base["taken"]
                or after["gf"] - after["ga"] < base["gf"] - base["ga"]
                or after["kept"] < base["kept"]
                or kind == "pursuit"
                and after["kept"] == base["kept"]
            ):
                return False
    return report["pursuit"]["after"]["kept"] > control["pursuit"]["after"]["kept"]


def train(a):
    torch.set_num_threads(1)
    data, games, meta = samples(a.source)
    use = games % 7 == 0
    skate = stride.read(a.stride, a.device)

    def t(x):
        return torch.as_tensor(x, device=a.device)

    with torch.no_grad():
        x, key = avoid.project(t(data["x"]), skate)
    y, c = data["scores"], data["changes"]
    reports = {}
    for name in ("paired", "retain"):
        labels = reward(y, c, name == "retain")
        lesson = rating.Lesson(x, key, t(labels), t(games), t(~use), SEED)
        lesson.fit(COUNT, STEPS)
        choices, _ = rating.choices(lesson.rate(), COST, PENALTY)
        reports[name] = report(y[use], c[use], choices.cpu().numpy()[use], games[use])
        for key_name, row in reports[name].items():
            print(
                name,
                key_name,
                row["n"],
                row["changed"],
                [
                    row["after"][f] - row["before"][f]
                    for f in ("kept", "margin", "skating", "taken", "escape", "gf", "ga")
                ],
                flush=True,
            )
    passed = qualify(reports["retain"], reports["paired"])
    cfg = dict(
        config=lesson.config,
        count=COUNT,
        steps=STEPS,
        lesson=meta,
        seed=SEED,
        threshold=COST,
        penalty=PENALTY,
        qualified=["retain"] if passed else [],
        selected="retain" if passed else None,
        stride=run.digest(a.stride),
        horizon=escape.HORIZON,
        action=escape.ACTIONS.tolist(),
        frames=escape.LENGTH,
    )
    if passed:
        stored = lesson.pack("avoid")
        with np.load(a.stride, allow_pickle=False) as f:
            stored.update({"avoid.stride." + k: f[k] for k in f})
        stored["avoidcfg"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
        with a.dest.open("xb") as f:
            np.savez_compressed(f, **stored)
    print("Eligible", passed, flush=True)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(config=cfg, outcomes=reports), f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "stride", "dest", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cpu")
    train(p.parse_args())
