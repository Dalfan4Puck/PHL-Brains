"""Fit the choice of two possession readers by resampling complete practice games."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import arbitrate, continuation, rating, run, twoway

PREFIX = "trust"
VERSION = "opinion-1"
FIELDS = arbitrate.FIELDS


def keys(x):
    """The two answers now, the two answers three decisions earlier and the change."""
    if x.ndim != 2 or x.shape[1] != arbitrate.SIZE:
        raise ValueError("Need both reads and their history")
    now = x[:, :6].reshape(-1, 2, 3)
    past = x[:, 6:12].reshape(-1, 2, 3)
    tag = np.broadcast_to(np.eye(2, dtype="f"), (*now.shape[:2], 2))
    return np.concatenate([tag, now, past, now - past], axis=2)


def stable(y, drift):
    if y.ndim != 3 or y.shape[1:] != (3, len(FIELDS)):
        raise ValueError("Need two ordinary continuations and one alternative")
    discrepancy = abs(y[:, 0] - y[:, 2])
    return (
        (drift <= 0.20)
        & (discrepancy[:, [FIELDS.index("own"), FIELDS.index("them")]].max(1) <= 0.08)
        & (discrepancy[:, FIELDS.index("goal")] == 0)
        & (np.ptp(y[:, :, FIELDS.index("owner")], axis=1) == 0)
    )


def values(y):
    z = {name: y[..., i] for i, name in enumerate(FIELDS)}
    seconds = z["clock"] * 0.01
    own, them = z["own"] * seconds, z["them"] * seconds
    margin = own - them
    moving = z["moving"] * seconds
    danger = z["breakaway"] * seconds
    score = (
        margin
        + 0.25 * moving
        + 0.10 * z["exit"] * seconds
        + 0.22 * z["clean"]
        + 0.12 * z["lateClear"]
        + 0.04 * z["direct"]
        - 0.35 * danger
        - 0.20 * z["crowded"] * seconds
        - 0.04 * z["reversals"]
        + 1.8 * z["goal"]
    )
    return np.stack((score, margin, own, them, moving, danger, z["direct"], z["clean"]), axis=-1)


def targets(y):
    v = values(y)
    delta = v[:, 1] - (v[:, 0] + v[:, 2]) * 0.5
    return np.stack((np.zeros_like(delta), delta), axis=1)


def report(y, pick, subset):
    y, pick = y[subset], pick[subset]

    def summarize(rows):
        play = values(rows).sum(0, dtype=float)
        names = "value margin own them moving danger direct clean".split()
        result = {k: round(float(x), 6) for k, x in zip(names, play, strict=True)}
        for name in ("held", "lateClear", "reversals", "emergency", "chips"):
            result[name] = int(rows[:, FIELDS.index(name)].sum())
        goal = rows[:, FIELDS.index("goal")]
        result.update(scored=int((goal > 0).sum()), allowed=int((goal < 0).sum()))
        return result

    return dict(
        n=int(len(pick)),
        changed=int(pick.sum()),
        original=summarize(y[:, 0]),
        repeat=summarize(y[:, 2]),
        always=summarize(y[:, 1]),
        chosen=summarize(y[np.arange(len(y)), pick]),
    )


def passes(r):
    a, b, always, ours = (r[k] for k in ("original", "repeat", "always", "chosen"))
    return (
        r["n"] >= 100
        and r["changed"] >= 20
        and ours["margin"] > max(a["margin"], b["margin"], always["margin"])
        and ours["value"] > (a["value"] + b["value"]) / 2
        and ours["allowed"] <= min(a["allowed"], b["allowed"])
    )


def immediate_passes(result):
    ref, pick = result["original"], result["chosen"]
    return (
        passes(result)
        and pick["clean"] >= ref["clean"]
        and pick["danger"] <= ref["danger"]
        and pick["reversals"] - ref["reversals"] <= result["changed"] * 0.1
    )


def train(a):
    raw, info = rating.practice(
        a.trials,
        FIELDS,
        arbitrate.ACTIONS,
        total=continuation.TOTAL,
        expected=(3, len(FIELDS)),
        preview=a.preview,
        extra=("feet", "hands", "side", "chase"),
        horizon=arbitrate.HORIZON,
    )
    version = info["models"][-2]
    if version not in (VERSION, arbitrate.INSTANT):
        raise ValueError("Unrecognized experiment")
    route = raw["route"]
    role = np.random.default_rng(info["seed"] + 11).integers(2, size=continuation.TOTAL)[route[:, -1]]
    if not np.array_equal(role, (route[:, 2] // 5) ^ raw["side"]):
        raise ValueError("Wrong initial role")
    good = stable(raw["scores"], raw["drift"])
    allowed = (route[:, 0] % 7 != 0) if a.preview else np.ones(len(route), dtype=bool)
    if version == arbitrate.INSTANT:
        if not (raw["changes"][:, 1] == 1).all():
            raise ValueError("Must change the reading for exactly one decision")
        good &= raw["drift"] <= 0.01
    good &= allowed
    x, y = raw["x"][good], raw["scores"][good]
    games = route[good, 0]
    held = games % 7 == 0
    if (not a.preview and not held.any()) or len(np.unique(games[~held])) < 5:
        raise ValueError("Insufficient practice games")

    def data(z):
        return torch.as_tensor(z, device=a.device)

    model = rating.Lesson(data(x), data(keys(x)), data(targets(y)), data(games), data(~held), a.seed)
    model.fit(a.count, a.steps)
    pick = rating.choices(model.rate(), a.threshold, a.penalty)[0].cpu().numpy()
    chase = raw["chase"][good] > 0
    feet = raw["feet"][good] > 0
    hands = raw["hands"][good] > 0
    info.update(
        noisy=int((~good & allowed).sum()),
        fit=int((~held).sum()),
        held=int(held.sum()),
        feet=int(feet.sum()),
        hands=int(hands.sum()),
        responsive=int((feet | hands).sum()),
    )
    subsets = dict(
        all=held,
        pursuit=held & chase,
        ordinary=held & ~chase,
        defender=held & (role[good] == 1),
        carrier=held & (role[good] == 0),
    )
    if version == arbitrate.INSTANT:
        owner = y[:, 0, FIELDS.index("owner")]
        subsets.update(ours=held & (owner > 0), loose=held & (owner == 0), theirs=held & (owner < 0))
    if a.preview:
        subsets = dict(fit=~held)
    results = {label: report(y, pick, subset) for label, subset in subsets.items()}
    check = immediate_passes if version == arbitrate.INSTANT else passes
    ok = not a.preview and check(results["all"])
    meta = dict(
        version=version,
        config=model.config,
        count=a.count,
        steps=a.steps,
        fit_seed=a.seed,
        threshold=a.threshold,
        penalty=a.penalty,
        info=info,
        try_in_practice=ok and not a.preview,
    )
    with a.report.open("x") as f:
        json.dump(dict(meta=meta, results=results), f, allow_nan=False, indent=2)
    print(info, flush=True)
    print(meta["try_in_practice"], results["fit" if a.preview else "all"], flush=True)
    if meta["try_in_practice"]:
        with a.player.open("xb") as f:
            np.savez_compressed(
                f, meta=np.frombuffer(json.dumps(meta).encode(), "u1"), **model.pack(PREFIX)
            )


def read(f, cfg):
    expected = dict(inputs=arbitrate.SIZE, options=11, outputs=8)
    if (
        cfg["version"] not in (VERSION, arbitrate.INSTANT)
        or (
            cfg["version"] == arbitrate.INSTANT
            and cfg["info"].get("models", ["", ""])[-2] != arbitrate.INSTANT
        )
        or cfg["config"] != expected
        or not cfg["try_in_practice"]
        or cfg["info"]["partial"]
        or not 1 <= cfg["count"] <= 16
    ):
        raise ValueError("Unqualified selector")
    choose = rating.unpack(f, PREFIX, cfg)

    def pick(x):
        idx, _ = choose(x[None], keys(x[None]))
        return int(idx.item())

    pick.instant = cfg["version"] == arbitrate.INSTANT
    return pick


def equip(a):
    meta, data = twoway.read(a.reader, "settings")
    cfg, weights = twoway.read(a.player, "meta")
    if (
        cfg["info"]["models"][2:4] != [meta["assembled"]["base"], run.digest(a.reader)]
        or "trust" in meta
        or not all(k.startswith(PREFIX + ".") for k in weights)
        or set(data) & set(weights)
    ):
        raise ValueError("Wrong reader or player")
    meta["trust"] = dict(cfg, model=run.digest(a.player))
    data.update(weights)
    read(data, cfg)
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"), **data
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("train")
    for k in ("trials", "player", "report"):
        t.add_argument(k, type=Path)
    for name, n in (("count", 7), ("steps", 350), ("seed", 833471)):
        t.add_argument("--" + name, type=int, default=n)
    t.add_argument("--threshold", type=float, default=0.012)
    t.add_argument("--penalty", type=float, default=0.48)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--preview", action="store_true")
    t.set_defaults(job=train)
    e = sub.add_parser("equip")
    for k in ("reader", "player", "out"):
        e.add_argument(k, type=Path)
    e.set_defaults(job=equip)
    args = p.parse_args()
    args.job(args)
