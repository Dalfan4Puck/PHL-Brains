"""Choose between releasing now and waiting, or between ways to stop a release."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from . import breakin, pool, rating, run, shooter, timed, timing

NAMES = timed.FIELDS
TOTAL = 2400


def stable(scores, drift):
    change = abs(scores[:, 0] - scores[:, -1])
    essential = "goal targets otherTargets attempts otherShots direct clean lost".split()
    clock = change[:, [NAMES.index(k) for k in ("own", "them")]]
    return (
        (drift <= 0.2)
        & (clock.max(1) <= 0.08)
        & (change[:, [NAMES.index(k) for k in essential]].max(1) == 0)
    )


def returns(y):
    d = {k: y[..., i] for i, k in enumerate(NAMES)}
    net = 0.01 * d["clock"] * (d["own"] - d["them"])
    toward = d["progress"].clip(-4, 4) * 0.025
    shot = d["targets"] - d["otherTargets"]
    score = (
        net * 0.62
        + 0.16 * (d["lastOwn"] - d["lastThem"])
        + 0.18 * d["moving"]
        + toward
        + 0.23 * (d["clean"] - d["lost"])
        + 0.08 * (d["direct"] - d["rivalCheck"])
        + 0.26 * d["lateClear"]
        + 0.19 * d["emergency"]
        - 0.31 * d["breakaway"]
        + 1.17 * shot
        + 0.16 * d["placed"]
        + 0.07 * d["hard"]
        + 0.05 * d["long"]
        - 0.09 * d["turnedAway"]
        + 2.9 * d["goal"]
        - 0.047 * d["flicks"]
        - 0.21 * d["crowded"]
    )
    return np.stack(
        [
            score,
            net,
            d["goal"],
            shot,
            d["targets"],
            d["otherTargets"],
            d["direct"],
            d["clean"],
            d["lost"],
            d["rivalCheck"],
            d["lateClear"],
            d["moving"],
            d["lastOwn"],
            d["lastThem"],
            d["placed"],
            d["hard"],
            d["turnedAway"],
            d["flicks"] * 0.25,
        ],
        -1,
    )


def targets(y):
    values = returns(y)
    grade = values[:, :-1].copy()
    grade[:, 0] = 0.5 * (values[:, 0] + values[:, -1])
    return grade - grade[:, :1]


def counts(rows):
    out = {}
    seconds = "own them moving exit breakaway turn shotDanger wall crowded".split()
    for i, k in enumerate(NAMES):
        v = rows[:, i]
        if k in seconds:
            v = v * rows[:, NAMES.index("clock")] * 0.01
        out[k] = round(float(v.sum(dtype="f8")), 6)
    out["gf"] = int((rows[:, NAMES.index("goal")] > 0).sum())
    out["ga"] = int((rows[:, NAMES.index("goal")] < 0).sum())
    out["margin"] = round(out["own"] - out["them"], 6)
    out["reward"] = round(float(returns(rows)[:, 0].sum(dtype="f8")), 6)
    return out


def results(y, picked):
    if picked.shape != (len(y),) or np.any(picked < 0) or np.any(picked >= y.shape[1] - 1):
        raise ValueError("Invalid decision")
    ids = np.arange(len(picked))
    before = y[:, 0]
    chosen = y[ids, picked]
    changed = np.any(abs(chosen - before) > 1e-6, axis=1)
    return dict(
        n=len(y),
        changed=int(changed.sum()),
        used=int((picked > 0).sum()),
        choices=np.bincount(picked, minlength=y.shape[1] - 1).tolist(),
        before=counts(before),
        repeat=counts(y[:, -1]),
        after=counts(chosen),
    )


def passes(result, defending):
    out = result["after"]
    if result["n"] < 60 or result["changed"] < 10:
        return False
    for ref in result["before"], result["repeat"]:
        if out["ga"] > ref["ga"] or out["gf"] < ref["gf"] or out["reward"] <= ref["reward"]:
            return False
        if out["flicks"] > ref["flicks"] + 0.10 * result["changed"]:
            return False
        if defending:
            if (
                out["otherTargets"] > ref["otherTargets"]
                or out["margin"] <= ref["margin"]
                or out["clean"] < ref["clean"]
            ):
                return False
        elif out["targets"] <= ref["targets"] or out["moving"] < 0.90 * ref["moving"]:
            return False
    return True


def opening_mask(starts, route, info):
    """Verify the opening identity and apply the crease filter before splitting the data."""
    models = info["models"]
    if len(models) not in (5, 6) or run.digest(starts) != models[2]:
        raise ValueError("Need the source file used by the simulator")
    q = pool.load(starts, "learn")
    n = len(q["game"])
    if n != TOTAL or route.ndim != 2 or route.shape[1] != 5 or route.dtype.kind not in "iu":
        raise ValueError("Unexpected practice population")
    row = route[:, -1]
    if (row < 0).any() or (row >= n).any():
        raise ValueError("Unknown practice opening")
    seats = np.random.default_rng(info["seed"] + 21).integers(len(models) - 4, size=n)
    for i, column in enumerate((q["game"], q["tick"], q["focus"], seats)):
        if not np.array_equal(route[:, i], column[row]):
            raise ValueError("Practice metadata does not match the opening")
    ok = breakin.available(q)
    info.update(
        excludedSource=int((~ok).sum()),
        excludedUsed=int((~ok[row]).sum()),
        inPosition=int(ok.sum()),
        inPositionHeld=int((ok & (q["game"] % 7 == 0)).sum()),
    )
    return ok[row]


def train(a):
    if a.dest.exists() or a.report.exists():
        raise FileExistsError("Need new names for the result and the network")
    keys = timing.actions(a.defend)
    d, info = rating.practice(
        a.source,
        NAMES,
        keys,
        total=TOTAL,
        expected=(len(keys) + 1, len(NAMES)),
        horizon=timing.HORIZON,
        preview=a.preview,
        extra=("tick",),
    )
    crease = opening_mask(a.starts, d["route"], info)
    valid = stable(d["scores"], d["drift"]) & crease
    game = d["route"][valid, 0]
    check = game % 7 == 0
    if np.sum(~check) < 10:
        raise ValueError("Insufficient practice")
    if a.preview:
        # Never use reserved episodes as progress reports while the lesson is running.
        # A training-only smoke test. Keep whole games together in both modes.
        check = game % 5 == 0
        keep = game % 7 != 0
        game = game[keep]
        check = check[keep]
        valid[valid.copy()] = keep
    if not check.any() or np.sum(~check) < 10:
        raise ValueError("No independent group")
    info.update(
        noise=int((~stable(d["scores"], d["drift"])).sum()),
        fit=int((~check).sum()),
        held=int(check.sum()),
    )
    y = d["scores"][valid]
    print(info, flush=True)

    def tensor(v):
        return torch.as_tensor(v, device=a.device)

    features = np.repeat(keys[None], len(y), axis=0)
    lesson = rating.Lesson(
        tensor(d["x"][valid]), tensor(features), tensor(targets(y)), tensor(game), tensor(~check), a.seed
    )
    lesson.fit(a.count, a.steps)
    pred, _ = rating.choices(lesson.rate(), a.threshold, a.penalty)
    picked = pred.cpu().numpy()
    report = results(y[check], picked[check])
    ok = not a.preview and passes(report, a.defend)
    summary = {}
    for i in np.unique(d["route"][valid, 3]):
        seat = check & (d["route"][valid, 3] == i)
        if np.any(seat):
            summary[str(i)] = results(y[seat], picked[seat])
    meta = dict(
        practice=info,
        algorithm="contest-time-1",
        count=a.count,
        steps=a.steps,
        seed=a.seed,
        config=lesson.config,
        threshold=a.threshold,
        penalty=a.penalty,
        defending=a.defend,
        engine=shooter.manifest(),
        actions=keys.tolist(),
        horizon=timing.HORIZON,
    )
    payload = dict(qualified=ok, held=report, byOpponent=summary, settings=meta)
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, indent=2, allow_nan=False)
    print("changed", report["changed"], "qualified", ok)
    for title in ("before", "repeat", "after"):
        print(title, *[report[title][k] for k in "targets otherTargets clean margin gf ga".split()])
    if ok:
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f,
                tempoMeta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"),
                **lesson.pack("tempo"),
            )


def read(f, cfg):
    defend = cfg["defending"]
    keys = timing.actions(defend)
    if (
        cfg["algorithm"] != "contest-time-1"
        or cfg["engine"] != shooter.manifest()
        or not np.array_equal(keys, cfg["actions"])
        or cfg["horizon"] != timing.HORIZON
    ):
        raise ValueError("Different timing choices")
    rank = rating.unpack(f, "tempo", cfg)

    def pick(x):
        idx, v = rank(x[None], keys[None])
        return (timing.CHECKS[int(idx[0])] if defend else int(idx[0])), float(v[0])

    return defend, pick


def equip(a):
    with np.load(a.parent, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data.pop("settings").tobytes())
    with np.load(a.model, allow_pickle=False) as f:
        weights = dict(f)
    meta = json.loads(weights.pop("tempoMeta").tobytes())
    if (
        cfg["format"] != "duel-press-1"
        or "tempo" in cfg
        or "exit" in cfg
        or "release" in cfg
        or run.digest(a.parent) != meta["practice"]["models"][3]
        or set(data) & set(weights)
        or not all(k.startswith("tempo.") for k in weights)
    ):
        raise ValueError("Need the original player and trained timing network")
    defend, _ = read(weights, meta)
    if not defend:
        cfg["release"] = dict(model=shooter.manifest(), parent=run.digest(a.parent))
    cfg["tempo"] = dict(model=meta, source=run.digest(a.model))
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **data, **weights
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_subparsers(required=True)
    u = q.add_parser("train")
    for n in ("source", "dest", "report"):
        u.add_argument(n, type=Path)
    u.add_argument("--starts", type=Path, required=True)
    u.add_argument("--defend", action="store_true")
    u.add_argument("--preview", action="store_true")
    for n, v in [("count", 6), ("steps", 310), ("seed", 904499)]:
        u.add_argument("--" + n, type=int, default=v)
    u.add_argument("--threshold", type=float, default=0.023)
    u.add_argument("--penalty", type=float, default=0.77)
    u.add_argument("--device", default="cpu")
    u.set_defaults(fn=train)
    e = q.add_parser("equip")
    for n in ("parent", "model", "dest"):
        e.add_argument(n, type=Path)
    e.set_defaults(fn=equip)
    args = p.parse_args()
    args.fn(args)
