"""Test the effect of a calibrated change of direction on the long challenge."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import (
    arcplay,
    curve,
    denial as d,
    motion,
    rake,
    rating,
    repoke,
    run,
    smoothcheck,
    swing,
    takeback,
)

METHOD = "curve-reach-1"


def get(path, curved, preview=False):
    y, info = rating.practice(
        path,
        repoke.FIELDS,
        arcplay.ACTIONS if curved else d.ACTIONS,
        total=d.TOTAL,
        expected=(d.N + 1, len(repoke.FIELDS)),
        preview=preview,
        extra=("step", "choices", "side", "translated"),
        horizon=repoke.HORIZON,
    )
    if (
        len(info["models"]) != (8 if curved else 7)
        or info["models"][-1] != "defender"
        or y["x"].shape[1:] != (159,)
        or y["choices"].shape[1:] != (d.N, 50)
    ):
        raise ValueError("Wrong control source")
    fit, check = d.partitions(y["route"])
    valid = d.repeat_long(y["scores"], y["drift"])
    keep = fit if preview else (fit | check)
    info.update(
        fit=int((valid & fit).sum()),
        check=0 if preview else int((valid & check).sum()),
        unstable=int((~valid & keep).sum()),
    )
    return {k: v[valid & keep] for k, v in y.items()}, info


def paired(a, b):
    """Require matching players and a stable ordinary result across sources."""
    ids = [q["route"][:, -1] for q in (a, b)]
    _, i, j = np.intersect1d(*ids, return_indices=True)
    if not all(np.array_equal(a[k][i], b[k][j]) for k in ("route", "side", "translated")):
        raise ValueError("Mixed positions")
    use = d.partitions(a["route"][i])[0]
    i, j = i[use], j[use]
    baseline = a["scores"][i].copy()
    baseline[:, -1] = b["scores"][j, 0]
    same = (
        (a["step"][i] == b["step"][j])
        & (abs(a["x"][i] - b["x"][j]).max(1) <= 0.01)
        & d.repeat_long(baseline, np.zeros(len(i)))
    )

    def outcomes(z, idx):
        x = z["scores"][idx, 1:-1].reshape(-1, len(repoke.FIELDS))
        enabled = z["changes"][idx, 1:-1].reshape(-1) > 0

        def stats(y):
            row = smoothcheck.totals(y)
            for k in ("laterOwn", "laterThem", "laterRisk", "laterMoving"):
                row[k] = int(y[:, repoke.FIELDS.index(k)].sum()) * 0.01
            for k in ("recovered", "comeback"):
                row[k] = int(y[:, repoke.FIELDS.index(k)].sum())
            return row

        return dict(active=stats(x[enabled]), all=stats(x), control=stats(z["scores"][idx, 0]))

    return dict(
        overlap=len(i),
        aligned=int(same.sum()),
        previous=outcomes(a, i[same]),
        curve=outcomes(b, j[same]),
    )


def passes(signal, scores):
    ordinary = signal["previous"]["active"]
    new = signal["curve"]["active"]
    if not min(ordinary["n"], new["n"]) or new["sharpPerTry"] >= ordinary["sharpPerTry"]:
        return False
    for key in ("first", "second"):
        arm = scores[key]
        if not d.long_passed(arm) or arm["after"]["moving"] < arm["before"]["moving"]:
            return False
    return True


def train(args):
    a, previous = get(args.before, False, args.preview)
    b, practice = get(args.source, True, args.preview)
    if (
        previous["models"][:-1] != practice["models"][:-2]
        or previous["seed"] != practice["seed"]
        or run.digest(args.curve) != practice["models"][-2]
    ):
        raise ValueError("Different pursuit or match")
    signal = paired(a, b)
    if signal["aligned"] < 1:
        raise ValueError("No aligned starts")
    print("matched", signal["aligned"], flush=True)
    for key in ("previous", "curve"):
        r = signal[key]["active"]
        print(
            key,
            r["n"],
            r["sharpPerTry"],
            r["jerk"],
            r["bladeTravel"],
            r["deniedFull"],
            r["clean"],
            r["against"],
            flush=True,
        )
    with np.load(args.curve, allow_pickle=False) as f:
        net = json.loads(f["curvecfg"].tobytes())
        curve.read(f, net)
        extra = {"deny." + k: f[k] for k in f if k.startswith("curve.")}
    fit, check = d.partitions(b["route"])
    if args.preview:
        check = fit
    if not check.any() or len(np.unique(b["route"][fit, 0])) < 5:
        raise ValueError("Insufficient games")

    def t(z):
        return torch.as_tensor(z, device=args.device)

    y = swing.targets(b["scores"], d.finish)
    lesson = rating.Lesson(t(b["x"]), t(b["choices"]), t(y), t(b["route"][:, 0]), t(fit), 311705)
    steps, count = (40, 2) if args.preview else (490, 7)
    lesson.fit(count, steps)
    selected = rating.choices(lesson.rate(), 0.04, 0.35)[0].cpu().numpy()
    scores = takeback.compare(b, selected, check)
    # The late study has its own published criteria.
    scores["passed"] = passes(signal, scores)
    info = {}
    for name, mask in (("natural", b["translated"] == 0), ("translated", b["translated"] != 0)):
        r = takeback.compare(b, selected, check & mask)
        info[name] = {k: r[k] for k in ("first", "second")}
    cfg = dict(
        method=METHOD,
        actions=arcplay.ACTIONS,
        count=count,
        steps=steps,
        seed=311705,
        threshold=0.04,
        penalty=0.35,
        duration=rake.Follow.length,
        horizon=repoke.HORIZON,
        config=lesson.config,
        practice=practice,
        curve=net,
        comparison=signal,
        criteria=scores,
        passed=scores["passed"] and not args.preview,
    )
    with args.report.open("x") as f:
        json.dump(dict(cfg=cfg, other=previous, subsets=info), f, allow_nan=False, indent=2)
    for k in ("first", "second"):
        z = scores[k]
        print(
            k, z["n"], z["active"], z["margin"], z["before"]["moving"], z["after"]["moving"], flush=True
        )
    if cfg["passed"]:
        with args.out.open("xb") as f:
            np.savez_compressed(
                f,
                **lesson.pack("deny"),
                **extra,
                denycfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            )
    print("passed", cfg["passed"], flush=True)


def read(f, cfg):
    if (
        cfg["method"] != METHOD
        or not cfg["passed"]
        or cfg["practice"]["partial"]
        or cfg["practice"]["attempts"] != d.TOTAL
        or cfg["duration"] != rake.Follow.length
        or cfg["horizon"] != repoke.HORIZON
        or tuple(cfg["actions"]) != arcplay.ACTIONS
        or not passes(cfg["comparison"], cfg["criteria"])
    ):
        raise ValueError("Need a passing four-second wrist")
    forecast = motion.read(f, cfg["response"])
    step = curve.read({k[5:]: f[k] for k in f if k.startswith("deny.curve.")}, cfg["curve"])
    choose = rating.unpack(f, "deny", cfg)

    def move(state, keys):
        idx, value = choose(state[None], keys[None])
        return int(idx.item()), float(value.item())

    return (forecast, step), move, arcplay.Sweep


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("before", "source", "curve", "report", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", default="cpu")
    train(p.parse_args())
