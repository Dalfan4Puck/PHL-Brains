"""Value a win differently from a loose clear, and learn which stroke to attempt."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch

from . import arcgrade, arcplay, curve, denial as d, rake, rating, repoke, run, swing

METHOD = "two-strokes-1"
ACTIONS = d.ACTIONS + arcplay.ACTIONS[1:]
STEPS = 570
VOTES = 8
SEED = 80973
LEVEL = 0.065
SPREAD = 0.65
N = d.N


def tag(actions, curved):
    """Only a style indicator. No trace of where the opening was recorded."""
    style = np.zeros((*actions.shape[:-1], 1), "f")
    if curved:
        style[..., 1:, 0] = 1
    return np.concatenate([actions, style], -1)


def menu(actions):
    return np.concatenate([tag(actions, False), tag(actions, True)[..., 1:, :]], -2)


def worth(y):
    """Training-only context from the last tick before the intervention."""
    q = {k: y[..., j] for j, k in enumerate(repoke.FIELDS)}
    t = q["clock"] * 0.01
    urgent = q["nearRisk"]
    if not np.isin(urgent, (0, 1)).all():
        raise ValueError("Unexpected pre-check risk")
    own = q["own"] * t
    skating = q["moving"] * t
    other = q["them"] * t
    cost = (q["goal"] < 0).astype("f")
    safe = 1 - cost
    danger = (q["breakaway"] + 0.55 * q["shotDanger"]) * t
    take = 0.40 * q["recovered"] + 0.35 * q["clean"] + 0.18 * q["wonFull"]
    clear = q["deniedFull"] * (0.15 + 0.70 * urgent) + q["clearedFull"] * (0.10 + 0.44 * urgent)
    # A delayed win must be worth more than chasing an unclaimed puck.
    value = (
        (0.48 - 0.26 * urgent) * (own + 0.68 * skating)
        + 0.22 * q["laterOwn"] * 0.01
        - (0.18 + 0.24 * urgent) * other
        + safe * (take + clear)
        - (0.22 + 0.53 * urgent) * danger
        - 0.13 * q["laterRisk"] * 0.01
        - 0.32 * q["reversals"]
        - 0.018 * q["jerk"]
        - 4.5 * cost
    )
    extra = np.stack([own, other, q["clean"], q["reversals"], safe * clear, safe * take], -1)
    return np.concatenate([value[..., None], d.finish(y), extra], -1).astype("f")


def common(a, b):
    # Do not infer a four-way comparison on different starts or different labels.
    _, i, j = np.intersect1d(a["route"][:, -1], b["route"][:, -1], return_indices=True)
    if any(not np.array_equal(a[k][i], b[k][j]) for k in ("route", "side", "translated")):
        raise ValueError("Inconsistent common starts")
    compatible = (
        (a["step"][i] == b["step"][j])
        & (abs(a["x"][i] - b["x"][j]).max(1) <= 0.01)
        & (abs(a["choices"][i] - b["choices"][j]).max((1, 2)) <= 0.01)
    )
    risk = repoke.FIELDS.index("nearRisk")
    risk_a, risk_b = a["scores"][i, :, risk], b["scores"][j, :, risk]
    compatible &= a["route"][i, -1] != d.INSPECTED
    compatible &= np.ptp(np.column_stack([risk_a, risk_b]), axis=1) == 0
    for m in (0, -1):
        for n in (0, -1):
            pair = a["scores"][i].copy()
            pair[:, 0] = a["scores"][i, m]
            pair[:, -1] = b["scores"][j, n]
            compatible &= d.repeat_long(pair, np.zeros(len(i)))
    info = {}
    for name, mask in zip(["train", "check"], d.partitions(a["route"][i]), strict=True):
        info[name] = {"both": int(mask.sum()), "aligned": int((mask & compatible).sum())}
    return i[compatible], j[compatible], info


def prepare(tables):
    rows = []
    for curved, t in enumerate(tables):
        # Risk is a fact about the start. Omit a sample if replaying the
        # approach changed this fact between any branches.
        valid = d.partitions(t["route"])[0] & (
            np.ptp(t["scores"][..., repoke.FIELDS.index("nearRisk")], axis=1) == 0
        )
        ids = t["route"][valid]
        rows.append(
            (
                t["x"][valid],
                tag(t["choices"][valid], curved),
                swing.targets(t["scores"][valid], worth),
                ids[:, 0],
                ids[:, -1],
            )
        )
    x, u, y, games, cases = [np.concatenate(c) for c in zip(*rows, strict=True)]
    _, j, c = np.unique(cases, return_inverse=True, return_counts=True)
    return x, u, y, games, 1 / c[j].astype("f")


def compare(a, b, ia, ib, selected, mask):
    # Collapse only the selected action into column one for the established scorer.
    k = np.asarray(selected)
    if k.shape != (len(ia),) or len(ib) != len(ia) or not np.isin(k, np.arange(len(ACTIONS))).all():
        raise ValueError("Unknown combined choice")
    data = np.concatenate([a["scores"][ia, :N], b["scores"][ib, 1:N]], 1)
    edits = np.concatenate([a["changes"][ia, :N], b["changes"][ib, 1:N]], 1)
    rows = np.arange(len(k))
    chosen = data[rows, k]
    changes = edits[rows, k]
    out = {}
    for v, t, ix in (("straight", a, ia), ("curve", b, ib)):
        for side, at in (("first", 0), ("repeat", -1)):
            control = t["scores"][ix, at]
            trial = np.stack([control, chosen], axis=1)
            n = d.long_summary(
                trial, (k > 0).astype(int), np.column_stack([np.zeros_like(changes), changes]), mask
            )
            if n["n"]:
                n["decisions"] = np.bincount(k[mask], minlength=len(ACTIONS)).tolist()
            out[v + "_" + side] = n
    return out


def passes(report):
    if len(report) != 4:
        return False
    for v in report.values():
        if not d.long_passed(v):
            return False
        a, b = v["before"], v["after"]
        if (
            b["moving"] < a["moving"]
            or b["urgentStops"] < a["urgentStops"]
            or b["wonFull"] + b["clearedFull"] < a["wonFull"] + a["clearedFull"]
            or b["gf"] - b["ga"] < a["gf"] - a["ga"]
        ):
            return False
    return True


def learn(args):
    a, earlier = arcgrade.get(args.before, False, args.preview)
    b, later = arcgrade.get(args.source, True, args.preview)
    if (
        earlier["models"][:-1] != later["models"][:-2]
        or earlier["seed"] != later["seed"]
        or run.digest(args.curve) != later["models"][-2]
    ):
        raise ValueError("Different opponents or practice")
    with np.load(args.curve, allow_pickle=False) as f:
        cfg = json.loads(f["curvecfg"].tobytes())
        curve.read(f, cfg)
        extra = {"deny." + k: f[k] for k in f if k.startswith("curve.")}
    ia, ib, overlap = common(a, b)
    fit, check = d.partitions(a["route"][ia])
    check = fit if args.preview else check
    if not check.any():
        raise ValueError("Missing matching approaches")
    print(overlap, flush=True)

    def tensor(z):
        return torch.as_tensor(z, device=args.device)

    x, u, y, games, w = prepare((a, b))
    model = rating.Lesson(
        tensor(x), tensor(u), tensor(y), tensor(games), tensor(np.ones(len(x), bool)), SEED
    )
    count, steps = (1, 25) if args.preview else (VOTES, STEPS)
    model.fit(count, steps, tensor(w))
    xm, xs, km, ks = model.stats
    with torch.inference_mode():
        states = rating.apply(tensor(a["x"][ia]), xm, xs)
        keys = rating.apply(tensor(menu(a["choices"][ia])), km, ks)
        scores = rating.estimate(model.nets, states, keys)
    results = {}
    for name, allowed in (
        ("both", np.arange(len(ACTIONS))),
        ("straight", np.arange(N)),
        ("curve", np.r_[0, N : len(ACTIONS)]),
    ):
        indices = rating.choices(scores[:, :, allowed], LEVEL, SPREAD)[0].cpu().numpy()
        decision = allowed[indices]
        result = compare(a, b, ia, ib, decision, check)
        results[name] = dict(arms=result, passAll=passes(result))
        first = result["straight_first"]
        print(
            name, first["active"], first["margin"], first["after"]["moving"], passes(result), flush=True
        )
        if name == "both":
            trials = {
                "natural": a["translated"][ia] == 0,
                "translated": a["translated"][ia] != 0,
                "urgent": a["scores"][ia, 0, repoke.FIELDS.index("nearRisk")] > 0,
            }
            splits = {
                key: compare(a, b, ia, ib, decision, check & subset) for key, subset in trials.items()
            }
    meta = dict(
        method=METHOD,
        actions=ACTIONS,
        count=count,
        steps=steps,
        seed=SEED,
        threshold=LEVEL,
        penalty=SPREAD,
        duration=rake.Follow.length,
        horizon=repoke.HORIZON,
        config=model.config,
        practice=later,
        curve=cfg,
        criteria=results["both"]["arms"],
        passed=not args.preview and results["both"]["passAll"],
    )
    with args.report.open("x") as f:
        json.dump(
            dict(
                cfg=meta,
                other=earlier,
                overlap=overlap,
                rows=len(w),
                votes=int(w.sum()),
                alternatives=results,
                splits=splits,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    if meta["passed"]:
        with args.out.open("xb") as f:
            np.savez_compressed(
                f,
                **model.pack("deny"),
                **extra,
                denycfg=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "source", "curve", "report", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
