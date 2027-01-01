"""Does practising against a checking wrist help a skater coordinate the step and pull?"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from . import (
    actor,
    motion,
    observer,
    rating,
    recount,
    run,
    shoulder,
    stepplay as ice,
    tipcast,
    wristduel,
)

COUNT, STEPS, PENALTY, COST = 6, 480, 0.50, 0.035
SEED = 751868
N = shoulder.N
COL = ice.FIELDS.index
TOTAL = 2520
VERSION = "step-and-pull-1"
SOURCE = "fc1d0a01f0e4e865cb22829e65710b0c3832293c91efe8536ca0230d4b058b4f"
NAMES = ("seize", "pursuit")
ARMS = ("both", "step", "pull")
DIMS = dict(inputs=shoulder.INPUTS, options=N + 7, outputs=10)


def stamp(name):
    if name not in NAMES:
        raise ValueError("Unknown defender")
    checker = recount.EXCHANGE["exchangeAJ" if name == "seize" else "exchangeQ"][1]
    return [run.NIGHT3, run.SIX, recount.EVADE, checker, *wristduel.MODELS, SOURCE, "carrier"]


def stable(y, drift):
    ordinary, repeat = y[:, 0], y[:, -1]
    return (
        (drift <= 0.20)
        & (np.ptp(y[:, :, COL("owner")], axis=1) == 0)
        & (abs(ordinary[:, COL("current")] - repeat[:, COL("current")]) <= 8)
        & (np.max(abs(ordinary[:, 7:9] - repeat[:, 7:9]), axis=1) <= 0.08)
        & (ordinary[:, COL("goal")] == repeat[:, COL("goal")])
    )


def examples(path, name, preview):
    q, meta = rating.practice(
        path,
        ice.FIELDS,
        ice.ACTIONS,
        total=TOTAL,
        expected=(N + 1, len(ice.FIELDS)),
        horizon=ice.HORIZON,
        extra=("priorOpponent", "step", "side"),
        preview=preview,
    )
    if meta["models"] != stamp(name) or meta["seed"] != 486013:
        raise ValueError("Different opening, skater, model or seed")
    good = stable(q["scores"], q["drift"])
    if preview:
        good &= q["route"][:, 0] % 7 != 0
    data = {k: v[good] for k, v in q.items()}
    games = data["route"][:, 0]
    fit = games % 7 != 0
    if fit.sum() < 8 or (
        not preview and (len(np.unique(games[fit])) != 30 or len(np.unique(games[~fit])) != 5)
    ):
        raise ValueError("Incomplete practice games")
    if not np.array_equal(data["side"] * 5, data["route"][:, 2]):
        raise ValueError("Wrong seat")
    edits = data["changes"]
    if edits.shape != (len(games), N + 1, 2) or edits[:, ice.ACTIONS == 0].any():
        raise ValueError("A neutral command was changed")
    if name == "pursuit" and (
        data["priorOpponent"].any() or data["scores"][:, :, COL("opponentEdit")].any()
    ):
        raise ValueError("Unexpected opponent intervention")
    meta.update(stable=int(good.sum()), fitting=int(fit.sum()), held=int((~fit).sum()))
    return data, meta, fit


def action_features(x):
    # Last five values before the 11 possession estimates are the proposed stance.
    a = np.asarray(shoulder.PAIRS, "f")
    step = a[:, 0]
    wrist = np.asarray([0, -1, 1], "f")[a[:, 1].astype(int)]
    z = np.column_stack([np.eye(N, dtype="f"), step, wrist, abs(step), abs(wrist), step * wrist])
    keys = np.broadcast_to(z, (len(x), *z.shape))
    old = x[:, 125:126]
    delta = (step - old) * (step != 0)
    return np.concatenate([keys, delta[:, :, None], abs(delta[:, :, None])], axis=2).astype("f")


def labels(y, changes):
    v = {name: y[:, :, i] for i, name in enumerate(ice.FIELDS)}
    t = v["clock"] * 0.01
    a, b = v["own"] * t, v["them"] * t
    margin = a - b
    current = v["current"] * 0.01
    motion = v["movingFree"] * 0.01
    loose = v["looseEarly"] * 0.01
    end = v["lastOwn"] - v["lastThem"]
    value = (
        1.08 * current
        + 0.81 * margin
        + 0.36 * a
        + 0.47 * motion
        + 0.29 * end
        + 0.12 * v["exit"] * t
        - 0.31 * loose
        - 0.28 * v["opponentTook"]
        - 0.11 * v["firstLoss"]
        - 0.21 * v["push"] * 0.01
        - 0.22 * v["breakaway"] * t
        - 0.13 * (v["crowded"] + v["wall"]) * t
        - 0.16 * v["swings"]
        - 0.08 * v["rollFlips"]
        - 0.0012 * v["wristChange"]
        + 0.04 * v["faces"].clip(0, 2)
        + 0.042 * v["progress"].clip(-3, 3)
        + 3.5 * v["goal"]
    )
    total = np.stack(
        [value, current, margin, a, b, motion, end, loose, v["firstLoss"], v["opponentTook"]], axis=-1
    )
    before = 0.5 * (total[:, :1] + total[:, -1:])
    return np.where(changes[:, :N].any(-1, keepdims=True), total[:, :N] - before, 0.0).astype("f")


def choices(est, arm):
    if arm not in ARMS:
        raise ValueError("Unknown restriction")
    legal = np.arange(N)
    if arm != "both":
        legal = legal[ice.ACTIONS[:-1, int(arm == "step")] == 0]
    picked, _ = rating.choices(est[:, :, legal], COST, PENALTY)
    return legal[picked.cpu().numpy()]


def totals(y):
    v = {name: y[:, i] for i, name in enumerate(ice.FIELDS)}

    def ticks(name):
        return int(np.rint(v[name] * v["clock"]).sum())

    result = {
        name: int(v[name].sum())
        for name in (
            "current",
            "movingFree",
            "push",
            "faces",
            "swings",
            "rollFlips",
            "firstLoss",
            "looseEarly",
            "earlyCheck",
            "opponentTook",
            "throughBody",
            "lateralEdit",
            "opponentEdit",
        )
    }
    result.update(
        starts=len(y),
        carries=int((v["owner"] == 1).sum()),
        saved=int((v["current"] >= 50).sum()),
        margin=ticks("own") - ticks("them"),
        own=ticks("own"),
        rival=ticks("them"),
        escape=ticks("exit"),
        gf=int((v["goal"] > 0).sum()),
        ga=int((v["goal"] < 0).sum()),
        pressure=int((v["closingGap"] <= 1.6).sum()),
    )
    return result


def qualifies(c, b):
    return (
        c["current"] > b["current"]
        and c["margin"] > b["margin"]
        and c["movingFree"] >= b["movingFree"]
        and c["swings"] <= b["swings"]
        and c["ga"] <= b["ga"]
        and c["gf"] - c["ga"] >= b["gf"] - b["ga"]
    )


def assess(data, ids, sel):
    take = np.flatnonzero(sel)
    m = ids[sel]
    y = data["scores"][sel]
    p = y[np.arange(len(take)), m]
    edits = data["changes"][take, m] > 0
    opponent = (data["priorOpponent"][sel] > 0) | (y[:, :, COL("opponentEdit")] > 0).any(1)
    current, first, second = map(totals, (p, y[:, 0], y[:, -1]))
    applied = int(edits.any(1).sum())
    report = dict(
        changed=applied,
        together=int(edits.all(1).sum()),
        steps=int(edits[:, 0].sum()),
        pulls=int(edits[:, 1].sum()),
        opponent=int(opponent.sum()),
        hist=np.bincount(m, minlength=N).tolist(),
        first=first,
        player=current,
        second=second,
        passed=bool(applied >= 10 and qualifies(current, first) and qualifies(current, second)),
    )
    if opponent.any():
        report["whereOpponentChanged"] = [totals(r[opponent]) for r in (y[:, 0], p, y[:, -1])]
    report["games"] = {}
    for game in np.unique(data["route"][sel, 0]):
        use = data["route"][sel, 0] == game
        group = totals(p[use])
        base = totals(y[use, 0])
        report["games"][str(game)] = {
            k: group[k] - base[k] for k in ("margin", "current", "movingFree", "swings", "ga", "gf")
        }
    return report


def train(a):
    torch.set_num_threads(1)
    src = {name: examples(getattr(a, name), name, a.preview) for name in NAMES}
    out = {}
    tensors = {}
    count, steps = (2, 8) if a.preview else (COUNT, STEPS)
    for name, (data, meta, fit) in src.items():

        def t(x):
            return torch.as_tensor(x, device=a.device)

        tables = labels(data["scores"], data["changes"])
        lesson = rating.Lesson(
            t(data["x"]), t(action_features(data["x"])), t(tables), t(data["route"][:, 0]), t(fit), SEED
        ).fit(count, steps)
        if lesson.config != DIMS:
            raise ValueError("Unexpected dimensions")
        report = {}
        for label, (other, _, subset) in src.items():
            state = t(other["x"])
            keys = t(action_features(other["x"]))
            xm, xs, km, ks = lesson.stats
            with torch.inference_mode():
                est = rating.estimate(
                    lesson.nets, rating.apply(state, xm, xs), rating.apply(keys, km, ks)
                )
            for arm in ARMS:
                ids = choices(est, arm)
                rows = assess(other, ids, subset if a.preview else ~subset)
                report[label + "-" + arm] = rows
                print(
                    name,
                    label,
                    arm,
                    rows["changed"],
                    rows["together"],
                    rows["passed"],
                    [
                        [rows[f][s] for s in ("current", "margin", "movingFree", "swings", "gf", "ga")]
                        for f in ("first", "player", "second")
                    ],
                    flush=True,
                )
        out[name] = dict(source=meta, tests=report)
        if name == "seize":
            tensors = lesson.pack("cover")
    best = out["seize"]["tests"]["seize-both"]
    baseline = out["pursuit"]["tests"]["seize-both"]
    learned = best["player"]["current"] > baseline["player"]["current"]
    cfg = dict(
        version=VERSION,
        lessons=out,
        betterThanSimple=learned,
        passed=best["passed"] and not a.preview,
        config=DIMS,
        count=count,
        steps=steps,
        threshold=COST,
        penalty=PENALTY,
        seed=SEED,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    if cfg["passed"]:
        validate(cfg)
        tensors["meta"] = np.frombuffer(json.dumps(cfg).encode(), "u1")
        with a.dest.open("xb") as f:
            np.savez_compressed(f, **tensors)


def validate(cfg):
    if cfg.get("version") == "spill-or-strip-1":
        from . import spill

        return spill.validate(cfg)
    if (
        cfg.get("version") != VERSION
        or not cfg["passed"]
        or cfg["config"] != DIMS
        or cfg["count"] != COUNT
        or cfg["steps"] != STEPS
        or cfg["penalty"] != PENALTY
        or cfg["threshold"] != COST
        or cfg["seed"] != SEED
    ):
        raise ValueError("Incomplete step and pull lesson")
    for name in NAMES:
        info = cfg["lessons"][name]["source"]
        if (
            info["models"] != stamp(name)
            or info["partial"]
            or info["attempts"] != TOTAL
            or not 0 < info["held"] < info["stable"] <= TOTAL
            or info["seed"] != 486013
        ):
            raise ValueError("Missing paired defender trials")
    item = cfg["lessons"]["seize"]["tests"]["seize-both"]
    if (
        not item["passed"]
        or item["changed"] < 10
        or not all(qualifies(item["player"], item[k]) for k in ("first", "second"))
    ):
        raise ValueError("Unqualified carrier")


def read(f, cfg):
    validate(cfg["trained"])
    if cfg["trained"].get("version") == "spill-or-strip-1":
        from . import spill

        choose = spill.unpack(f, cfg["trained"])
    else:
        choose = rating.unpack(f, "cover", cfg["trained"])
    models = (
        motion.read(f, cfg["response"]),
        tipcast.read(f, cfg["other"]),
        observer.read(f, cfg["vision"]),
    )

    def pick(x):
        a, b = choose(x[None], action_features(x[None]))
        return int(a.item()), float(b.item())

    return models, pick


def equip(a):
    if (
        run.digest(a.base) != recount.EVADE
        or [run.digest(p) for p in (a.response, a.other, a.eye)] != wristduel.MODELS
    ):
        raise ValueError("Expected the same parent and motion models")
    with np.load(a.base, allow_pickle=False) as f:
        output = dict(f)
    settings = json.loads(output["settings"].tobytes())
    cfg = {}
    for name, source, prefix, key in [
        ("trained", a.weights, "cover", "meta"),
        ("response", a.response, "motion", "motioncfg"),
        ("other", a.other, "other", "othercfg"),
        ("vision", a.eye, "eye", "eyeinfo"),
    ]:
        with np.load(source, allow_pickle=False) as f:
            cfg[name] = json.loads(f[key].tobytes())
            for k in f:
                if k.startswith(prefix + "."):
                    if k in output or not np.isfinite(f[k]).all():
                        raise ValueError("Conflicting or invalid weights")
                    output[k] = f[k]
    validate(cfg["trained"])
    settings["shoulder"] = cfg
    output["settings"] = np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **output)
    buf.seek(0)
    actor.load(buf)
    with a.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    t = sub.add_parser("train")
    for k in (*NAMES, "report", "dest"):
        t.add_argument(k, type=Path)
    t.add_argument("--preview", action="store_true")
    t.add_argument("--device", default="cpu")
    e = sub.add_parser("equip")
    for k in ("base", "weights", "response", "other", "eye", "dest"):
        e.add_argument(k, type=Path)
    args = p.parse_args()
    (train if args.task == "train" else equip)(args)
