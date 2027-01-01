"""Learn whether to risk a finishing stroke when a carrier is skating past.

Compare wrist requests in the same physical situation. Only the ordinary
observation history and the response model's predictions enter the player.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import motion, rake, rating, relief, repoke, run, swing

TOTAL = 1143
INSPECTED = 484
FIELDS = relief.FIELDS
ACTIONS = tuple("follow-" + k if j else k for j, k in enumerate(rake.ACTIONS))
N = len(ACTIONS)
FEATURES = (159, 50)
FLAGS = "direct goal clean earlyHit deniedFull wonFull clearedFull".split()


def clean(y, drift, limit=0.01):
    if y.ndim != 3 or y.shape[1:] != (N + 1, len(FIELDS)):
        raise ValueError("Need each check, an ordinary attempt and its repeat")
    d = np.abs(y[:, 0] - y[:, -1])
    return (
        (drift <= limit)
        & (d[:, [FIELDS.index(k) for k in ("own", "them")]].max(1) <= 0.08)
        & (d[:, [FIELDS.index(k) for k in FLAGS]].max(1) == 0)
    )


def grade(y):
    q = {k: y[..., j] for j, k in enumerate(FIELDS)}
    seconds = q["clock"] * 0.01
    balance = (q["own"] - q["them"]) * seconds
    loss = (q["goal"] < 0).astype("f")
    stop = q["deniedFull"]
    win = q["wonFull"]
    clear = q["clearedFull"]
    hit = q["earlyHit"]
    denial = (q["denialTicks"] / 100).clip(0, 1) * (1 - loss)
    # An interrupt for only a few ticks that yields the same attack is
    # expensive. A loose nudge toward our own net earns no clearance credit.
    return_cost = hit * (1 - denial)
    threat = (0.74 * q["breakaway"] + 0.41 * q["shotDanger"]) * seconds
    control = 0.48 * balance + 0.20 * q["moving"] * seconds + 0.17 * q["clean"]
    rescue = (
        0.70 * stop
        + 0.67 * win
        + 0.39 * clear
        + 0.18 * denial
        + 0.11 * q["safeHit"]
        + 0.04 * q["gapAfter"].clip(0, 2) * q["safeHit"]
    )
    effort = 0.041 * q["reversals"] + 0.006 * q["jerk"] + 0.07 * q["crowded"] * seconds
    value = control + rescue - 0.11 * return_cost - threat - effort - 2.8 * loss
    return np.stack([value, balance, hit, stop, win, clear, denial, threat, q["clean"], loss], -1)


def summary(y, moves, edits, subset):
    pick = moves[subset]
    if not len(pick):
        return dict(n=0)
    if pick.ndim != 1 or pick.min() < 0 or pick.max() >= N:
        raise ValueError("Unknown motion")
    base = y[subset, 0]
    after = y[subset, pick]
    actual = edits[subset, pick] > 0

    def stats(rows):
        z = {k: rows[:, i] for i, k in enumerate(FIELDS)}
        keys = "direct earlyHit deniedFull wonFull clearedFull delayedFull clean reversals".split()
        v = {k: int(z[k].sum()) for k in keys}
        sec = z["clock"] * 0.01
        for k in "own them moving breakaway shotDanger crowded".split():
            v[k] = round(float((sec * z[k]).sum(dtype="f8")), 5)
        v.update(
            ga=int((z["goal"] < 0).sum()),
            gf=int((z["goal"] > 0).sum()),
            returned=int((z["earlyHit"] > z["deniedFull"]).sum()),
            jerk=round(float(z["jerk"].mean()), 5),
        )
        return v

    delta = grade(after) - grade(base)
    return dict(
        n=len(pick),
        active=int(actual.sum()),
        commands=int(edits[subset, pick].sum()),
        gains=int((delta[:, 3] > 0).sum()),
        losses=int((delta[:, 3] < 0).sum()),
        decisions=np.bincount(pick, minlength=N).tolist(),
        before=stats(base),
        after=stats(after),
        margin=round(float(delta[:, 1].sum(dtype="f8")), 5),
        reward=round(float(delta[:, 0].sum(dtype="f8")), 5),
    )


def passed(r):
    if r["n"] == 0 or r["active"] < 10:
        return False
    a, b = r["before"], r["after"]
    return (
        b["deniedFull"] > a["deniedFull"]
        and b["wonFull"] >= a["wonFull"]
        and b["clean"] >= a["clean"]
        and b["ga"] <= a["ga"]
        and r["margin"] >= 0
        and r["reward"] > 0
        and b["reversals"] <= a["reversals"] + max(1, 0.1 * r["active"])
    )


def partitions(route):
    ok = route[:, -1] != INSPECTED
    fit = route[:, 0] % 7 != 0
    return ok & fit, ok & ~fit


def repeat_long(y, drift):
    """Get the early agreement independently, then check goal and final margin."""
    if y.ndim != 3 or y.shape[1:] != (N + 1, len(repoke.FIELDS)):
        raise ValueError("Incomplete continuation")
    early = y[..., : len(FIELDS)].copy()
    q = {k: y[..., j] for j, k in enumerate(repoke.FIELDS)}
    for label in ("own", "them", "direct", "clean", "goal"):
        early[..., FIELDS.index(label)] = q["early" + label.capitalize()]
    diff = (q["own"] - q["them"]) * q["clock"]
    return (
        clean(early, drift)
        & (q["goal"][:, 0] == q["goal"][:, -1])
        & (np.abs(diff[:, 0] - diff[:, -1]) <= 30.0001)
    )


def finish(y):
    """Learning targets only, including an explicit forecast for the second race."""
    q = {k: y[..., j] for j, k in enumerate(repoke.FIELDS)}
    seconds = q["clock"] * 0.01
    urgent = q["nearRisk"]
    gap = (q["own"] - q["them"]) * seconds
    moving = q["moving"] * seconds
    late = (q["laterOwn"] - q["laterThem"]) * 0.01
    loss = (q["goal"] < 0).astype("f")
    safe = 1 - loss
    stop = q["deniedFull"] * safe
    recovered = q["recovered"] * safe
    late_danger = q["laterRisk"] * 0.01
    rush = (q["breakaway"] + 0.57 * q["shotDanger"]) * seconds
    # Do not pay a failed reach merely for making contact.
    value = (
        0.51 * gap
        + 0.16 * moving
        + 0.15 * q["exit"] * seconds
        + 0.22 * recovered
        + 0.10 * q["clean"] * safe
        + (0.14 + 0.55 * urgent) * stop
        + (0.05 + 0.38 * urgent) * q["clearedFull"] * safe
        + 0.10 * q["wonFull"] * safe
        + 0.07 * urgent * q["safeHit"] * safe
        - 0.80 * rush
        - 0.06 * q["crowded"] * seconds
        - 0.042 * q["reversals"]
        - 0.006 * q["jerk"]
        - 4.0 * loss
    )
    return np.stack(
        [
            value,
            gap,
            late,
            moving,
            rush,
            stop,
            recovered,
            loss,
            q["wonFull"],
            q["clearedFull"],
            q["earlyDefense"],
            q["comeback"],
            q["laterMoving"] * 0.01,
            late_danger,
        ],
        -1,
    )


def long_summary(y, moves, edits, subset):
    result = summary(y[..., : len(FIELDS)], moves, edits, subset)
    if not result["n"]:
        return result
    before, after = y[subset, 0], y[subset, moves[subset]]
    result["reward"] = round(float((finish(after)[:, 0] - finish(before)[:, 0]).sum(dtype="f8")), 5)
    for name, data in [("before", before), ("after", after)]:
        q = {k: data[:, j] for j, k in enumerate(repoke.FIELDS)}
        r = result[name]
        for k in ("earlyDefense", "earlyClean", "recovered", "comeback", "nearRisk"):
            r[k] = int(q[k].sum())
        for k in ("laterOwn", "laterThem", "laterMoving", "laterRisk"):
            r[k] = int(q[k].sum()) * 0.01
        r["earlyOwn"] = round(r["own"] - r["laterOwn"], 4)
        r["earlyThem"] = round(r["them"] - r["laterThem"], 4)
        r["urgentStops"] = int((q["nearRisk"] * q["deniedFull"]).sum())
        r["urgentGA"] = int((q["nearRisk"] * (q["goal"] < 0)).sum())
    return result


def long_passed(r):
    if r["n"] == 0 or r["active"] < 10:
        return False
    a, b = r["before"], r["after"]
    return (
        r["margin"] > 0
        and r["reward"] > 0
        and b["laterOwn"] > a["laterOwn"]
        and b["deniedFull"] >= a["deniedFull"]
        and b["clean"] >= a["clean"]
        and b["ga"] <= a["ga"]
        and b["reversals"] <= a["reversals"] + 0.1 * r["active"]
    )


def train(a):
    long = getattr(a, "second", False)
    smooth = getattr(a, "smooth", False)
    if smooth and long:
        raise ValueError("Smooth follow-through uses the short study")
    options = rake.SMOOTH if smooth else ACTIONS
    fields = repoke.FIELDS if long else FIELDS
    horizon = repoke.HORIZON if long else relief.HORIZON
    data, info = rating.practice(
        a.source,
        fields,
        options,
        total=TOTAL,
        expected=(N + 1, len(fields)),
        preview=a.preview,
        extra=("step", "choices", "side", "translated"),
        horizon=horizon,
    )
    if (
        len(info["models"]) != 7
        or info["models"][-1] != "defender"
        or data["x"].shape[1:] != (FEATURES[0],)
        or data["choices"].shape[1:] != (N, FEATURES[1])
        or not np.isin(data["translated"], [0, 1]).all()
    ):
        raise ValueError("Wrong training source")
    fit, check = partitions(data["route"])
    valid = (repeat_long if long else clean)(data["scores"], data["drift"])
    use = fit & valid if a.preview else (fit | check) & valid
    game = data["route"][use, 0]
    train_mask = fit[use]
    natural = data["translated"][use] == 0
    y = data["scores"][use]
    edits = data["changes"][use]
    if len(np.unique(game[train_mask])) < 5 or (not a.preview and not check[use].any()):
        raise ValueError("Not enough independent games")
    info.update(
        fit=int(train_mask.sum()),
        check=int((~train_mask).sum()),
        rawFit=int(fit.sum()),
        inspected=int((~(fit | check)).sum()),
    )
    before = y[train_mask, 0, FIELDS.index("deniedFull")]
    best = y[train_mask, :-1, FIELDS.index("deniedFull")].max(1)
    if (best > before).sum() < 3:
        raise ValueError("Too few distinct opportunities to improve")
    print(
        info["fit"],
        info["check"],
        "training full stops",
        int(before.sum()),
        "possible",
        int(best.sum()),
        "actual changes",
        int((edits[train_mask] > 0).sum()),
        flush=True,
    )

    def t(z):
        return torch.as_tensor(z, device=a.device)

    labels = swing.targets(y, finish if long else grade)
    lesson = rating.Lesson(
        t(data["x"][use]), t(data["choices"][use]), t(labels), t(game), t(train_mask), a.seed
    )
    lesson.fit(a.count, a.steps)
    key, _ = rating.choices(lesson.rate(), a.threshold, a.penalty)
    chosen = key.cpu().numpy()
    report = {}
    for name, subset in [
        ("fit", train_mask),
        ("check", ~train_mask),
        ("natural", ~train_mask & natural),
        ("translated", ~train_mask & ~natural),
    ]:
        if a.preview and name != "fit":
            continue
        r = (long_summary if long else summary)(y, chosen, edits, subset)
        report[name] = r
        if r["n"]:
            fields = "deniedFull wonFull clearedFull clean ga gf reversals".split()
            print(
                name,
                r["n"],
                r["active"],
                r["margin"],
                r["gains"],
                r["losses"],
                [[k, r["before"][k], r["after"][k]] for k in fields],
                flush=True,
            )
    ok = not a.preview and (long_passed if long else passed)(report["check"])
    cfg = dict(
        actions=options,
        count=a.count,
        steps=a.steps,
        seed=a.seed,
        threshold=a.threshold,
        penalty=a.penalty,
        duration=rake.Follow.length,
        horizon=horizon,
        config=lesson.config,
        practice=info,
        passed=bool(ok),
    )
    with a.report.open("x") as f:
        json.dump(dict(cfg=cfg, report=report), f, indent=2, allow_nan=False)
    if ok:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f,
                **lesson.pack("deny"),
                denycfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            )


def read(f, cfg):
    if cfg.get("method") == "curve-reach-1":
        from . import arcgrade

        return arcgrade.read(f, cfg)
    if (
        not cfg["passed"]
        or cfg["practice"]["partial"]
        or tuple(cfg["actions"]) not in (ACTIONS, rake.SMOOTH)
        or (tuple(cfg["actions"]) == rake.SMOOTH and cfg["horizon"] != relief.HORIZON)
        or cfg["duration"] != rake.Follow.length
        or cfg["horizon"] not in (relief.HORIZON, repoke.HORIZON)
        or cfg["practice"]["attempts"] != TOTAL
        or (cfg["config"]["inputs"], cfg["config"]["options"]) != FEATURES
    ):
        raise ValueError("Need a qualifying follow-through trial")
    forward = motion.read(f, cfg["response"])
    if "method" in cfg:
        from . import takeback

        choose = takeback.read(f, cfg)
    else:
        choose = rating.unpack(f, "deny", cfg)

    def move(state, keys):
        idx, value = choose(state[None], keys[None])
        return int(idx.item()), float(value.item())

    return forward, move, rake.SmoothFollow if tuple(cfg["actions"]) == rake.SMOOTH else rake.Follow


def equip(a):
    with np.load(a.base, allow_pickle=False) as f:
        data = dict(f)
    base = json.loads(data.pop("settings").tobytes())
    with np.load(a.skill, allow_pickle=False) as f:
        skill = dict(f)
    cfg = json.loads(skill.pop("denycfg").tobytes())
    refs = cfg["practice"]["models"]
    if (
        refs[2] != run.digest(a.base)
        or refs[4] != run.digest(a.response)
        or any(k in base for k in ("deny", "swing", "motionGuide"))
        or any(not k.startswith("deny.") for k in skill)
    ):
        raise ValueError("Unexpected player or stroke")
    with np.load(a.response, allow_pickle=False) as f:
        cfg["response"] = json.loads(f["motioncfg"].tobytes())
        skill.update({k: f[k] for k in f if k.startswith("motion.")})
    if set(skill) & set(data):
        raise ValueError("Reused weights")
    cfg["file"] = run.digest(a.skill)
    read(skill, cfg)
    base["deny"] = cfg
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(base, sort_keys=True).encode(), "u1"), **skill, **data
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_subparsers(required=True)
    for key, fn, names in [
        ("train", train, "source report out"),
        ("equip", equip, "base response skill out"),
    ]:
        q = group.add_parser(key)
        q.set_defaults(func=fn)
        for name in names.split():
            q.add_argument(name, type=Path)
        if key == "train":
            q.add_argument(
                "--second", action="store_true", help="Use all four seconds to judge the stroke"
            )
            q.add_argument("--smooth", action="store_true", help="Use the acceleration-limited stroke")
            q.add_argument("--preview", action="store_true", help="fit games only, never export")
            q.add_argument("--device", default="cpu")
            q.add_argument("--steps", type=int, default=490)
            q.add_argument("--count", type=int, default=7)
            q.add_argument("--seed", type=int, default=311705)
            q.add_argument("--threshold", type=float, default=0.04)
            q.add_argument("--penalty", type=float, default=0.35)
    a = p.parse_args()
    a.func(a)
