"""Select a first pull, paying for who has the puck after contested contact."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch
from . import livehands, motion, rating, run, swing, tipcast, unhook

N = unhook.N
FIELDS = unhook.FIELDS
SHAPE = (168, 54)


def labels(y):
    q = {name: y[..., i] for i, name in enumerate(FIELDS)}
    duration = q["clock"] * 0.01
    lead = (q["own"] - q["them"]) * duration
    threat = (q["breakaway"] + 0.45 * q["shotDanger"]) * duration
    gf = (q["goal"] > 0).astype("f")
    ga = (q["goal"] < 0).astype("f")
    win = q["complete"]
    room = q["separated"]
    hold = q["movingWin"] * 0.01
    half = np.minimum(0.50, q["firstDuration"] * 0.01)
    value = (
        0.66 * lead
        + 0.22 * q["moving"] * duration
        + 0.90 * win
        + 0.15 * q["safeTime"]
        + 0.18 * room
        + 0.23 * half
        + 0.19 * hold
        + 0.14 * q["clean"]
        + 0.07 * q["crossed"]
        - 0.22 * q["returns"]
        - 0.105 * q["sharedLoss"]
        - 0.73 * threat
        - 0.055 * q["reversals"]
        - 0.006 * q["jerk"]
        - 0.10 * q["crowded"] * duration
        + 1.8 * gf
        - 3 * ga
    )
    return np.stack(
        [value, lead, win, room, threat, hold, q["returns"], q["sharedLoss"], q["clean"], ga], -1
    )


def matched(y, drift):
    if y.shape[1:] != (N + 1, len(FIELDS)):
        raise ValueError("Wrong reply grid")
    difference = np.abs(y[:, 0] - y[:, -1])

    def worst(names):
        return difference[:, [FIELDS.index(k) for k in names]].max(1)

    return (
        (drift <= 0.01)
        & (worst(["own", "them"]) <= 0.08)
        & (worst(["complete", "goal", "took", "clean", "sharedLoss", "returns"]) == 0)
    )


def totals(rows):
    z = {k: rows[:, i] for i, k in enumerate(FIELDS)}
    result = {
        k: int(z[k].sum())
        for k in "took firstWin clean complete safeTime returns sharedLoss separated held direct reversals crossed".split()
    }
    for k in "own them moving breakaway shotDanger crowded".split():
        result[k] = round(float((z["clock"] * z[k]).sum(dtype="f8")) * 0.01, 4)
    result.update(
        gf=int((z["goal"] > 0).sum()),
        ga=int((z["goal"] < 0).sum()),
        margin=round(result["own"] - result["them"], 4),
        value=round(float(labels(rows)[:, 0].sum()), 5),
    )
    return result


def evaluate(y, idx, changes):
    if idx.shape != (len(y),) or not np.all((idx >= 0) & (idx < N)):
        raise ValueError("Unknown wrist")
    selected = np.arange(len(y))
    picked = y[selected, idx]
    actual = changes[selected, idx] > 0
    flag = FIELDS.index("complete")
    difference = picked[:, flag] - y[:, 0, flag]
    return dict(
        n=len(y),
        active=int(actual.sum()),
        attempted=int((idx != 0).sum()),
        before=totals(y[:, 0]),
        after=totals(picked),
        repeat=totals(y[:, -1]),
        gains=int((difference > 0).sum()),
        losses=int((difference < 0).sum()),
        played=np.bincount(idx, minlength=N).tolist(),
    )


def passed(r):
    a, b = r["before"], r["after"]
    return (
        r["active"] >= 10
        and b["complete"] > a["complete"]
        and b["clean"] >= a["clean"]
        and b["margin"] > a["margin"]
        and b["value"] > a["value"]
        and b["ga"] <= a["ga"]
        and b["breakaway"] <= a["breakaway"]
        and 10 * (b["reversals"] - a["reversals"]) <= r["active"]
    )


def train(a):
    d, info = rating.practice(
        a.source,
        FIELDS,
        unhook.ACTIONS,
        total=livehands.TOTAL,
        expected=(N + 1, len(FIELDS)),
        preview=a.preview,
        extra=("step", "side", "choices"),
        horizon=unhook.HORIZON,
    )
    files = info["models"]
    if (
        len(files) != 11
        or files[2] != files[3]
        or files[-1] != "defender"
        or d["x"].shape[1:] != (SHAPE[0],)
        or d["choices"].shape[1:] != (N, SHAPE[1])
    ):
        raise ValueError("Not the matched two-way skater")
    fit = d["route"][:, 0] % 7 != 0
    ok = matched(d["scores"], d["drift"])
    use = fit & ok if a.preview else ok
    training = fit[use]
    games = d["route"][use, 0]
    if len(np.unique(games[training])) < 5 or (not a.preview and training.all()):
        raise ValueError("Need more independent games")
    info.update(kept=int(use.sum()), training=int(training.sum()), check=int((~training).sum()))
    y = d["scores"][use]
    edits = d["changes"][use]

    def t(x):
        return torch.as_tensor(x, device=a.device)

    lesson = rating.Lesson(
        t(d["x"][use]), t(d["choices"][use]), t(swing.targets(y, labels)), t(games), t(training), a.seed
    )
    lesson.fit(a.count, a.steps)
    choice, _ = rating.choices(lesson.rate(), a.threshold, a.penalty)
    idx = choice.cpu().numpy()
    report = {}
    for name, subset in (("training", training), ("check", ~training)):
        if not subset.any():
            continue
        r = evaluate(y[subset], idx[subset], edits[subset])
        report[name] = r
        print(
            name,
            r["n"],
            r["active"],
            r["gains"],
            r["losses"],
            [
                (key, r["before"][key], r["after"][key])
                for key in "margin complete clean returns sharedLoss separated moving breakaway reversals gf ga".split()
            ],
            flush=True,
        )
    report["alternativesOnFit"] = {key: totals(y[training, i]) for i, key in enumerate(unhook.ACTIONS)}
    accepted = not a.preview and passed(report["check"])
    cfg = dict(
        actions=unhook.ACTIONS,
        count=a.count,
        steps=a.steps,
        seed=a.seed,
        threshold=a.threshold,
        penalty=a.penalty,
        duration=unhook.LENGTH,
        horizon=unhook.HORIZON,
        config=lesson.config,
        practice=info,
        passed=accepted,
    )
    with a.report.open("x") as f:
        json.dump(dict(cfg=cfg, report=report), f, indent=2, allow_nan=False)
    if accepted:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f,
                **lesson.pack("pull"),
                pullcfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            )
    print("passed", accepted)


def read(f, cfg):
    if (
        not cfg["passed"]
        or cfg["practice"]["partial"]
        or tuple(cfg["actions"]) != unhook.ACTIONS
        or cfg["duration"] != unhook.LENGTH
        or cfg["horizon"] != unhook.HORIZON
        or cfg["practice"]["attempts"] != livehands.TOTAL
        or (cfg["config"]["inputs"], cfg["config"]["options"]) != SHAPE
    ):
        raise ValueError("Need a qualified wrist")
    models = (motion.read(f, cfg["response"]), tipcast.read(f, cfg["other"]))
    pick = rating.unpack(f, "pull", cfg)

    def decide(state, keys):
        i, value = pick(state[None], keys[None])
        return int(i.item()), float(value.item())

    return models, decide, unhook.Sweep


def equip(a):
    with np.load(a.base, allow_pickle=False) as f:
        data = dict(f)
    settings = json.loads(data.pop("settings").tobytes())
    with np.load(a.skill, allow_pickle=False) as f:
        skill = dict(f)
    cfg = json.loads(skill.pop("pullcfg").tobytes())
    refs = cfg["practice"]["models"]
    if (
        refs[2] != run.digest(a.base)
        or refs[3] != refs[2]
        or refs[4] != run.digest(a.response)
        or refs[5] != run.digest(a.other)
        or any(k in settings for k in ("swing", "deny", "pull", "motionGuide"))
        or any(not k.startswith("pull.") for k in skill)
    ):
        raise ValueError("Wrong skater or forecasts")
    for file, name, tag in [(a.response, "motion", "response"), (a.other, "other", "other")]:
        with np.load(file, allow_pickle=False) as f:
            cfg[tag] = json.loads(f[name + "cfg"].tobytes())
            skill.update({k: f[k] for k in f if k.startswith(name + ".")})
    if set(skill) & set(data):
        raise ValueError("Reused weights")
    read(skill, cfg)
    cfg["file"] = run.digest(a.skill)
    settings["pull"] = cfg
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            settings=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1"),
            **skill,
            **data,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for_group = p.add_subparsers(required=True)
    for name, func, files in [
        ("train", train, "source report out"),
        ("equip", equip, "base response other skill out"),
    ]:
        q = for_group.add_parser(name)
        q.set_defaults(func=func)
        for k in files.split():
            q.add_argument(k, type=Path)
        if func is train:
            q.add_argument("--preview", action="store_true")
            q.add_argument("--device", default="cpu")
            q.add_argument("--steps", type=int, default=510)
            q.add_argument("--count", type=int, default=7)
            q.add_argument("--seed", type=int, default=411109)
            q.add_argument("--threshold", type=float, default=0.052)
            q.add_argument("--penalty", type=float, default=0.43)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.func(args)
