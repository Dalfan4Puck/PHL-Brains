"""Learn the incremental value of a stride or wrist change after a probable turnover."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from . import continuation, intent, rating, reclaim, run, spar

PREFIX = "reclaim"
VERSION = "reclaim-1"
FIELDS = continuation.FIELDS


def keys(x):
    """Candidate movement projected onto local bearings. The replay supplies the grade."""
    if x.ndim != 2 or x.shape[1] != spar.INPUT + 13:
        raise ValueError("Need hand coordinates and the turnover forecast")
    count = len(x)
    u = np.broadcast_to(reclaim.ACTIONS, (count, reclaim.N, 7)).copy()
    base = x[:, None, 16:21]
    u[:, 0, :5] = base[:, 0]
    u[:, reclaim.STRIDES :, :5] = base
    motion = u[:, :, :5] - base
    # Instantaneous offsets for a 2.5 m stick. This linearization is a
    # feature, never substituted for blade motion reported by the game.
    angle = x[:, 22:24] * np.deg2rad(np.array([50, 80], "f"))
    p, y = angle[:, 0:1], angle[:, 1:2]
    dp, dy = np.deg2rad(u[:, :, 5]), np.deg2rad(u[:, :, 6])
    shift = 2.5 * np.stack(
        [
            np.cos(p) * np.cos(y) * dy - np.sin(p) * np.sin(y) * dp,
            -np.cos(p) * np.sin(y) * dy - np.sin(p) * np.cos(y) * dp,
        ],
        -1,
    )
    height = x[:, 31:32] * 0.5 - x[:, 29:30] / 3
    dh = -2.5 * np.cos(p) * dp
    target = x[:, 63:65] * 3
    gap = target - x[:, 65:67] * 2
    blade = gap + 0.075 * (x[:, 51:53] * 10 - x[:, 55:57] * 10)
    bearings = np.stack(
        [
            target,
            gap,
            blade,
            x[:, 67:69],
            x[:, 69:71],
            x[:, 77:79],
            x[:, 49:51],
            x[:, 41:43],
            x[:, 43:45],
            x[:, 45:47],
        ],
        axis=-1,
    )
    bearings = bearings / np.linalg.norm(bearings, axis=1, keepdims=True).clip(0.1)

    def distance(q):
        return np.linalg.norm(q[:, None] - shift, axis=-1) - np.linalg.norm(q, axis=-1)[:, None]

    change = np.stack([dh, abs(height + dh) - abs(height), distance(gap), distance(blade)], axis=-1)
    identity = np.broadcast_to(np.eye(reclaim.N, dtype="f"), (count, reclaim.N, reclaim.N))
    return np.concatenate(
        [
            identity,
            u,
            motion,
            shift,
            change,
            u[:, :, :2] @ bearings,
            motion[:, :, :2] @ bearings,
            shift @ bearings,
        ],
        axis=-1,
    ).astype("f")


def stable(y, drift):
    if y.shape[1:] != (reclaim.N + 1, len(FIELDS)):
        raise ValueError("Missing continuations")
    diff = abs(y[:, 0] - y[:, -1])
    outcomes = diff[:, [FIELDS.index(k) for k in ("own", "them")]]
    goals = diff[:, FIELDS.index("goal")]
    return (
        (drift <= 0.2)
        & (outcomes.max(1) <= 0.08)
        & (goals == 0)
        & (np.ptp(y[:, :, FIELDS.index("impact")], axis=1) == 0)
    )


def value(y):
    z = {k: y[..., i] for i, k in enumerate(FIELDS)}
    t = z["clock"] * 0.01
    margin = (z["own"] - z["them"]) * t
    moves = z["moving"] * t
    reach = z["exit"] * t
    danger = z["breakaway"] * t
    reward = (
        margin
        + 0.25 * moves
        + 0.1 * reach
        - 0.35 * danger
        - 0.2 * z["crowded"] * t
        - 0.04 * z["reversals"]
        + 1.8 * z["goal"]
    )
    return np.stack(
        [reward, margin, z["own"] * t, z["them"] * t, moves, danger, z["firstSecond"] * 0.01], -1
    )


def targets(y):
    v = value(y)
    ref = 0.5 * (v[:, 0] + v[:, -1])
    labels = v[:, :-1] - ref[:, None, :]
    labels[:, 0] = 0
    return labels


def report(y, chosen, valid, changes):
    idx = np.flatnonzero(valid)
    pick = chosen[idx]
    result = y[idx, pick]
    original = y[idx, 0]
    n = len(idx)
    if not n:
        return {"n": 0}
    actual = changes[idx, pick] > 0

    def summary(scores):
        data = {name: scores[:, i] for i, name in enumerate(FIELDS)}
        for k in ("own", "them", "moving", "exit", "breakaway", "crowded", "tied", "wall"):
            data[k] = data[k] * data["clock"] * 0.01
        data["scored"] = data["goal"] > 0
        data["allowed"] = data["goal"] < 0
        return {k: round(float(v.sum(dtype="f8")), 4) for k, v in data.items()}

    delta = value(result) - value(original)
    repeat = value(y[idx, -1])
    return dict(
        n=n,
        changed=int(actual.sum()),
        picks=np.bincount(pick, minlength=reclaim.N).tolist(),
        before=summary(original),
        after=summary(result),
        margin=float(delta[:, 1].mean()),
        reward=float(delta[:, 0].mean()),
        second=float((value(result) - repeat)[:, 1].mean()),
        better=int((delta[:, 1] > 0.04).sum()),
        worse=int((delta[:, 1] < -0.04).sum()),
    )


def passes(r):
    return (
        r["n"] >= 100
        and r["changed"] >= 20
        and min(r["margin"], r["second"], r["reward"]) > 0
        and r["after"]["allowed"] <= r["before"]["allowed"]
        and r["after"]["reversals"] <= r["before"]["reversals"] + max(1, 0.10 * r["changed"])
    )


def bank(path, preview, reverse):
    raw, info = rating.practice(
        path,
        FIELDS,
        reclaim.ACTIONS,
        total=continuation.TOTAL,
        expected=(reclaim.N + 1, len(FIELDS)),
        preview=preview,
        extra=("side",),
        horizon=reclaim.HORIZON,
    )
    row = raw["route"]
    who = np.random.default_rng(info["seed"] + 11).integers(2, size=continuation.TOTAL)
    seat = who[row[:, -1]] ^ (row[:, 2] // 5) ^ int(reverse)
    if not np.array_equal(raw["side"], seat):
        raise ValueError("Different assignment")
    return raw, info


def combine(data, other):
    left, info = data
    right, alt = other
    if (
        info["models"] + ["opposite-seat"] != alt["models"]
        or info["seed"] != alt["seed"]
        or info["partial"] != alt["partial"]
        or set(left) != set(right)
    ):
        raise ValueError("Different banks")
    # A trial can be absent if a seat never saw a turnover. When both saw
    # one, paired rows must still have the same game, time and starting team.
    _, a, b = np.intersect1d(left["route"][:, -1], right["route"][:, -1], return_indices=True)
    if not np.array_equal(left["route"][a], right["route"][b]) or np.any(
        left["side"][a] == right["side"][b]
    ):
        raise ValueError("Mismatched roles")
    both = {k: np.concatenate([left[k], right[k]]) for k in left}
    return both, dict(
        info, attempts=info["attempts"] + alt["attempts"], used=len(both["route"]), shared=len(a)
    )


def train(a):
    raw, info = combine(bank(a.trials, a.preview, False), bank(a.counterpart, a.preview, True))
    clean = stable(raw["scores"], raw["drift"])
    x = raw["x"][clean]
    y = raw["scores"][clean]
    changes = raw["changes"][clean]
    game = raw["route"][clean, 0]
    held = game % 7 == 0
    if not np.any(held):
        raise ValueError("No reserved continuations")
    info.update(
        fit=int((~held).sum()),
        held=int(held.sum()),
        unstable=int((~clean).sum()),
        confirmed=int(y[:, 0, FIELDS.index("impact")].sum()),
    )
    print(info, flush=True)

    def t(v):
        return torch.as_tensor(v, device=a.device)

    model = rating.Lesson(t(x), t(keys(x)), t(targets(y)), t(game), t(~held), a.seed)
    model.fit(a.count, a.steps)
    choice = rating.choices(model.rate(), a.threshold, a.penalty)[0].cpu().numpy()
    confirmed = y[:, 0, FIELDS.index("impact")] > 0
    groups = dict(
        all=held, checker=held & (x[:, -1] > 0), displaced=held & (x[:, -1] < 0), actual=held & confirmed
    )
    reports = {k: report(y, choice, v, changes) for k, v in groups.items()}
    ok = passes(reports["all"])
    meta = dict(
        version=VERSION,
        config=model.config,
        count=a.count,
        steps=a.steps,
        fit_seed=a.seed,
        threshold=a.threshold,
        penalty=a.penalty,
        info=info,
        try_in_practice=ok,
    )
    with a.report.open("x") as f:
        json.dump(dict(meta=meta, results=reports), f, indent=2, allow_nan=False)
    print(ok, reports["all"]["changed"], reports["all"]["margin"], reports["all"]["second"])
    if ok and not a.preview:
        with a.player.open("xb") as f:
            np.savez_compressed(
                f, meta=np.frombuffer(json.dumps(meta).encode(), "u1"), **model.pack(PREFIX)
            )


def read(f, cfg):
    width = spar.INPUT + 13
    expected = keys(np.zeros((1, width), "f")).shape[-1]
    if (
        cfg.get("version") != VERSION
        or not cfg["try_in_practice"]
        or cfg["info"]["partial"]
        or not 1 <= cfg["count"] <= 16
        or cfg["config"] != dict(inputs=width, options=expected, outputs=7)
    ):
        raise ValueError("Unexpected recovery player")
    detector = intent.read(f, cfg["detector"])
    pick = rating.unpack(f, PREFIX, cfg)

    def choose(z):
        idx, _ = pick(z[None], keys(z[None]))
        return int(idx.item())

    return detector, choose


def equip(a):
    with np.load(a.parent, allow_pickle=False) as f:
        raw = dict(f)
    spec = json.loads(raw.pop("settings").tobytes())
    with np.load(a.player, allow_pickle=False) as f:
        files = dict(f)
    cfg = json.loads(files.pop("meta").tobytes())
    with np.load(a.detector, allow_pickle=False) as f:
        detect = dict(f)
    meta = json.loads(detect.pop("meta").tobytes())
    parent = run.digest(a.parent)
    if (
        cfg["info"]["models"][2:4] != [parent, run.digest(a.detector)]
        or meta["reader"] != parent
        or any(k in spec for k in ("reclaim", "intent", "spar", "observer"))
        or set(raw) & (set(files) | set(detect))
        or not all(k.startswith(intent.PREFIX) for k in detect)
        or not all(k.startswith(PREFIX + ".") for k in files)
    ):
        raise ValueError("Need the original skater and reader")
    spec["reclaim"] = dict(cfg, detector=meta, model=run.digest(a.player))
    raw.update(files)
    raw.update(detect)
    read(raw, spec["reclaim"])
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"), **raw
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    parsers = p.add_subparsers(required=True)
    t = parsers.add_parser("train")
    for k in ("trials", "counterpart", "player", "report"):
        t.add_argument(k, type=Path)
    for k, n in (("seed", 289316), ("steps", 480), ("count", 7)):
        t.add_argument("--" + k, type=int, default=n)
    t.add_argument("--threshold", type=float, default=0.018)
    t.add_argument("--penalty", type=float, default=0.7)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--preview", action="store_true")
    t.set_defaults(fn=train)
    e = parsers.add_parser("equip")
    for k in ("parent", "player", "detector", "out"):
        e.add_argument(k, type=Path)
    e.set_defaults(fn=equip)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.fn(args)
