"""Learn the value of each change of blade velocity at a loose puck. No labels in play."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu.protocol import timing
from research.mentor import student
from . import deflect, reach, receive, run, trajectory

N = len(receive.PULSES)
VERSION = "meet-loose-1"
SPEC = (receive.FIELDS, 1846, receive.PULSES)
F = receive.FIELDS.index
TAGS = [
    "held15",
    "own",
    "theirs",
    "speedOwn",
    "moving",
    "lateTheirs",
    "away",
    "race",
    "frozen",
    "battle",
    "bad",
    "follow",
    "ownFirst",
    "holdEnd",
    "cleanTouch",
    "separation",
    "whole",
]
SCALE = np.array([1, 1, 1, 1, 10, 1, 10, 10, 1, 1, 1, 1, 1, 1, 1, 1, 40], dtype="f")
MINIMUM = 0.075
PENALTY = 0.65
FIT = dict(steps=1120, count=5, seed=393052)


def targets(o, seat, y, ref=0):
    # Learn actual horizontal displacement too, so a projected tap is never the only label.
    z = trajectory.truth(o, seat, y[..., : len(deflect.FIELDS)], ref, count=N)
    events = y[..., [F(k) for k in TAGS]] / SCALE
    return np.concatenate((z[..., :12], events[:, :N] - events[:, ref, None]), axis=-1).astype("f")


def proposed(o, last, old, order):
    # Roll stays with the ordinary controller. Repeat today's roll as the neural estimate
    # for its second request. Never consult the next ordinary wrist in these features.
    r = np.broadcast_to(order[:, None, None, 5:8], (len(o), N, 2, 3)).copy()
    for j in range(len(o)):
        for n, pulse in enumerate(receive.PULSES[1:], start=1):
            r[j, n, :, 1:] = receive.first_pair(last[j], old[j], order[j, 5:8], o[j, 10], pulse)
    return r


@torch.inference_mode()
def encode(o, last, old, order, physics):
    plan = proposed(o, last, old, order)
    x, u, _, forecast = trajectory.encode(o, old, order, physics, poses=True, plans=plan)
    hand = student.flip(o[:, 10])
    momentum = (old - last) * hand / student.LIMIT
    slip = (o[:, 19:21] - o[:, 3:5]) * hand[:, :2]
    first = (plan[:, :, 0] - old[:, None]) * hand[:, None] / student.LIMIT
    change = first - momentum[:, None]
    gap = forecast[..., :3] - forecast[..., 3:]
    # The effect of a first command is often small compared to how far the skater
    # is moving. Expose the closing rate and the displacement separately.
    delta = gap[:, :, 2] - gap[:, :, 0]
    future = gap[:, :, 2] + delta
    miss = np.linalg.norm(future, axis=-1)
    state = np.column_stack([x, momentum, slip, o[:, 2], o[:, 29], miss[:, 0]])
    keys = np.concatenate([u, change, future, miss[..., None], (miss - miss[:, :1])[..., None]], -1)
    if not np.isfinite(state).all() or not np.isfinite(keys).all():
        raise ValueError("Invalid sensor or command")
    return state.astype("f"), keys.astype("f")


def choose(pred):
    if pred.ndim != 4 or pred.shape[2:] != (N, 12 + len(TAGS)) or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction array")
    v = {k: pred[..., 12 + j] for j, k in enumerate(TAGS)}
    utility = (
        0.70 * v["held15"]
        + 0.50 * (v["own"] - v["theirs"])
        + 0.32 * v["speedOwn"]
        + 0.36 * v["moving"]
        + 0.10 * v["holdEnd"]
        + 0.06 * v["follow"]
        + 0.06 * v["ownFirst"]
        - 0.14 * v["frozen"]
        - 0.20 * v["lateTheirs"]
        - 0.12 * v["away"]
        - 0.08 * v["race"]
        - 0.1 * v["battle"]
        - 0.2 * v["bad"]
    )
    value = utility.mean(0) - PENALTY * utility.std(0)
    best = value.max(1)
    return np.where(best > MINIMUM, value.argmax(1), 0), best


def snaps(q, idx, y):
    # The same reversal test as available.snap, including the release back into ordinary requests.
    all_moves = []
    prev = np.stack([q["previous"], q["prior"]], 1)
    rows = np.arange(len(idx))
    unchanged = q["keys"][rows, :, q["seat"].astype(int), 5:8]
    changed = unchanged.copy()
    for j in np.flatnonzero(idx):
        changed[j] = receive.orders(q, j)[idx[j]]
    ticks = np.cumsum([0] + [timing(k) for k in range(unchanged.shape[1] - 1)])
    for path, choice in ((unchanged, 0), (changed, idx), (unchanged, -1)):
        d = np.diff(np.concatenate([prev, path], 1), axis=1)[:, :, 1:]
        a, b = d[:, 1:], d[:, :-1]
        rev = ((a * b < 0) & (np.minimum(abs(a), abs(b)) > 3)).any(-1)
        all_moves.append((rev & (ticks[None] < y[rows, choice, F("last"), None])).sum(1))
    return np.stack(all_moves, 1)


def compare(y, idx, reversals):
    def totals(z, f):
        def col(key):
            return z[:, F(key)]

        def ticks(key):
            return int(np.rint(col(key) * col("last")).sum())

        return dict(
            **{
                k: int(np.rint(col(k)).sum())
                for k in "held15 ownFirst holdEnd backhand forehand ownHit cleanTouch follow race moving away".split()
            },
            own=ticks("own"),
            other=ticks("theirs"),
            margin=ticks("own") - ticks("theirs"),
            skating=ticks("speedOwn"),
            shove=ticks("frozen"),
            simultaneous=ticks("battle"),
            snaps=int(f.sum()),
            gf=int((col("ended") > 0).sum()),
            ga=int((col("ended") < 0).sum()),
        )

    rows = np.arange(len(idx))
    left, selected, repeat = y[:, 0], y[rows, idx], y[:, -1]
    change = selected[:, F("held15")] - left[:, F("held15")]
    return dict(
        n=len(idx),
        changed=int((idx > 0).sum()),
        added=int((change > 0).sum()),
        lost=int((change < 0).sum()),
        possible=int((y[:, :N, F("held15")].max(1) > left[:, F("held15")]).sum()),
        actions=np.bincount(idx, minlength=N).tolist(),
        ordinary=totals(left, reversals[:, 0]),
        selected=totals(selected, reversals[:, 1]),
        repeat=totals(repeat, reversals[:, 2]),
    )


def qualifies(card):
    p = card["selected"]
    return card["changed"] >= 25 and all(
        all(p[key] > b[key] for key in ("held15", "margin", "moving"))
        and p["ga"] <= b["ga"]
        and p["gf"] - p["ga"] >= b["gf"] - b["ga"]
        and p["snaps"] <= b["snaps"]
        for b in [card["ordinary"], card["repeat"]]
    )


def describe(q, y, idx, rev, mask):
    stats = compare(y[mask], idx[mask], rev[mask])
    for i, k in enumerate(("loose", "us", "rival")):
        subset = mask & (q["who"] == i)
        stats[k] = compare(y[subset], idx[subset], rev[subset])
    stats["qualified"] = qualifies(stats)
    return stats


def error_by_time(folder, ids):
    # The unchanged reset may diverge from the recorded approach despite the two
    # repeats agreeing with each other. Keep this error visible at every delay.
    refs = set(ids)
    rows = []
    for f in sorted(folder.glob("part-*/b-*.npz")):
        with np.load(f, allow_pickle=False) as z:
            rows.extend(r for k, r in zip(z["ids"], z["miss"], strict=True) if k in refs)
    if len(rows) != len(ids) or not np.isfinite(rows).all():
        raise ValueError("Incomplete reset error")
    values = np.asarray(rows)
    return dict(mean=values.mean((0, 1)).tolist(), median=np.median(values, (0, 1)).tolist())


def learn(a):
    q, y, spec = trajectory.gather(a.source, a.folder, a.preview, exercise=SPEC)
    with np.load(a.source, allow_pickle=False) as f:
        q["previous"] = f["previous"][q["indices"]]
        estimate = f["pred"][q["indices"]]
    if (
        not receive.available_puck(q["raw"], estimate).all()
        or (q["tick"] % 3 != 0).any()
        or (q["tick"] < 3).any()
    ):
        raise ValueError("Wrong decision point")
    games = q["route"][:, 0]
    train = games % 7 != 0
    if not a.preview and set(games[~train]) != {7, 14, 21, 28, 35}:
        raise ValueError("Expected all five separate games")
    print("repeats", spec, flush=True)
    orders = q["keys"][np.arange(len(games)), 0, q["seat"]]
    response = reach.load_motion(a.physics, "cpu")
    seen = []
    for j in range(0, len(y), 128):
        s = slice(j, j + 128)
        seen.append(encode(q["raw"][s], q["previous"][s], q["prior"][s], orders[s], response))
    x, u = [np.concatenate(items) for items in zip(*seen, strict=True)]
    labels = [targets(q["raw"], q["seat"], y, ref) for ref in (0, -1)]
    cfg, params, ensemble = trajectory.fit(x, u, (labels[0] + labels[1]) * 0.5, games, train, a)
    idx, _ = choose(ensemble)
    reversals = snaps(q, idx, y)
    reports = {}
    for label, mask in (("train", train), ("check", ~train)):
        if not mask.any():
            continue
        result = describe(q, y, idx, reversals, mask)
        result["resetError"] = error_by_time(a.folder, q["indices"][mask])
        result["forecast"] = [
            trajectory.assess(v[mask], ensemble.mean(0)[mask], count=N) for v in labels
        ]
        print(label, result["changed"], result["added"], result["lost"], result["qualified"], flush=True)
        reports[label] = result
    ok = not a.preview and reports["check"]["qualified"]
    meta = dict(
        version=VERSION,
        physics=run.digest(a.physics),
        threshold=MINIMUM,
        penalty=PENALTY,
        spec=spec,
        config=cfg,
        seed=a.seed,
        count=a.count,
        steps=a.steps,
        passed=ok,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(meta=meta, **reports), f, allow_nan=False, indent=2)
    if ok:
        with a.player.open("xb") as f:
            np.savez_compressed(
                f, **params, meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1")
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "folder", "physics", "report", "player"):
        p.add_argument(key, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.seed, a.count, a.steps = FIT["seed"], FIT["count"], FIT["steps"]
    if a.preview:
        a.count, a.steps = 1, 70
    torch.set_num_threads(1)
    learn(a)
