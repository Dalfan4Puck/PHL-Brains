"""Choose a route to a moving free puck from paired races. Only the training games choose the fit."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import freeice as ice, meetstride, pool, rating, recount, run, spar

VERSION = "approach-race-1"
TAG = "intercept"
N = meetstride.N
F = ice.F
FOLDS = 5
WIDTH = 60
SEED = 483274
COUNT = 5
STEPS = (120, 420)
RISKS = ((0.015, 0.25), (0.04, 0.55), (0.075, 0.8))
REPRESENTATIONS = ("full", "crossing")


def features(state, method):
    """The model sees only the current player's view before any extra skate command."""
    if state.ndim != 2 or state.shape[1] != spar.INPUT + 60 or not np.isfinite(state).all():
        raise ValueError("Missing skater view")
    k = np.broadcast_to(meetstride.ACTIONS, (len(state), N, 5)).copy()
    # At the decision point the ordinary player is already making a suggestion.
    k[:, 0] = state[:, 16:21]
    is_usual = np.broadcast_to(np.arange(N)[None, :, None] == 0, (len(state), N, 1))
    change = k - k[:, :1]
    basic = [k, change, is_usual]
    if method == "full":
        return state, np.concatenate(basic, axis=-1).astype("f")
    if method != "crossing":
        raise ValueError("Unknown view")
    path = state[:, spar.INPUT : -8].reshape(len(state), 4, 13)
    # Four closest approaches and both body and blade gaps at 0.20 and 0.40 s.
    separation = path[:, :, 1:9].reshape(len(state), 4, 4, 2)
    mine = separation[:, [0, 2], 1:3].reshape(len(state), 4, 2)
    rival = separation[:, [1, 3], 1:3].reshape(len(state), 4, 2)

    def direction(a):
        return a / np.maximum(0.25, np.linalg.norm(a, axis=-1, keepdims=True))

    def relative(a):
        return (direction(a)[:, None] * change[:, :, None, :2]).reshape(len(state), N, -1)

    previous = state[:, 11:16]
    view = np.column_stack(
        [
            state[:, [0, 5, 6, 24, 25, 26, 27, 29, 30, 34, 35, 36, 37, 38]],
            previous,
            state[:, 16:24],
            state[:, 41:43],
            state[:, 49:53],
            path[:, :, 0],
            mine.reshape(len(state), -1),
            rival.reshape(len(state), -1),
            path[:, :, 9:].reshape(len(state), -1),
            state[:, -8:],
        ]
    )
    near = mine[:, 0]
    side = (near * state[:, 41:43]).sum(axis=1)
    extra = [
        relative(mine),
        relative(rival),
        relative(mine - rival),
        k - previous[:, None],
        k[:, :, 3:] * side[:, None, None],
        (path[:, 0, 0] - path[:, 1, 0])[:, None, None] * k[:, :, 2:],
    ]
    return view.astype("f"), np.concatenate(basic + extra, -1).astype("f")


def reward(y):
    def p(key):
        return y[..., F(key)]

    return (
        0.90 * p("first25")
        + 0.40 * p("first50")
        - 0.30 * p("rivals25")
        + 0.55 * (p("ownTicks") - p("theirTicks")) / 120
        + 0.40 * p("movingTicks") / 120
        + 0.16 * p("firstTicks") / 120
        + 0.10 * p("laterHit")
        - 0.12 * p("flips")
        - 0.13 * p("chips")
        - 0.16 * p("stuckTicks") / 120
        - 0.28 * p("breakaway")
        + 0.16 * p("clean")
        + 2 * p("goal")
    )


def targets(y, positions):
    """Predict changes over the two neutral repeats. A body that reaches the puck may still miss."""
    if positions.shape != (len(y), N + 1, len(ice.TIMES), 4, 2) or not np.isfinite(positions).all():
        raise ValueError("Missing measured arrivals")

    def p(key):
        return y[..., F(key)]

    z = np.stack(
        [
            reward(y),
            p("first25"),
            p("first50"),
            p("firstTicks") / 120,
            p("rivals25"),
            p("laterHit"),
            p("ownTicks") / 120,
            p("theirTicks") / 120,
            p("movingTicks") / 120,
            p("flips"),
            p("breakaway"),
            p("stuckTicks") / 120,
        ],
        -1,
    )

    def delta(a):
        ref = 0.5 * (a[:, :1] + a[:, -1:])
        out = a[:, :N] - ref
        out[:, 0] = 0.0
        return out

    travel = delta(positions)
    travel = travel / np.asarray([0.10, 0.33, 0.75, 1.45, 2.35], dtype="f")[None, None, :, None, None]
    blade = positions[:, :, :, 1]
    gap = np.linalg.norm(blade - positions[:, :, :, 2], axis=-1)
    return np.concatenate(
        (delta(z), travel.clip(-3, 3).reshape(len(y), N, -1), delta(gap).clip(-2, 2)), -1
    ).astype("f")


def dataset(source, folder, preview):
    q = pool.load(source, "learn")
    data, terms = rating.practice(
        folder,
        ice.FIELDS,
        ice.ACTIONS,
        total=1673,
        expected=(N + 1, len(ice.FIELDS)),
        preview=preview,
        extra=("raw", "clock", "poses", "step", "wrist"),
    )
    if (
        terms["models"][2:] != [recount.BOTH_ENDS, run.digest(source), ice.REVISION]
        or terms["seed"] != ice.SEED
        or len(q["game"]) != 1673
    ):
        raise ValueError("Wrong training set")
    # Exclude the five checking games even from charts during dry runs.
    if preview:
        data = {k: a[data["route"][:, 0] % 7 != 0] for k, a in data.items()}
    rows = data["route"]
    j = rows[:, -1]
    if (
        not all(np.array_equal(rows[:, t], q[key][j]) for t, key in enumerate(("game", "tick", "focus")))
        or np.any(data["drift"] > 0.2)
        or not all(
            meetstride.open_read(o[None], x[None]) for o, x in zip(data["raw"], data["x"], strict=True)
        )
    ):
        raise ValueError("Wrong observations or practice rows")
    data["board"] = q["kind"][j] == "boards"
    y = data["scores"]
    if data["clock"].shape != (len(y), N + 1, 121) or not np.isin(data["clock"], [-2, -1, 0, 5]).all():
        raise ValueError("Wrong clock")
    us = rows[:, 2, None, None]
    clock = data["clock"][:, :, 1:]
    for key, v in (("ownTicks", clock == us), ("theirTicks", clock == 5 - us), ("clock", clock != -2)):
        if not np.array_equal(v.sum(-1), y[..., F(key)]):
            raise ValueError("Clock and measurements disagree")
    keep = ice.aligned(y)
    terms.update(kept=int(keep.sum()), excluded=int((~keep).sum()))
    return {k: v[keep] for k, v in data.items()}, terms


def card(q, actions):
    y = q["scores"]
    if actions.shape != (len(y),) or not np.isin(actions, np.arange(N)).all():
        raise ValueError("Unknown moves")
    rows = np.arange(len(actions))
    altered = q["changes"][rows, actions]
    # A branch without an edited command cannot earn a gain from repeat noise.
    applied = np.where(altered > 0, actions, 0)

    def totals(index):
        s = y[rows, index]

        def col(key):
            return s[:, F(key)]

        counters = {
            k: int(np.rint(col(k)).sum())
            for k in "first25 first50 firstTicks rivals25 laterHit clean direct emergency ownTicks theirTicks movingTicks wallTicks stuckTicks flips chips instantBack instantFore".split()
        }
        counters.update(
            margin=counters["ownTicks"] - counters["theirTicks"],
            gf=int((col("goal") > 0).sum()),
            ga=int((col("goal") < 0).sum()),
            reward=round(float(reward(s).sum(dtype="f8")), 5),
        )
        return counters

    first = y[:, 0, F("first25")]
    picks = y[rows, applied, F("first25")]
    return dict(
        n=len(rows),
        free=int(y[:, 0, F("freeBefore")].sum()),
        added=int((picks > first).sum()),
        lost=int((picks < first).sum()),
        possible=int((y[:, :N, F("first25")].max(1) > first).sum()),
        choices=np.bincount(actions, minlength=N).tolist(),
        changed=int(np.count_nonzero(altered)),
        inputs=int(altered.sum()),
        original=totals(0),
        chosen=totals(applied),
        repeat=totals(-1),
    )


def qualifies(score):
    a = score["chosen"]
    return (
        score["n"] >= 100
        and score["changed"] >= 25
        and all(
            a["first25"] > b["first25"]
            and a["first50"] >= b["first50"]
            and a["margin"] > b["margin"]
            and a["movingTicks"] > b["movingTicks"]
            and a["flips"] <= b["flips"]
            and a["ga"] <= b["ga"]
            and a["gf"] - a["ga"] >= b["gf"] - b["ga"]
            for b in (score["original"], score["repeat"])
        )
    )


def key(stats):
    # On out-of-fold training predictions prefer all-around improvements,
    # then the more conservative gain in successful first claims, then reward.
    a = stats["chosen"]
    return (
        qualifies(stats),
        min(a["first25"] - stats[k]["first25"] for k in ("original", "repeat")),
        a["reward"],
        -a["flips"],
    )


def fit(q, learn, view, steps, count, device):
    x, u = features(q["x"], view)
    y = targets(q["scores"], q["poses"])
    y[q["changes"][:, :N] == 0] = 0
    v = [torch.as_tensor(a, device=device) for a in (x, u, y, q["route"][:, 0], learn)]
    lesson = rating.Lesson(*v, SEED)
    lesson.config["width"] = WIDTH
    return lesson.fit(count, steps)


def filter_rows(q, mask):
    return {k: v[mask] for k, v in q.items()}


def candidates(q, device, short):
    games = q["route"][:, 0]
    if np.any(games % 7 == 0):
        raise ValueError("A reserved game entered selection")
    fold = np.zeros(len(games), int)
    for i, g in enumerate(np.random.default_rng(SEED + 2).permutation(np.unique(games))):
        fold[games == g] = i % FOLDS
    if short:
        # Smoke checks on a few fitting games. Never use these results as a selection.
        fit(q, np.ones(len(games), bool), "crossing", 3, 2, device)
        return []
    if len(np.unique(games)) != 30:
        raise ValueError("Missing training games")
    reports = []
    for view, steps in product(REPRESENTATIONS, STEPS):
        picks = np.zeros((len(RISKS), len(games)), "i4")
        for i in range(FOLDS):
            model = fit(q, fold != i, view, steps, COUNT, device)
            choose = model.rate()[:, fold == i].cpu()
            for k, params in enumerate(RISKS):
                picks[k, fold == i] = rating.choices(choose, *params)[0].numpy()
        for par, moves in zip(RISKS, picks, strict=True):
            c = card(q, moves)
            reports.append(dict(view=view, steps=steps, threshold=par[0], penalty=par[1], result=c))
            print(view, steps, par, c["changed"], c["added"], c["lost"], qualifies(c), flush=True)
    return reports


def read(data, cfg):
    if (
        cfg.get("version") != VERSION
        or not cfg.get("passed")
        or cfg["practice"]["partial"]
        or cfg["practice"]["models"][2] != recount.BOTH_ENDS
        or cfg["view"] not in REPRESENTATIONS
        or cfg["count"] != COUNT
        or (cfg["threshold"], cfg["penalty"]) not in RISKS
        or cfg["steps"] not in STEPS
    ):
        raise ValueError("Need complete practice and a verified choice")
    apply = rating.unpack(data, TAG, cfg)
    return lambda x: int(apply(*features(x[None], cfg["view"]))[0].item())


def train(a):
    q, terms = dataset(a.source, a.folder, a.preview)
    game = q["route"][:, 0]
    fit_mask = game % 7 != 0
    print(terms, flush=True)
    validation = candidates(filter_rows(q, fit_mask), a.device, a.preview)
    if a.preview:
        print("checked partial training only", int(fit_mask.sum()))
        return
    win = max(validation, key=lambda x: key(x["result"]))
    view = win["view"]
    if set(game[~fit_mask]) != {7, 14, 21, 28, 35}:
        raise ValueError("Missing check games")
    net = fit(q, fit_mask, view, win["steps"], COUNT, a.device)
    cfg = dict(
        version=VERSION,
        config=net.config,
        count=COUNT,
        seed=SEED,
        practice=terms,
        **{k: win[k] for k in ("view", "steps", "threshold", "penalty")},
    )
    pred = net.rate()
    moved = rating.choices(pred, cfg["threshold"], cfg["penalty"])[0].cpu().numpy()
    params = net.pack(TAG)
    if not all(np.isfinite(v).all() for v in params.values()):
        raise ValueError("Invalid weights")
    cpu = rating.unpack(params, TAG, cfg)
    if not np.array_equal(cpu(*features(q["x"], view))[0].numpy(), moved):
        raise ValueError("Choices changed on CPU")
    results = {}
    for name, mask in (
        ("fitted", fit_mask),
        ("check", ~fit_mask),
        ("boards", ~fit_mask & q["board"]),
        ("open", ~fit_mask & ~q["board"]),
    ):
        results[name] = card(filter_rows(q, mask), moved[mask])
    cfg["passed"] = qualifies(results["check"])
    if cfg["passed"]:
        policy = read(params, cfg)
        if [policy(x) for x in q["x"][~fit_mask]] != moved[~fit_mask].tolist():
            raise ValueError("Single-player inference disagrees")
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(meta=cfg, validation=validation, results=results), f, allow_nan=False, indent=2)
    if cfg["passed"]:
        with a.player.open("xb") as f:
            np.savez_compressed(
                f, **params, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )
    print(view, cfg["threshold"], cfg["steps"], cfg["passed"], results["check"]["chosen"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "folder", "report", "player"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--preview", action="store_true")
    torch.set_num_threads(1)
    train(p.parse_args())
