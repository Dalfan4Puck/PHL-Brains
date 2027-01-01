"""Teach a longer wrist outcome using forecasts from games outside each lesson."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import (
    crossing,
    deflect,
    glidefit,
    horizon,
    outlook,
    pool,
    reach,
    remember,
    run,
    strikepath,
    trajectory,
)

VERSION = "next-second-1"


def forecast_labels(view, seat, scores, values):
    if values.shape != scores.shape[:2] + (2,) or values.shape[1] != deflect.N + 1:
        raise ValueError("Need both forecast clocks for each action and both repeats")
    target = []
    for ref in (0, -1):
        short = glidefit.train_labels(view, seat, scores, ref)
        extra = values[:, : deflect.N] - values[:, ref, None]
        target.append(np.concatenate((short, extra), -1))
    y = (target[0] + target[1]) * 0.5
    # The parent action compared to itself should have no advantage.
    y[:, 0] = 0.0
    return y, target


def screen(card, values, keys):
    rows = np.arange(len(values))
    for tag, idx in (("chosen", keys), ("original", 0), ("repeat", -1)):
        after = values[rows, idx]
        card[tag].update(
            forecastOwn=float(after[:, 0].sum(dtype="f8")),
            forecastOpponent=float(after[:, 1].sum(dtype="f8")),
            forecastMargin=float(horizon.margin(after).sum(dtype="f8")),
        )
    return card


def qualified(card, seat):
    return remember.passed(card, seat) and all(
        card["chosen"]["forecastMargin"] > card[k]["forecastMargin"] for k in ("original", "repeat")
    )


def train(a):
    q, (y, _), meta = remember.fetch(a)
    games = q["route"][:, 0]
    if set(games) != set(pool.GROUPS["learn"]):
        raise ValueError("Missing practice games")
    fit, hold = horizon.fold(games)
    print("Decisions", meta, int(hold.sum()), flush=True)
    values = outlook.values(a.teachers, a.diagnostic, q, y, a.device)
    labels, repeats = forecast_labels(q["raw"], q["seat"], y, values)
    order = q["keys"][np.arange(len(games)), 0, q["seat"]]
    response = reach.load_motion(a.motion, "cpu")
    x, k, _, valid, previous, uncertain, state = crossing.inputs(a, q, order, response, aligned=True)
    config, params, pred = trajectory.fit(x, k, labels, games, fit, a)
    seat = remember.role(q["pred"])
    urgent = trajectory.behind(q["raw"]) & (seat == "defender")
    idx, gain = remember.rank(pred, valid, urgent, a.minimum, a.penalty, longer=True)
    snaps = remember.choices(q, previous, idx, y)
    metrics = [trajectory.assess(t[hold], pred.mean(0)[hold]) for t in repeats]
    forecast = all(trajectory.passed(m) for m in metrics)
    by = {}
    for label, subset in (("fit", fit), ("check", hold)):
        by[label] = {}
        for i, role in enumerate(strikepath.ROLES):
            mask = subset & (seat == role)
            card = remember.table(y[mask], idx[mask], urgent[mask], snaps[mask])
            screen(card, values[mask], idx[mask])
            card["misread"] = int((mask & (q["who"] != i + 1) & (idx > 0)).sum())
            card["uncertain"] = int((mask & uncertain & (idx > 0)).sum())
            card["accepted"] = forecast and qualified(card, role)
            by[label][role] = card
            print(
                label,
                role,
                card["n"],
                card["changed"],
                card["accepted"],
                *[
                    [
                        round(card[t][k], 3)
                        for k in (
                            "forecastMargin",
                            "lateMargin",
                            "moving",
                            "race",
                            "beatenClear",
                            "danger",
                            "reversals",
                            "ga",
                        )
                    ]
                    for t in ("original", "chosen", "repeat")
                ],
                flush=True,
            )
    cards = by["check"]
    roles = [r for r in strikepath.ROLES if cards[r]["accepted"]]
    cfg = dict(
        version=VERSION,
        config=config,
        practice=meta,
        minimum=a.minimum,
        penalty=a.penalty,
        steps=a.steps,
        seed=a.seed,
        count=a.count,
        motion=run.digest(a.motion),
        actions=deflect.ACTIONS.tolist(),
        roles=roles,
        forecast=forecast,
        lesson="restored",
        criteria=cards,
        teachers=run.digest(a.teachers),
        diagnostic=run.digest(a.diagnostic),
        **state,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(settings=cfg, paths=metrics, scores=by), f, indent=2, allow_nan=False)
    if roles:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **params, travelcfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )
    if a.choices is not None:
        # Local audit for comparing played inputs at the same decision.
        with a.choices.open("xb") as f:
            np.savez_compressed(
                f,
                idx=idx,
                gain=gain,
                held=hold,
                index=q["indices"],
                role=seat,
                report=run.digest(a.report),
            )
    print("Eligible", roles, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "source folder history ages motion other teachers diagnostic report out".split():
        p.add_argument(k, type=Path)
    p.add_argument("--choices", type=Path)
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    p.set_defaults(steps=1200, count=5, minimum=0.108, penalty=0.63, seed=472518)
    train(p.parse_args())
