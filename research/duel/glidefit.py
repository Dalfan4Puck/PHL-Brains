"""Learn the wrist's effect on carrying speed, reach and the next touch, on paired resets."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from phl_brains.ctu import geometry as g
from research.mentor import student
from . import available, crossing, deflect, glide, reach, returnstroke, run, trajectory

VERSION = "in-stride-1"
MORE = glide.EXTRA + ["frozen"]
UNITS = np.array([4.0, 2.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 1.0], "f")


def train_labels(view, seat, y, reference):
    target = trajectory.truth(view, seat, y[..., : len(deflect.FIELDS)], reference)
    after = y[..., [glide.FIELDS.index(k) for k in MORE]] / UNITS
    # Avoid giving one long rebound undue influence over the absolute distance error.
    after = after.clip(-1, 1.5)
    return np.concatenate([target, after[:, : deflect.N] - after[:, reference, None]], -1)


@torch.inference_mode()
def encode(o, last, old, ask, response):
    """In the skating frame, estimate where the blade must meet the moving puck."""
    x, k, plans, forecast = trajectory.encode(o, old, ask, response, poses=True)
    valid = crossing.feasible(last, old, plans)
    hand = student.flip(o[:, 10])
    side = hand[:, :2]
    momentum = (old - last) * hand / student.LIMIT
    p = o[:, 15:17] * side
    slip = (o[:, 19:21] - o[:, 3:5]) * side
    forward = trajectory.normalized(p)
    out = (slip * forward).sum(1)
    across = slip[:, 0] * forward[:, 1] - slip[:, 1] * forward[:, 0]
    times = np.array([0.10, 0.20, 0.30], "f")
    coast = p[:, None] + times[None, :, None] * slip[:, None]
    projected = g.length(coast)
    # Estimate relative motion at the third request. The model never sees
    # the later recorded recovery action, touchdown or end of possession.
    rel = forecast[..., :2] - forecast[..., 3:5]
    rate = (rel[:, :, 2] - rel[:, :, 0]) / 0.07
    end = rel[:, :, 2]
    next_gap = g.length(end + 0.1 * rate)
    acceleration = (plans[:, :, 0] - old[:, None]) * hand[:, None] / student.LIMIT - momentum[:, None]
    state = np.column_stack([x, momentum, across, out, projected, coast.reshape(len(o), -1)])
    actions = np.concatenate([k, rate, end, next_gap[..., None], acceleration], -1)
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError("Invalid skating frame")
    return state.astype("f"), actions.astype("f"), plans, valid


def rank(pred, valid, minimum, penalty):
    n = deflect.N
    tags = trajectory.EVENTS + MORE
    if (
        pred.ndim != 4
        or pred.shape[2:] != (n, 12 + len(tags))
        or not np.isfinite(pred).all()
        or valid.shape != pred.shape[1:3]
        or valid.dtype != np.bool_
        or not valid[:, 0].all()
    ):
        raise ValueError("Invalid return options")
    d = {k: pred[..., 12 + j] for j, k in enumerate(tags)}
    value = (
        0.55 * d["margin"]
        + 0.38 * d["moving"]
        + 0.14 * d["speedOwn"]
        + 0.07 * d["follow"]
        - 0.22 * d["away"]
        - 0.16 * d["race"]
        - 0.09 * d["rush"]
        - 0.22 * d["hazard"]
        - 0.05 * d["slip"]
        - 0.06 * d["gap"]
        - 0.08 * d["frozen"]
        - 0.14 * d["battle"]
        - 0.15 * d["bad"]
    )
    lower = value.mean(0) - penalty * value.std(0)
    lower = np.where(valid, lower, -np.inf)
    choice = np.argmax(lower, 1)
    gain = lower[np.arange(len(choice)), choice]
    return np.where(gain > minimum, choice, 0), gain


def report(y, choice, snaps):
    def table(z, flips):
        def total(k):
            return int(z[:, glide.FIELDS.index(k)].sum())

        return dict(
            **{k: total(k) for k in ("moving", "margin", "away", "race", "rush", "hazard", "follow")},
            snaps=int(flips),
            frozen=round(
                float(
                    (z[:, glide.FIELDS.index("last")] * z[:, glide.FIELDS.index("frozen")]).sum() / 100
                ),
                4,
            ),
            gf=int((z[:, glide.FIELDS.index("ended")] > 0).sum()),
            ga=int((z[:, glide.FIELDS.index("ended")] < 0).sum()),
        )

    before, after = snaps.sum((0, 2))
    changed = choice > 0
    f = glide.FIELDS.index("margin")
    dif = y[np.arange(len(y)), choice, f] - y[:, 0, f]
    return dict(
        n=len(choice),
        changed=int(changed.sum()),
        gains=int((dif > 0).sum()),
        losses=int((dif < 0).sum()),
        ordinary=table(y[:, 0], before),
        repeat=table(y[:, -1], before),
        selected=table(y[np.arange(len(y)), choice], after),
        returnSnaps=snaps[:, :, 3:].sum((0, 2)).tolist(),
    )


def approve(card, require_smooth):
    after = card["selected"]
    if card["changed"] < 10:
        return False
    for tag in ("ordinary", "repeat"):
        parent = card[tag]
        if (
            after["margin"] <= parent["margin"]
            or after["moving"] <= parent["moving"]
            or after["gf"] - after["ga"] < parent["gf"] - parent["ga"]
            or after["away"] > parent["away"]
            or after["race"] > parent["race"]
            or (require_smooth and after["snaps"] > parent["snaps"])
        ):
            return False
    return True


def train(a):
    q, y, spec = trajectory.gather(a.source, a.folder, a.preview, open_carry=True)
    with np.load(a.source, allow_pickle=False) as f, np.load(a.history, allow_pickle=False) as h:
        if h["contact"].item() != spec["source"]:
            raise ValueError("Wrong historical actions")
        prior = h["previous"][q["indices"]]
        base = h["base"].item()
        belief = f["pred"][q["indices"]]
    if not glide.active(q["raw"], belief).all() or (q["tick"] % 3 != 0).any() or (q["tick"] < 3).any():
        raise ValueError("Approaches do not match this cue")
    groups = q["route"][:, 0]
    training = groups % 7 != 0
    if not a.preview and set(groups[~training]) != {7, 14, 21, 28, 35}:
        raise ValueError("Need all practice checks")
    print("repeats", spec, flush=True)
    response = reach.load_motion(a.motion, "cpu")
    decisions = q["keys"][np.arange(len(groups)), 0, q["seat"]]
    inputs = []
    for start in range(0, len(groups), 160):
        z = slice(start, start + 160)
        inputs.append(encode(q["raw"][z], prior[z], q["prior"][z], decisions[z], response))
    x, u, _, valid = [np.concatenate(v) for v in zip(*inputs, strict=True)]
    targets = train_labels(q["raw"], q["seat"], y, 0)
    repeat = train_labels(q["raw"], q["seat"], y, -1)
    cfg, params, ensemble = trajectory.fit(x, u, (targets + repeat) * 0.5, groups, training, a)
    chosen, values = rank(ensemble, valid, a.minimum, a.penalty)
    motion = available.snap(q, prior, chosen, y)
    cards = {}
    okay = False
    for label, mask in (("fit", training), ("check", ~training)):
        if not mask.any():
            continue
        assessment = report(y[mask], chosen[mask], motion[mask])
        paths = [trajectory.assess(t[mask], ensemble.mean(0)[mask]) for t in (targets, repeat)]
        assessment["paths"] = paths
        assessment["forecast"] = all(map(trajectory.passed, paths))
        assessment["fastReturn"] = approve(assessment, True)
        assessment["wrongRead"] = int((mask & (q["who"] != 1)).sum())
        cards[label] = assessment
        print(
            label,
            assessment["n"],
            assessment["changed"],
            assessment["forecast"],
            assessment["fastReturn"],
            flush=True,
        )
        for tag in ("ordinary", "selected", "repeat"):
            print(tag, assessment[tag], flush=True)
        if label == "check":
            okay = bool(assessment["forecast"] and approve(assessment, False))
    settings = dict(
        version=VERSION,
        count=a.count,
        steps=a.steps,
        seed=a.seed,
        practice=spec,
        motion=run.digest(a.motion),
        history=run.digest(a.history),
        base=base,
        minimum=a.minimum,
        penalty=a.penalty,
        config=cfg,
        actions=deflect.ACTIONS.tolist(),
        mechanics=okay,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(settings=settings, checks=cards), f, allow_nan=False, indent=2)
    if not a.preview and chosen.any():
        limited = chosen > 0
        # Record the physical follow-up even for an unsupported policy.
        # Rejected settings cannot be attached to a player.
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **params, stridecfg=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
            )
        info = dict(
            kind="open", player=run.digest(a.out), available=len(chosen), check=int((~training).sum())
        )
        returnstroke.prepare_subset(
            a.source, a.history, q["indices"][limited], chosen[limited], info, a.subset
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in "source folder history motion report out subset".split():
        p.add_argument(name, type=Path)
    p.add_argument("--minimum", type=float, default=0.115)
    p.add_argument("--penalty", type=float, default=0.67)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--steps", type=int, default=1050)
    p.add_argument("--seed", type=int, default=326717)
    p.add_argument("--device", default="cpu")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args)
