"""Calibrate short release and recovery decisions against real interventions.
Both the passive forecasts and the intervention fit see training games only.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from . import actor, mind, battle
from .forks import DELTAS, CURVE
from research.mentor import student


def read(z, meta):
    cfg = meta["forecast"]
    models = []
    for n in range(cfg["ensemble"]):
        model = battle.Forecast(**cfg["cfg"])
        model.load_state_dict({k: torch.from_numpy(z[f"v.value{n}." + k]) for k in model.state_dict()})
        models.append(model.eval())
    return models, z["v.mu"], z["v.sd"], meta


def load(source):
    with np.load(source, allow_pickle=False) as f:
        cfg = json.loads(f["about"].tobytes())
        return read({"v." + k: f[k] for k in f if k != "about"}, dict(forecast=cfg))


def intentions(o, priors, orders):
    rows = len(o)
    options = np.repeat(orders[:, None], len(DELTAS), axis=1)
    sign = np.stack([np.ones(rows, "f"), o[:, 10]], 1)
    raw = options[:, :, 6:8] + DELTAS * sign[:, None, :] * CURVE[0]
    a = priors[:, None, 6:8]
    options[:, :, 6:8] = np.clip(
        a + np.clip(raw - a, -student.LIMIT[1:], student.LIMIT[1:]), student.LO[1:], student.HI[1:]
    )
    options[:, 0] = orders
    return options


def late(o):
    body, _, v = mind.relative(o)
    toward = battle.unit(o[:, 33:35] - body)
    lead = battle.dot(body, toward)
    danger = (battle.dot(v, toward) / 4 + 0.3).clip(0.35, 1.0)
    return (0.57 + 0.70 * lead).clip(0, 1) * danger


def estimate(trained, x, o, prior, order, belief, spin):
    models, mu, sd, meta = trained

    def copies(c):
        return np.repeat(c, len(DELTAS), axis=0)

    try_all = intentions(o, prior, order)
    arm = battle.cues(copies(o), copies(prior), try_all.reshape(-1, 8), copies(belief), copies(spin))
    q = np.column_stack([copies(x), arm])
    inp = torch.from_numpy(((q - mu) / sd).clip(-6, 6))
    pred = torch.stack(
        [m(inp).sigmoid().reshape(len(q) // len(DELTAS), len(DELTAS), 33) for m in models], dim=1
    )
    return pred.numpy()


def value(pred, attack, urgency):
    # Rows cover the next 0.13, 0.37 and 0.70 s. Prefer the next useful touch.
    # Reaching for a free puck should not be worth more than coming out with it.
    us = attack[:, None, None]
    last = urgency[:, None, None] * (1 - us)
    w = np.array([0.18, 0.36, 0.46], "f")
    u = pred[..., :27].reshape(*pred.shape[:-1], 3, 9)
    own, rival, moving, caught, jam, safe, near, far, stuck = np.moveaxis(
        (u * w[:, None]).sum(-2), -1, 0
    )
    tap, clear, pinned, second, kept, beat = np.moveaxis(pred[..., 27:], -1, 0)
    gain = (
        1.10 * own
        + 0.67 * moving
        - 0.99 * rival
        + 0.25 * caught
        - 0.29 * jam
        + 0.18 * near
        - 0.18 * far
        - 0.31 * stuck
    )
    finish = 0.20 * second - 0.19 * pinned + 0.65 * kept - 0.52 * beat
    return (
        gain
        + finish
        + (0.11 + 0.16 * last) * tap
        + (0.30 + 0.62 * last) * (1.0 - us) * clear
        + 0.14 * last * safe
    )


def utility(q, attack):
    (
        own,
        other,
        run,
        push,
        move,
        poke,
        tap,
        clear,
        urgent,
        breakaway,
        again,
        jam,
        pin,
        gap,
        depth,
        late,
        away,
        goal,
        n,
    ) = np.moveaxis(q, -1, 0)
    attack = attack[:, None]
    return (
        1.04 * own / n
        - 0.78 * other / n
        + 0.61 * move / n
        + 0.19 * again
        + 0.18 * late
        - 0.18 * push / n
        - 0.32 * pin / n
        - 0.23 * jam / n
        + 0.45 * (run >= 50)
        + 0.15 * (run >= 25)
        + 0.22 * run / n
        - 0.35 * breakaway / n
        + (1 - attack) * (0.15 * poke + 0.25 * clear + 0.37 * urgent + 0.06 * tap)
        + 0.02 * np.clip(depth, -2.0, 2.0)
        + 2 * goal
    )


def samples(folders, reader):
    for folder in folders:
        for p in sorted(folder.glob("play-*/labels.npz")):
            try:
                with np.load(p, allow_pickle=False) as z:
                    d = dict(z)
            except (EOFError, ValueError):
                if p.stat().st_size == 0:
                    continue
                raise
            t = int(d["at"])
            if t < 0:
                continue
            g = int(d["game"])
            if g < 1 or g > 40 or g % 8 == 0 or not np.array_equal(d["options"], DELTAS):
                raise ValueError("Incorrect lessons")
            o = d["obs"]
            if t < 1 or o.shape[1] != t + 1:
                raise ValueError("Need a challenge history")
            one = mind.past(o, 1)
            three = mind.past(o, 3)
            model, mu, sd, _ = reader
            x = mind.perception(o, one, three)
            y = mind.summary(model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))[0])[:, -1].numpy()
            old = d["orders"][:, -2]
            here = o[:, -1]
            scene = actor.scene(here, one[:, -1], three[:, -1], y, old)
            spin = actor.turnrate(here, one[:, -1], three[:, -1])[:, 0]
            yield (
                scene,
                here,
                old,
                d["orders"][:, -1],
                y,
                spin,
                d["attack"].astype("f"),
                d["values"],
                np.full(len(o), g),
            )


def report(values, reward, played, mask):
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return
    chosen = values.mean(1).argmax(-1)
    base = reward[rows, 0]
    out = reward[rows, chosen[rows]]
    quality = played[rows, chosen[rows]] - played[rows, 0]
    mean = np.mean(out - base)
    sig = np.std(out - base) / np.sqrt(len(rows))
    print(
        "n",
        len(base),
        "choice",
        np.bincount(chosen[rows], minlength=5),
        "gain",
        round(mean, 4),
        round(sig, 4),
        "agreements",
        int(np.sum(out > base + 0.01)),
        int(np.sum(out < base - 0.01)),
        "ticks",
        quality[:, [0, 1, 2, 4, 5, 7, 8]].sum(0).astype(int),
        flush=True,
    )


@torch.inference_mode()
def audit(a):
    torch.set_num_threads(1)
    groups = list(samples(a.folders, mind.load(a.reader)))
    x, o, pri, order, y, spin, attack, q, games = (np.concatenate(f) for f in zip(*groups))
    pred = estimate(load(a.forecast), x, o, pri, order, y, spin)
    cost = utility(q, attack)
    risk = late(o)
    values = value(pred, attack, risk)
    for k in [0, 1]:
        mask = attack == k
        print(
            "attack",
            k,
            "moves",
            mask.sum(),
            "potential",
            round(float((cost[mask].max(1) - cost[mask, 0]).mean()), 3),
        )
        report(values, cost, q, mask)
        report(-values, cost, q, mask)
        print(
            "fixed",
            np.round((cost[mask] - cost[mask, :1]).mean(0), 3),
            "held",
            np.sum(q[mask, :, 2] >= 50, axis=0),
            flush=True,
        )
    if a.dest:
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f,
                games=games,
                x=x,
                o=o,
                pri=pri,
                order=order,
                belief=y,
                spin=spin,
                pred=pred,
                values=values,
                attack=attack,
                real=q,
                cost=cost,
                urgency=risk,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reader", "forecast"):
        p.add_argument(k, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--dest", type=Path)
    audit(p.parse_args())
