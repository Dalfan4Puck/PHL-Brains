"""Improve a backcheck using feedback about how much room the carrier has left."""

from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np
import torch
from phl_brains.ctu import score, geometry as g
from . import contrast, rally, sparfilm

SPAN = np.array([20, 40, 75])
START = 18


def active(x):
    # In spar.handed, the tail gives the estimated distances and rates of the
    # rush. Only the skater's own delayed estimate of who leads can enter here.
    return (
        (x[..., 2] >= 0.45)
        & (x[..., 1] < 0.30)
        & (x[..., 29] < 1.35)
        & (x[..., -14] * 4 > 2.1)
        & (x[..., -14] * 4 < 10)
        & (x[..., -10] * 4 > -1.1)
        & (x[..., -9] * 8 > 1.2)
    )


def exposed(b, puck, owner, k):
    """Penalty in the physical trace. No call to this function during inference."""
    i = k * 5
    j = 5 - i
    me = g.flat(b[:, i, 4:7])
    them = g.flat(b[:, j, 4:7])
    p = g.flat(puck[:, :3])
    v = g.flat(b[:, i, 11:14])
    w = g.flat(b[:, j, 11:14])
    towards = g.unit(np.array([0, (1 if k else -1) * g.NET]) - them)
    lead = ((them - me) * towards).sum(-1)
    pace = (w * towards).sum(-1)
    other = g.flat(puck[:, 3:6])
    # Predict remaining gap after 0.2 s of coasting. A player carrying the
    # puck can decelerate or change line. Grade it again at every horizon.
    eta = p - me + 0.20 * (0.7 * w + 0.3 * other - v)
    body = (g.length(eta) - 2.45).clip(0, 5.5)
    blade = (g.length(g.flat(g.blade(b[:, i])[0]) - p) - 0.36).clip(0, 4.5)
    opening = np.minimum(body, blade)
    backing = (lead + 0.65).clip(0, 4.0)
    fast = (pace / 5).clip(0, 1)
    risk = (0.30 + 0.70 * fast) * (0.17 * opening + 0.05 * blade + 0.08 * backing)
    jam = (g.length(them - me) < 1.40) & (g.length(v) < 1.65)
    return ((owner == j) * risk + 0.095 * jam).astype("f")


def outcomes(cost, reward, starts):
    """Accumulate real tick rewards. A goal ends the shift and removes future costs."""
    end = np.minimum(starts[:, None] + SPAN, len(cost))
    total = np.r_[0.0, np.cumsum(reward, dtype=float)]
    value = total[end] - total[starts, None]
    # Baseline subtraction uses only the pre-action position, never the result
    # of the first sampled action. At frame zero the baseline is constant.
    before = np.where(starts > 0, cost[starts - 1], 0.0)
    return (value + before[:, None] - cost[end - 1]).astype("f")


class Line(contrast.Panel):
    def decide(self, x, allowed):
        if not bool(active(x)[0]):
            return torch.zeros((1, contrast.COUNT), device=x.device)
        return super().decide(x, [*allowed[:2], False])


def restore(cfg):
    if (
        cfg["mode"] != "both"
        or not 1 <= cfg["voters"] <= 8
        or not 0 <= cfg["threshold"] <= 1
        or cfg["horizons"] != SPAN.tolist()
    ):
        raise ValueError("Unknown backcheck")
    return Line(cfg["voters"], cfg["threshold"])


def extract(root, begin, stop, *, selector=active, grade=None, trajectory=None):
    if trajectory is not None and grade is not None:
        raise ValueError("Choose a single measurement")
    z, spec, misses = contrast.records(root, begin, stop)
    # Range matching is by the random start seed and full source tuple. A
    # worker runs one shot for each setting, with both seats on shared shifts.
    left = 0
    refs = {}
    for row, end in zip(z["who"], np.flatnonzero(z["end"]), strict=True):
        key = tuple(row)
        if key in refs:
            raise ValueError("Nonunique decision source")
        refs[key] = slice(left, end + 1)
        left = end + 1
    keep = np.zeros(len(z["x"]), bool)
    y = np.zeros((len(keep), trajectory.width), "f") if trajectory is not None else np.zeros_like(z["y"])
    used = set()
    tally = Counter(missing=misses)
    for path in sorted(root.glob("worker-*/samples/*.npz")):
        if not begin <= int(path.stem.split("-")[0]) < stop:
            continue
        with np.load(path, allow_pickle=False) as f:
            major = int(f["opening"][2] // 5)
            if major not in (0, 1):
                raise ValueError("Invalid seat")
            key = tuple(f["route"]) + tuple(f["opening"][:2]) + (major,)
            rows = []
            for seat in (0, 1):
                decision = f["decision_" + str(seat)]
                if not len(decision):
                    continue
                key2 = (*key, seat)
                if key2 not in refs or key2 in used:
                    raise ValueError("Missing or duplicate trial")
                used.add(key2)
                group = refs[key2]
                if len(decision) != group.stop - group.start:
                    raise ValueError("Decision clock")
                choose = selector(z["x"][group]) & (decision <= spec["steps"] - 23)
                if choose.any():
                    rows.append((seat, decision[choose], np.flatnonzero(choose) + group.start))
            tally["tapes"] += 1
            if not rows:
                continue
            stage = sparfilm.decode(f)
            delta, step, result = rally.measure(stage, spec.get("credit", "poke"))
            if not np.array_equal(result, f["results"]):
                raise ValueError("Divergent physics")
            raw = f["ticks"]
            b, h = score.samples(stage.frames, raw)
            puck = raw[:, 4:10]
            owner = score.custody(puck, b, h)
            for k, decision, loc in rows:
                acts = f["read_" + str(k)][decision, 93:96]
                if not np.array_equal(acts, z["act"][loc]):
                    raise ValueError("Decision differs from recorded input")
                positions = step[decision]
                if trajectory is not None:
                    y[loc] = trajectory.measure(
                        stage, b, h, puck, owner, k, positions, decision, z["x"][loc], int(raw[-1, 11])
                    )
                elif grade is None:
                    cost = exposed(b, puck, owner, k)
                    y[loc] = outcomes(cost, delta * (1 - 2 * k), positions)
                else:
                    y[loc] = grade(b, h, puck, owner, k, positions, int(raw[-1, 11]))
                keep[loc] = True
                tally["selected_seats"] += 1
    tally.update(seat_traces=len(used), without_tape=len(refs) - len(used), eligible=int(keep.sum()))
    if not keep.any():
        raise ValueError("No decisions")
    samples = {k: z[k][keep] for k in ("x", "act", "scores", "mask", "game", "y")}
    samples["base"] = samples.pop("y")
    samples["y"] = y[keep]
    samples["who"] = np.empty((tally["selected_seats"], 0))
    return samples, spec, dict(tally)


@torch.inference_mode()
def report(net, plain, z, device):
    x, act, mask, games, y, p, d = contrast.tensors(z, device)
    draws = [model(net.features(x)) for model in net.fits]
    effects = torch.stack([v for _, v in draws])
    allowed = mask.clone()
    allowed[:, 2] = False
    choices = contrast.recommend(contrast.scalar(effects), allowed, net.threshold)
    selected = choices.cpu().numpy() != 0

    def evaluate(models, target):
        base = torch.stack([u for u, _ in models]).mean(0)
        values = torch.stack([q for _, q in models]).mean(0)
        estimated = contrast.estimate(values, base, d, p, act, target, choices, games)
        a = {k: v.cpu().numpy() for k, v in estimated.items()}
        return dict(
            total=contrast.summarize(a, selected),
            lateral=contrast.summarize(a, selected & (a["group"] == 0)),
            drive=contrast.summarize(a, selected & (a["group"] == 1)),
            beaten=contrast.summarize(
                a, selected & (z["x"][:, -10] * 4 > 0.65) & (z["x"][:, -9] * 8 > 2.7)
            ),
        )

    measured = evaluate(draws, y)
    ordinary = evaluate(
        [m(plain.features(x)) for m in plain.fits], torch.as_tensor(z["base"], device=device)
    )
    run = all(
        metric["total"]["supported"] >= 250 and metric["total"].get("corrected", 0) > 0
        for metric in [measured, ordinary]
    )
    return dict(closing=measured, reward=ordinary, try_in_practice=run)


def train(a, read_examples=extract):
    if not START < a.updates < a.through:
        raise ValueError("Reserve later decisions")
    torch.manual_seed(a.seed)
    z, settings, counts = read_examples(a.root, START, a.updates)
    print(counts, flush=True)
    meta = {
        **settings,
        "algorithm": "breakup-1",
        "voters": 4,
        "threshold": 0.010,
        "breakup_seed": a.seed,
        "epochs": a.epochs,
        "horizons": SPAN.tolist(),
    }
    net = contrast.fit(z, restore(meta).to(a.device), a.device, a.epochs)
    plain = contrast.fit(
        {**z, "y": z["base"]}, contrast.Panel(4, meta["threshold"]).to(a.device), a.device, a.epochs
    )
    later, spec, valid = read_examples(a.root, a.updates, a.through)
    if spec != {**settings, "trained": a.through}:
        raise ValueError("Mismatched practice")
    data = report(net, plain, later, a.device)
    data.update(train=counts, check=valid, settings=meta, through=a.through)
    print(data, flush=True)
    with a.report.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    if data["try_in_practice"] and not a.preview:
        rally.save(a.player, net, meta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "player", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--through", type=int, required=True)
    p.add_argument("--seed", type=int, default=982155)
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--preview", action="store_true")
    train(p.parse_args())
