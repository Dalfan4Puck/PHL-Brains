"""From the last 0.2 seconds of a touch, teach who can play the next second.

This is a teacher. Its snapshots use both blades on completed practice ice.
The online wrist never receives a future snapshot or the true opponent blade.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from phl_brains.ctu import geometry as g, score
from . import data, pool, rating, review, run

STEPS = 1260
BAG = 3
SEED = 145025
VERSION = "after-touch-1"


def inputs(p, side):
    """Each row has puck x,y,z,vx,vy,vz and the two blade centers at three instants."""
    if (
        p.shape != (len(p), 3, 12)
        or not np.isfinite(p).all()
        or side.shape != (len(p),)
        or not np.isin(side, (0, 1)).all()
    ):
        raise ValueError("Expected the puck and two blades on the same clock")
    sign = np.where(side, -1, 1).astype("f")
    axis = np.stack((sign, np.ones_like(sign), sign), 1)[:, None, :]
    point, v, a, b = [x * axis for x in np.split(p.astype("f"), 4, axis=2)]

    def length(x):
        return np.linalg.norm(x, axis=-1, keepdims=True)

    def tip(x):
        z = x - point
        r = length(z)
        velocity = (x[:, 1:] - x[:, :-1]) * 10
        approach = ((v[:, 1:] - velocity) * z[:, 1:]).sum(-1) / r[:, 1:, 0].clip(0.12)
        future = length(z[:, 1:] + (velocity - v[:, 1:]) * 0.1)
        return [
            z.clip(-5, 5),
            z / r.clip(0.15),
            r.clip(0, 5),
            np.log1p(r),
            np.exp(-r * 2.5),
            velocity / 12,
            approach / 10,
            future.clip(0, 4),
        ]

    blocks = [
        point[:, -1] / np.array([25, 1, 50], "f"),
        v / 10,
        point[:, :, 1:2],
        length(v) / 10,
        length(a - b).clip(0, 6),
        *tip(a),
        *tip(b),
    ]
    return np.hstack([x.reshape(len(x), -1) for x in blocks]).astype("f")


def shares(tape, end, start, stop):
    """Exclusive end is at the snapshot. Future starts with the next physics tick."""
    a, b = end + start, end + stop
    if np.min(a) < 0 or np.max(b) > len(tape) or stop <= start:
        raise ValueError("Control window extends beyond a shift")
    c = np.r_[0, tape.astype(int).cumsum()]
    return (c[b] - c[a]) / (stop - start)


def block(z):
    coords = z["coord"]
    if not np.isin(coords[:, 0], pool.GROUPS["learn"]).all():
        raise ValueError("Cannot use development games")
    data.collate(z)
    tc = z["tcuts"]
    base = z["trace"][:, 0]
    disks, bodies = z["disk"][:, 4:10], z["rig"]
    cuts = z["cuts"][::2] // 2
    if len(disks) != cuts[-1] or len(bodies) != cuts[-1]:
        raise ValueError("Missing practice frames")
    # All relevant samples and future spans stay inside a single shift.
    rows = []
    for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        for side in (0, 1):
            i = 2 * j + side
            clock = np.arange(6, b - a - 30 + 1, 3)
            if not len(clock):
                continue
            when = data.CLOCK[clock]
            if (when + 100 > tc[i + 1] - tc[i]).any():
                raise ValueError("Unmatched clocks")
            sample = a + clock[:, None] + np.array([-6, -3, 0])[None, :]
            points = np.concatenate(
                [
                    disks[sample],
                    g.blade(bodies[sample, 5 * side])[0],
                    g.blade(bodies[sample, 5 * (1 - side)])[0],
                ],
                axis=-1,
            )
            windows = [
                np.stack([shares(base[tc[r] : tc[r + 1]], when, lo, hi) for r in (i, i ^ 1)], 1)
                for lo, hi in ((-10, 0), (0, 100))
            ]
            rows.append((points, np.full(len(clock), side), np.full(len(clock), coords[i, 0]), *windows))
    if not rows:
        return None
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def gather(paths):
    rows = []
    files = sorted(p for path in paths for p in path.glob("ice-*/link-*.npz"))
    if len(files) != len(set(p.resolve() for p in files)) or not files:
        raise ValueError("Each block must appear once")
    for p in files:
        with np.load(p, allow_pickle=False) as f:
            v = block(f)
        if v is not None:
            rows.append(v)
    points, seat, games, previous, later = [np.concatenate(v) for v in zip(*rows, strict=True)]
    if set(games) != set(pool.GROUPS["learn"]):
        raise ValueError("Incomplete set of training games")
    if (previous.sum(1) > 1 + 1e-6).any() or (later.sum(1) > 1 + 1e-6).any():
        raise ValueError("Overlapping holds")
    return inputs(points, seat), games, previous.astype("f"), later.astype("f")


class Estimate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(112, 80),
            nn.SiLU(),
            nn.Linear(80, 3),
        )

    def forward(self, x):
        return self.net(x).softmax(-1)[:, :2]


def fit(x, y, train, device, *, seed=SEED, steps=STEPS, count=BAG):
    if len(x) != len(y) or train.dtype != bool or train.shape != (len(x),) or not train.any():
        raise ValueError("Need a training split")
    state = torch.as_tensor(x[train], device=device)
    target = torch.as_tensor(y[train], device=device)
    mu, sd = rating.scale(state)
    state = rating.apply(state, mu, sd)
    models = []
    for n in range(count):
        torch.manual_seed(seed + 337 * n)
        m = Estimate(x.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0024, weight_decay=0.055)
        draws = torch.randint(len(state), (steps, 192), device=device)
        for j, idx in enumerate(draws):
            if j == int(steps * 0.8):
                opt.param_groups[0]["lr"] = 0.00055
            pred = m(state[idx])
            aim = target[idx]
            loss = F.mse_loss(pred, aim) + 0.20 * F.smooth_l1_loss(
                pred[:, 0] - pred[:, 1], aim[:, 0] - aim[:, 1], beta=0.3
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        models.append(m.eval())
    return mu, sd, models


@torch.inference_mode()
def predict(model, x):
    mu, sd, models = model
    tensor = rating.apply(torch.as_tensor(x, device=mu.device), mu, sd)
    return (
        torch.cat([torch.stack([m(t) for m in models]).mean(0) for t in tensor.split(4096)])
        .cpu()
        .numpy()
    )


def fold(games, group=None):
    train = games % 7 != 0
    if group is None:
        return train, ~train
    if group not in range(5):
        raise ValueError("Unknown fold")
    check = train & (games % 5 == group)
    return train & ~check, check


def margin(x):
    return x[..., 0] - x[..., 1]


def diagnostic(actual, previous, forecast):
    out = {}
    for name, z in (("model", forecast), ("lastTenth", previous), ("even", np.zeros_like(previous))):
        out[name] = dict(
            margin=float(np.abs(margin(actual) - margin(z)).mean()), shares=float(abs(actual - z).mean())
        )
    return dict(
        n=len(actual),
        errors=out,
        passed=all(out["model"]["margin"] < out[k]["margin"] for k in ("lastTenth", "even")),
    )


def take(folder, tick, slot, source):
    """Use exactly 40 past ticks and 100 *different* future ticks for the paired test."""
    with np.load(folder / "tape.npz", allow_pickle=False) as f:
        raw = f["ticks"]
        frames = [SimpleNamespace(b=x, f=y) for x, y in zip(f["b"], f["f"], strict=True)]
    if tick < 0 or slot not in (0, 5):
        raise ValueError("Invalid seat or change")
    if len(raw) < tick + 140:
        return None
    b, h = score.samples(frames, raw)
    owner = score.custody(raw[:, 4:10], b, h)
    if review.bursts(owner == slot).tolist() != source:
        raise ValueError("Mismatched custody timeline")
    sel = tick + np.array([19, 29, 39])
    x = np.column_stack([raw[sel, 4:10], g.blade(b[sel, slot])[0], g.blade(b[sel, 5 - slot])[0]])
    z = (owner[:, None] == np.array([slot, 5 - slot])).astype("f")
    return x, z[tick + 30 : tick + 40].mean(0), z[tick + 40 : tick + 140].mean(0)


def comparison(delta, guess):
    if delta.shape != guess.shape or delta.ndim != 1 or not np.isfinite(delta + guess).all():
        raise ValueError("Wrong change comparison")
    material = np.abs(delta) > 0.050001
    won = (np.sign(delta) == np.sign(guess)) & material
    ties = (guess == 0) & material
    return dict(
        n=len(delta),
        material=int(material.sum()),
        correct=int(won.sum()),
        ties=int(ties.sum()),
        wrong=int((material & ~won & ~ties).sum()),
        total=float(delta.sum()),
        estimate=float(guess.sum()),
        error=float(abs(delta - guess).mean()),
    )


def probe(model, root, old, leg):
    q = json.loads((root / ("after" + leg + ".json")).read_bytes())
    name = "exchange" + leg
    if q["leg"] != name:
        raise ValueError("Unmatched study")
    alt = json.loads((root / "r28" / (name + "All.json")).read_bytes())["byStart"]
    xs = []
    past = []
    actual = []
    sides = []
    ids = []
    for k, r in q["plays"].items():
        i = r["seat"]
        if k in q["early"]:
            raise ValueError("Early change")
        a, b = [
            take(root / tag / k, r["tick"], i, table[k]["events"][q["role"]]["control"])
            for table, tag in ((old, "exchangeA"), (alt, name))
        ]
        if a is None or b is None:
            continue
        ids.append(k)
        for features, initial, future in (a, b):
            xs.append(features)
            past.append(initial)
            actual.append(future)
            sides.append(i // 5)
    x = inputs(np.stack(xs), np.asarray(sides))
    estimates = predict(model, x)

    def change(z):
        f = margin(np.asarray(z)).reshape(-1, 2)
        return f[:, 1] - f[:, 0]

    return dict(changed=len(q["plays"]), keys=ids), change(actual), change(past), change(estimates)


def train(args):
    x, games, last, y = gather(args.folders)
    train, hold = fold(games)
    print("Recorded", x.shape, int(train.sum()), int(hold.sum()), flush=True)
    m = fit(x, y, train, args.device)
    q = diagnostic(y[hold], last[hold], predict(m, x[hold]))
    print("Practice", q, flush=True)
    old = json.loads((args.root / "r28" / "exchangeAAll.json").read_bytes())["byStart"]
    tests = {}
    deltas = []
    for leg in ("Y", "Z"):
        note, delta, previous, estimate = probe(m, args.root, old, leg)
        deltas.append([delta, previous, estimate])
        tests[leg] = dict(note, model=comparison(delta, estimate), lastTenth=comparison(delta, previous))
        print(leg, len(delta), tests[leg]["model"], tests[leg]["lastTenth"], flush=True)
    once, prev, nextone = [np.concatenate(v) for v in zip(*deltas, strict=True)]
    combined = dict(model=comparison(once, nextone), lastTenth=comparison(once, prev))
    ok = q["passed"] and combined["model"]["correct"] * 2 > combined["model"]["material"]
    spec = dict(
        version=VERSION,
        steps=STEPS,
        count=BAG,
        seed=SEED,
        features=x.shape[1],
        training=int(train.sum()),
        sources=len(args.folders),
        held=q,
        comparisons=tests,
        combined=combined,
        passed=ok,
    )
    print("Combined", combined, "passed", ok, flush=True)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(spec, f, indent=2, allow_nan=False)
    if ok:
        mu, sd, models = m
        weights = {
            f"{j}." + k: v.detach().cpu().numpy()
            for j, model in enumerate(models)
            for k, v in model.state_dict().items()
        }
        with args.out.open("xb") as f:
            np.savez_compressed(
                f,
                mu=mu.cpu().numpy(),
                sd=sd.cpu().numpy(),
                **weights,
                report=run.digest(args.report),
                config=np.asarray([STEPS, BAG, SEED, x.shape[1]]),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "report", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    train(p.parse_args())
