"""Interpolate wrist direction changes from calibrated human blade paths."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research import replays
from research.mentor import student
from . import elevation, mind, pace, pool, rating, run

VERSION = "curve-1"
LIMIT = student.LIMIT[1:]
CENTER = np.array([22, 0], "f")
SPAN = np.array([18, 42], "f")


def examples(game, inverse):
    for idx, span in enumerate(game.stretches()):
        body = game.body[span].astype("f")
        puck = game.puck[span].astype("f")
        flag = game.flag[span]
        if len(body) < 7:
            continue
        t, j, d, _, ok = pace.situations(puck, body, flag[:, :, 3], pace.HUMAN)
        take = ok & (t >= 3) & (t + 3 < len(body)) & (d >= 1) & (d <= 6)
        t, j = t[take], j[take]
        frame = t[:, None] + np.arange(-3, 4)
        keep = ~flag[frame, j[:, None], 3].any(1)
        if not keep.any():
            continue
        j = j[keep]
        frame = frame[keep]
        h = game.hand[idx, j].astype("f")
        if not np.isin(h, (-1, 1)).all():
            raise ValueError("Invalid handedness")
        sign = student.flip(h)[:, :2]
        b = body[frame, j[:, None]]

        # Center the same three-frame window at each calibrated pose.
        def mean(q):
            return (q[:, 2:] + q[:, 1:-1] + q[:, :-2]) / 3

        tip = mean(pace.frame(b, b[:, :, [7, 9]] - b[:, :, :2])) * sign[:, None]
        v = mean(pace.frame(b, b[:, :, 2:4])) * sign[:, None]
        level = mean(b[:, :, 8])
        roll = flag[frame[:, 1:-1], j[:, None], 6] * h[:, None]
        angle = inverse(tip.reshape(-1, 2), level.flatten(), roll.flatten(), v.reshape(-1, 2))
        yield angle.reshape(len(j), 5, 2)


def inputs(current, rate, prior, destination):
    distance = (destination - current) / LIMIT
    speed = rate / LIMIT
    earlier = prior / LIMIT
    return (
        np.concatenate(
            [
                (current - CENTER) / SPAN,
                speed,
                earlier,
                distance,
                distance - speed,
                speed * distance,
                np.abs(speed),
                np.abs(distance),
                speed - earlier,
            ],
            -1,
        )
        .astype("f")
        .clip(-4, 4)
    )


def gather(arrays, inverse):
    replays.ARRAYS = arrays
    out = []
    for g in sorted(pool.GROUPS["learn"]):
        name = f"G{g:03d}"
        if not (arrays / (name + ".npz")).is_file():
            raise FileNotFoundError(name)
        game = replays.load(name)
        if str(game.build) != "1572":
            raise ValueError("Unexpected build")
        rows = np.concatenate(list(examples(game, inverse)))
        if len(rows) == 0:
            raise ValueError("Empty game")
        out.append((rows, np.full(len(rows), g)))
    return tuple(np.concatenate(q) for q in zip(*out, strict=True))


class Wrist(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(18, 72),
            nn.SiLU(),
            nn.Linear(72, 72),
            nn.SiLU(),
            nn.Linear(72, 48),
            nn.SiLU(),
            nn.Linear(48, 2),
        )

    def forward(self, x):
        return self.model(x)


def vectors(path):
    a, b, c, d, e = path.transpose(1, 0, 2)
    x = inputs(c, c - b, b - a, e)
    linear = (e - c) * 0.5
    y = d - c
    reverse = np.any((c - b) * (e - c) < 0, axis=1)
    braking = reverse & (np.linalg.norm(c - b, axis=1) > 2.0) & (np.linalg.norm(e - c, axis=1) > 2.0)
    return x, linear, y, c - b, braking


def metrics(pred, truth, rate):
    e = pred - truth
    abrupt = ((pred * rate < 0) & (np.minimum(abs(rate), abs(pred)) > 3)).any(1)
    dist = np.linalg.norm(pred, axis=1)
    return dict(
        n=len(pred),
        error=float(np.linalg.norm(e, axis=1).mean()),
        axes=abs(e).mean(0).tolist(),
        abrupt=int(abrupt.sum()),
        speed=float(dist.mean()),
        p90=float(np.quantile(dist, 0.90)),
    )


def summary(mask, actual, linear, pred, rate):
    return {
        k: metrics(v[mask], actual[mask], rate[mask])
        for k, v in (("observed", actual), ("linear", linear), ("predicted", pred))
    }


def train(a):
    torch.manual_seed(a.seed)
    inverse = elevation.fit(a.practice, a.device)
    q, g = gather(a.arrays, inverse)
    x, mid, target, rate, brake = vectors(q)
    use = g % 7 != 0
    val = ~use
    if not (brake & val).any():
        raise ValueError("No change of direction")

    def t(v):
        return torch.as_tensor(v, device=a.device)

    idx = t(np.flatnonzero(use))
    rows = t(x)
    mu, sd = rating.scale(rows[idx])
    z = rating.apply(rows, mu, sd)
    y = t((target - mid) / LIMIT)
    torch.manual_seed(a.seed + 1)
    net = Wrist().to(a.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.06)
    for k in range(a.steps):
        if k == int(a.steps * 0.8):
            optimizer.param_groups[0]["lr"] = 0.0005
        i = idx[torch.randint(len(idx), (768,), device=a.device)]
        loss = F.smooth_l1_loss(net(z[i]), y[i], beta=0.024)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        optimizer.step()
    with torch.inference_mode():
        pred = mid + torch.cat([net.eval()(s) for s in z.split(8192)]).cpu().numpy() * LIMIT
    pred = np.clip(pred, -LIMIT, LIMIT)
    straight = np.clip(mid, -LIMIT, LIMIT)
    report = {
        k: summary(s, target, straight, pred, rate) for k, s in (("all", val), ("braking", val & brake))
    }
    ok = all(c["predicted"]["error"] < c["linear"]["error"] for c in report.values())
    cfg = dict(
        version=VERSION,
        seed=a.seed,
        steps=a.steps,
        fit=int(use.sum()),
        source=run.digest(a.practice),
        results=report,
        passed=bool(ok),
    )
    print("samples", cfg["fit"], "qualified", ok, flush=True)
    for k, r in report.items():
        print(k, r["linear"]["n"], r["linear"]["error"], r["predicted"]["error"], flush=True)
    with a.report.open("x") as f:
        json.dump(cfg, f, allow_nan=False, indent=2)
    if ok:
        weights = {
            "curve.mu": mu.cpu().numpy(),
            "curve.sd": sd.cpu().numpy(),
            **mind.arrays(net, "curve.net."),
        }
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **weights, curvecfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )


def goal(current, rate, wanted):
    """Two-step destination. A change of direction starts nearer than a continued push."""
    delta = wanted - current
    opposing = rate * delta < 0
    mix = np.where(opposing, np.minimum(1.0, np.abs(rate) / (0.24 * LIMIT)), 0.0)
    return np.clip(current + delta * (2 - mix), student.LO[1:], student.HI[1:]).astype("f")


def read(f, cfg):
    if cfg["version"] != VERSION or not cfg["passed"]:
        raise ValueError("Need qualifying interpolation")
    model = Wrist()
    model.load_state_dict({k: torch.from_numpy(f["curve.net." + k]) for k in model.state_dict()})
    model.eval()
    mu, sd = [torch.from_numpy(f["curve." + name]) for name in ("mu", "sd")]

    @torch.inference_mode()
    def step(current, rate, prior, wanted):
        dest = goal(current, rate, wanted)
        x = inputs(current, rate, prior, dest)
        change = model(rating.apply(torch.from_numpy(x), mu, sd)).numpy() * LIMIT
        u = (dest - current) * 0.5 + change
        return np.clip(current + np.clip(u, -LIMIT, LIMIT), student.LO[1:], student.HI[1:])

    return step


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("arrays", "practice", "report", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=961195)
    p.add_argument("--steps", type=int, default=2800)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train(p.parse_args())
