"""Give an off-puck skater a quieter wrist until the puck comes into play."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import data, mind, pool, run

VERSION = "reach-window-1"
LIMIT = 0.025


def features(o, one, three):
    """Give both neural readers the same causal picture of the duel."""
    pos = o[..., 15:17]
    rel = o[..., 19:21] - o[..., 3:5]
    stream = [mind.perception(o, one, three)]
    for dt in [0.08, 0.17, 0.27, 0.42]:
        disk = pos + dt * rel
        stream += [
            mind.norm(disk).clip(max=15),
            mind.norm(disk - o[..., 24:26]).clip(max=15),
        ]
    return np.concatenate(stream, axis=-1).astype("f")


def targets(o, valid, touch):
    """Third target includes approaching bounces even if the skater misses."""
    if valid.shape != o.shape[:2] or touch.shape != valid.shape + (4,) or valid.dtype != np.bool_:
        raise ValueError("Missing view or contact trace")
    if np.any(valid[:, 1:] & ~valid[:, :-1]) or valid.shape[1] != data.N:
        raise ValueError("Truncated decision clock")
    if (touch[..., 2] & ~touch[..., 3] & valid).any():
        raise ValueError("Unpaired touch windows")
    width = data.CLOCK[valid.sum(1)]
    use = valid & (data.CLOCK[:-1][None] + 42 <= width[:, None])
    # A close pass is a reason to leave the wrist alone even when this player missed.
    close = ((o[..., 17] < 2.8) | (o[..., 29] < 1.25)) & valid
    ready = np.zeros_like(use)
    for j in range(9):
        ready[:, : data.N - j] |= close[:, j:]
    y = np.stack([touch[..., 2], touch[..., 3], ready | touch[..., 3]], -1)
    return use, y


def batches(path):
    with np.load(path, allow_pickle=False) as f:
        game = f["row"][:, 0]
        if not np.isin(game, np.arange(1, 41)).all():
            raise ValueError("Wrong practice pool")
        allowed = np.flatnonzero(np.isin(game, pool.GROUPS["learn"]))
        views, valid, touch = f["view"], f["valid"], f["touch"]
        if len(views) != len(game):
            raise ValueError("Unpaired games")
        for offset in range(0, len(allowed), 128):
            idx = allowed[offset : offset + 128]
            o = data.expand(views[idx])
            mask, y = targets(o, valid[idx], touch[idx])
            x = features(o, mind.past(o, 1), mind.past(o, 3))
            away = o[..., 17] > 4
            closing = ((o[..., 3:5] - o[..., 19:21]) * o[..., 15:17]).sum(-1) / o[..., 17].clip(min=0.1)
            flags = np.stack([away, closing > 6], -1)
            yield x[mask], y[mask], flags[mask], np.broadcast_to(game[idx, None], mask.shape)[mask]


class Approach(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.layers(x)


def report(y, flags, risk):
    if not (risk.shape == y.shape and risk.ndim == 2 and risk.shape[1] == 3 and np.isfinite(risk).all()):
        raise ValueError("Need estimates at all three horizons")
    if not ((risk >= 0) & (risk <= 1)).all() or flags.shape != (len(y), 2):
        raise ValueError("Invalid probabilities")
    coast = risk.max(1) < LIMIT

    def table(mask):
        def count(q):
            return int((mask & q).sum())

        return dict(
            n=int(mask.sum()),
            coast=count(coast),
            touch=count(y[:, 0]),
            missTouch=count(y[:, 0] & coast),
            later=count(y[:, 1]),
            missLater=count(y[:, 1] & coast),
            range=count(y[:, 2]),
            missRange=count(y[:, 2] & coast),
        )

    return dict(
        all=table(np.ones(len(y), bool)),
        far=table(flags[:, 0]),
        near=table(~flags[:, 0]),
        closing=table(flags[:, 1]),
        fastPass=table(flags.all(1)),
    )


def approved(card):
    a = card["all"]
    far = card["far"]
    return (
        a["touch"] > 0
        and a["later"] > 0
        and far["n"] > 0
        and 100 * a["missTouch"] <= a["touch"]
        and 50 * a["missLater"] <= a["later"]
        and 2 * far["coast"] >= far["n"]
    )


def train(a):
    sources = [run.digest(path) for path in a.inputs]
    if len(sources) != 2 or len(set(sources)) != 2:
        raise ValueError("Need two distinct practice courses")
    pieces = [row for path in a.inputs for row in batches(path)]
    x, y, flags, games = [np.concatenate(items) for items in zip(*pieces, strict=True)]
    del pieces
    if not np.isfinite(x).all() or set(games) != set(pool.GROUPS["learn"]):
        raise ValueError("Incomplete practice")
    held = games % 7 == 0
    print("practice", x.shape, int(held.sum()), flush=True)
    width = x.shape[1]
    z = torch.as_tensor(x, device=a.device)
    t = torch.as_tensor(y, dtype=torch.float32, device=a.device)
    fit = torch.as_tensor(np.flatnonzero(~held), device=a.device)
    check = torch.as_tensor(np.flatnonzero(held), device=a.device)
    sd, mu = torch.std_mean(z[fit], dim=0)
    sd = sd.clamp_min(0.01)
    z = ((z - mu) / sd).clamp(-6, 6)
    torch.manual_seed(a.seed)
    net = Approach(width).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=a.steps, pct_start=0.10)
    drawn = fit[torch.randint(len(fit), (a.steps, 1024), device=a.device)]
    for k, index in enumerate(drawn):
        loss = F.binary_cross_entropy_with_logits(net(z[index]), t[index])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (k + 1) % 500 == 0:
            print(k + 1, float(loss.detach()), flush=True)
    net.eval()
    with torch.inference_mode():
        pred = net(z[check]).sigmoid().cpu().numpy()
    card = report(y[held], flags[held], pred)
    print(card, flush=True)
    cfg = dict(
        version=VERSION,
        inputs=width,
        sources=sources,
        steps=a.steps,
        seed=a.seed,
        fit=int(len(fit)),
        limit=LIMIT,
        check=card,
        qualified=approved(card),
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    if cfg["qualified"]:
        weights = mind.arrays(net, "calm.")
        with a.out.open("xb") as f:
            np.savez_compressed(
                f,
                **weights,
                **{"calm.mu": mu.cpu().numpy(), "calm.sd": sd.cpu().numpy()},
                calmconfig=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            )


def read(f, cfg):
    if (
        cfg["version"] != VERSION
        or not cfg["qualified"]
        or not approved(cfg["check"])
        or cfg["limit"] != LIMIT
        or len(set(cfg["sources"])) != 2
    ):
        raise ValueError("Need a qualified reach estimate")
    width = cfg["inputs"]
    model = Approach(width)
    items = {k: torch.from_numpy(f["calm." + k]) for k in model.state_dict()}
    model.load_state_dict(items)
    mu, sd = f["calm.mu"], f["calm.sd"]
    if (
        mu.shape != sd.shape
        or mu.shape != (width,)
        or not (sd > 0).all()
        or not all(np.isfinite(z).all() for z in [mu, sd, *[v.numpy() for v in items.values()]])
    ):
        raise ValueError("Invalid window model")
    return model.eval(), mu, sd


def reversals(before, old, new):
    last = old - before
    ask = new - old
    axis = ask * last < 0
    axis[..., 1:] &= np.minimum(abs(ask[..., 1:]), abs(last[..., 1:])) > 3
    return axis


def settle(old, new, change):
    # Brake the reversing axis only. A one-way swing passes through at full speed.
    rate = new - old
    return np.where(change, old + np.clip(rate, [0, -2.5, -2.5], [0, 2.5, 2.5]), new).astype("f")


class Quiet:
    def __init__(self, bundle):
        self.net, self.mu, self.sd = bundle
        self.reset()

    def reset(self):
        self.before = None
        self.step = 0
        self.output = [0.0] * 4

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        old = prior[0, 5:8]
        latest = request[0, 5:8]
        prev = self.before
        self.before = old.copy()
        self.step += 1
        self.output = [0.0] * 4
        if self.step < 3:
            return request
        change = reversals(prev, old, latest)
        if not change.any():
            return request
        x = features(o, one, three)
        prediction = self.net(torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))).sigmoid()
        risk = float(prediction.max())
        current = float(belief[0, 5:7].max())
        if not np.isfinite([risk, current]).all():
            raise ValueError("Invalid reach estimate")
        apply = risk < LIMIT and current < 0.15
        self.output = [float(change.dot(np.array([1, 2, 4]))), risk, current, float(apply)]
        if not apply:
            return request
        result = request.copy()
        result[0, 5:8] = settle(old, latest, change)
        return result


def equip(a):
    with np.load(a.base, allow_pickle=False) as f:
        weights = dict(f)
    cfg = json.loads(weights.pop("settings").tobytes())
    if set(cfg) - {"format", "meta", "motor", "native", "paths", "read", "reader", "ready", "steering"}:
        raise ValueError("Expected an ordinary two-way player")
    with np.load(a.model, allow_pickle=False) as f:
        added = dict(f)
    spec = json.loads(added.pop("calmconfig").tobytes())
    read(added, spec)
    if any(not k.startswith("calm.") or k in weights for k in added):
        raise ValueError("Overlapping window model")
    cfg["calm"] = {**spec, "base": run.digest(a.base), "model": run.digest(a.model)}
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **weights, **added
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    study = sub.add_parser("train")
    study.add_argument("inputs", nargs=2, type=Path)
    study.add_argument("report", type=Path)
    study.add_argument("out", type=Path)
    study.add_argument("--device", default="cpu")
    study.add_argument("--seed", type=int, default=813269)
    study.add_argument("--steps", type=int, default=4500)
    wear = sub.add_parser("equip")
    for k in ("base", "model", "out"):
        wear.add_argument(k, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    (train if args.mode == "train" else equip)(args)
