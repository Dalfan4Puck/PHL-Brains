"""Learn the effect of one change from two-sided randomized sparring logs."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import pool, rally, spar

WINDOWS = (0.25, 0.65, 1.6)
SHARE = (0.25, 0.50, 0.25)
COUNT = sum(spar.SIZES)
FIRST = np.cumsum([0, *spar.SIZES[:-1]])
HEAD = np.repeat(np.arange(3), spar.SIZES)
TAGS = ("lateral", "drive", "wrist")


def outcome(reward, discount, end, base):
    """Integrate over measured time, including intervals short because possession changed."""
    if not 0 < base < 1 or not len(end) or not end[-1]:
        raise ValueError("Missing boundary or real-time discount")
    if not np.all((discount > 0) & (discount < 1)):
        raise ValueError("Invalid adjustment clock")
    dt = np.rint(np.log(discount.astype(float)) * (20 / np.log(base))) / 100
    if (dt <= 0).any():
        raise ValueError("Empty interval")
    span = dt[:, None] / np.array(WINDOWS)
    continuation = np.exp(-span)
    continuation[end] = 0
    result = reward[:, None] * (-np.expm1(-span) / span)
    for i in range(len(reward) - 2, -1, -1):
        result[i] += continuation[i] * result[i + 1]
    return result.astype("f")


def records(root, begin, stop):
    """One immutable file per two shifts. Keep both views and reject repeated turns."""
    if not 0 <= begin < stop:
        raise ValueError("Wrong interval")
    with np.load(root / f"policy-{stop:04d}.npz", allow_pickle=False) as f:
        spec = json.loads(f["meta"].tobytes())
    if spec["trained"] != stop or spec["stride"] != spar.SPAN or spec["sizes"] != list(spar.SIZES):
        raise ValueError("Mismatched policy clock")
    want = {(i, j) for i in range(begin, stop) for j in range(0, spec["batch"], 2)}
    entries = {}
    for p in root.glob("worker-*/turn-*.npz"):
        _, i, j = p.stem.split("-")
        key = int(i), int(j)
        if not begin <= key[0] < stop:
            continue
        if key not in want or key in entries:
            raise ValueError("Ambiguous practice. Select one certified copy of each part")
        entries[key] = p
    if set(entries) != want:
        raise ValueError("Incomplete training logs")
    files = []
    errors = 0
    for key, path in sorted(entries.items()):
        with np.load(path, allow_pickle=False) as f:
            errors += int(f["misses"])
            if "x" not in f:
                continue
            z = [f[k] for k in rally.OUT]
            if not z[6][-1] or int(z[6].sum()) != len(z[-1]):
                raise ValueError("Missing seat boundary")
            files.append(z)
    z = rally.batch(files)
    game = z["who"][:, 6]
    if not np.all(np.isin(game, pool.GROUPS["learn"]) & (game % 7 != 0)):
        raise ValueError("Training games only")
    counts = np.diff(np.r_[-1, np.flatnonzero(z["end"])])
    z["game"] = np.repeat(game, counts)
    z["y"] = outcome(z["reward"], z["discount"], z["end"], spec["discount"])
    if z["x"].shape != (len(z["game"]), spar.INPUT) or not all(
        np.isfinite(z[k]).all() for k in ("scores", "x", "y")
    ):
        raise ValueError("Invalid observations")
    return z, spec, errors


def design(scores, act, mask):
    """Center at the exact logging probabilities even when the practice opponent changes."""
    prob = []
    treatment = []
    for k, part in enumerate(scores.split(spar.SIZES, dim=1)):
        p = part.softmax(-1)
        a = nn.functional.one_hot(act[:, k], p.shape[1]).float()
        prob.append(p)
        treatment.append((a - p) * mask[:, k : k + 1])
    return torch.cat(prob, 1), torch.cat(treatment, 1)


def scalar(m):
    return 0.25 * (m[..., 0] + 2 * m[..., 1] + m[..., 2])


class Fit(nn.Module):
    def __init__(self):
        super().__init__()

        def body(width, n, p):
            return nn.Sequential(
                nn.Linear(spar.INPUT, width),
                nn.SiLU(),
                nn.Dropout(p),
                nn.Linear(width, width // 2),
                nn.SiLU(),
                nn.Dropout(p),
                nn.Linear(width // 2, n * len(WINDOWS)),
            )

        self.return_net = body(192, 1, 0.08)
        self.delta = body(96, COUNT, 0.18)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        return self.return_net(x), self.delta(x).reshape(-1, COUNT, len(WINDOWS))


def changes(values):
    return torch.cat([v - v[..., :1] for v in values.split(spar.SIZES, dim=-1)], dim=-1)


def recommend(effects, mask, threshold):
    """Choose a single group, or none if the predicted effects disagree."""
    gains = changes(effects)
    floor = gains.mean(0) - gains.std(0, unbiased=False)
    available = torch.cat([mask[:, i : i + 1].expand(-1, n) for i, n in enumerate(spar.SIZES)], dim=1)
    strength, choice = floor.masked_fill(~available, -torch.inf).max(-1)
    return torch.where(strength > threshold, choice, torch.zeros_like(choice))


class Panel(nn.Module):
    def __init__(self, count, threshold):
        super().__init__()
        self.fits = nn.ModuleList(Fit() for _ in range(count))
        self.threshold = threshold
        self.register_buffer("center", torch.zeros(spar.INPUT))
        self.register_buffer("spread", torch.ones(spar.INPUT))

    def features(self, x):
        return ((x - self.center) / self.spread).clamp(-4, 4)

    def forward(self, x):
        normalized = self.features(x)
        return torch.stack([scalar(m.delta(normalized).reshape(-1, COUNT, 3)) for m in self.fits])

    def decide(self, x, allowed):
        """Inference only. No extra random draw permitted for a learned override."""
        mask = torch.as_tensor([allowed], dtype=torch.bool, device=x.device)
        picked = recommend(self(x), mask, self.threshold)
        request = torch.zeros((1, COUNT), device=x.device)
        return request.scatter(1, picked[:, None], 1.0)


def restore(meta):
    count = meta["voters"]
    threshold = meta["threshold"]
    if not 1 <= count <= 8 or not 0 <= threshold <= 1:
        raise ValueError("Invalid panel")
    return Panel(count, threshold)


def tensors(z, device):
    names = ("x", "scores", "act", "mask", "game", "y")
    x, scores, act, mask, game, y = [torch.as_tensor(z[k], device=device) for k in names]
    p, d = design(scores, act, mask)
    return x, act, mask, game, y, p, d


def fit(z, net, device, epochs):
    x, _, _, game, y, _, d = tensors(z, device)
    net.center.copy_(x.mean(0))
    net.spread.copy_(x.std(0).clamp_min(0.15))
    x = net.features(x)
    game_count = int(game.max().item()) + 1
    net.train()
    for k, model in enumerate(net.fits):
        # A different weighted sample of games, including both sides of each shift.
        weights = torch.empty(game_count, device=device).exponential_().clamp(0.3, 2.2)[game]
        weights = weights / weights.mean()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.008)
        for epoch in range(epochs):
            for ix in torch.randperm(len(x), device=device).split(1024):
                baseline, adjust = model(x[ix])
                forecast = baseline + (d[ix, :, None] * adjust).sum(1)
                cost = (forecast - y[ix]).square().mean(-1)
                loss = (cost * weights[ix]).mean() + 0.08 * adjust.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        print("fit", k, round(float(loss.detach()), 5), flush=True)
    return net.eval()


def train(a):
    torch.manual_seed(a.seed)
    z, settings, errors = records(a.root, 0, a.updates)
    meta = dict(
        **settings,
        algorithm="contrast-1",
        voters=4,
        threshold=0.010,
        contrast_seed=a.seed,
        epochs=a.epochs,
    )
    net = fit(z, restore(meta).to(a.device), a.device, a.epochs)
    rally.save(a.player, net, meta)
    print("trained", a.updates, len(z["x"]), len(z["game"]), len(set(z["game"])), "invalid", errors)


def summarize(a, subset, seed=555181):
    at = subset & a["eligible"]
    n = int(at.sum())
    data = dict(requested=int(subset.sum()), supported=n, unsupported=int(subset.sum() - n))
    if n == 0:
        return data
    unique, ix = np.unique(a["game"][at], return_inverse=True)
    by_game = np.bincount(ix, a["corrected"][at])
    count = np.bincount(ix)
    rng = np.random.default_rng(seed)
    use = rng.integers(len(unique), size=(2000, len(unique)))
    samples = by_game[use].sum(1) / count[use].sum(1)
    data["games"] = len(unique)
    for key in ("selected", "ordinary"):
        data[key] = int(a[key][at].sum())
    for key in ("corrected", "raw", "prediction", "fast", "middle", "slow"):
        data[key] = round(float(a[key][at].mean()), 6)
    data["interval"] = np.quantile(samples, [0.025, 0.975]).round(6).tolist()
    return data


def estimate(values, base, d, p, act, y, picked, games):
    """Augment the model with residuals from the two actions being compared."""
    row = torch.arange(len(y), device=y.device)
    group = torch.as_tensor(HEAD, device=y.device)[picked]
    start = torch.as_tensor(FIRST, device=y.device)[group]
    chosen = start + act[row, group]
    ordinary = chosen == start
    selected = chosen == picked
    q = p[row, picked]
    r = p[row, start]
    eligible = (q >= 0.03) & (r >= 0.03) & (picked != start)
    diff = torch.where(eligible, selected / q.clamp_min(0.03) - ordinary / r.clamp_min(0.03), 0.0)
    prediction = values[row, picked] - values[row, start]
    forecast = base + (d[:, :, None] * values).sum(1)
    actual = prediction + (y - forecast) * diff[:, None]
    return dict(
        group=group,
        game=games,
        eligible=eligible,
        selected=selected,
        ordinary=ordinary,
        corrected=scalar(actual),
        prediction=scalar(prediction),
        raw=diff * scalar(y),
        fast=actual[:, 0],
        middle=actual[:, 1],
        slow=actual[:, 2],
    )


@torch.inference_mode()
def evaluate(net, z, device):
    x, act, mask, games, y, p, d = tensors(z, device)
    normalized = net.features(x)
    draws = [m(normalized) for m in net.fits]
    base = torch.stack([v for v, _ in draws]).mean(0)
    effects = torch.stack([v for _, v in draws])
    picked = recommend(scalar(effects), mask, net.threshold)
    output = estimate(effects.mean(0), base, d, p, act, y, picked, games)
    a = {k: v.cpu().numpy() for k, v in output.items()}
    asked = picked.cpu().numpy() != 0
    read = np.where(z["x"][:, 1] > 0.64, 1, np.where(z["x"][:, 2] > 0.64, -1, 0))
    result = dict(
        samples=len(asked), shifts=len(z["who"]), games=len(set(a["game"])), total=summarize(a, asked)
    )
    for i, name in enumerate(TAGS):
        result[name] = summarize(a, asked & (a["group"] == i))
    for i, name in enumerate(("contested", "carrying", "checking")):
        result[name] = summarize(a, asked & (read == (0, 1, -1)[i]))
    total = result["total"]
    result["try_in_practice"] = total["supported"] >= 250 and total.get("corrected", 0) > 0
    return result


def check(a):
    with np.load(a.player, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        if meta.get("algorithm") != "contrast-1":
            raise ValueError("Expected a contrast player")
        net = spar.read(f, meta)[0].to(a.device)
    z, spec, errors = records(a.root, meta["trained"], a.through)
    if any(meta.get(k) != v for k, v in spec.items() if k != "trained"):
        raise ValueError("Different practice")
    result = evaluate(net, z, a.device)
    result.update(training=meta["trained"], through=a.through, errors=errors)
    with a.report.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result["total"]))
    print("practice", result["try_in_practice"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("train", "check"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        p.add_argument("player", type=Path)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if name == "train":
            p.add_argument("--updates", type=int, required=True)
            p.add_argument("--seed", type=int, default=305353)
            p.add_argument("--epochs", type=int, default=18)
        else:
            p.add_argument("report", type=Path)
            p.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    (train if args.mode == "train" else check)(args)
