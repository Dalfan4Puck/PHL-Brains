"""Fit a conservative, action-conditioned response from native counterfactuals.

One score per option. The unchanged option anchors each row. The same
network and weights are used to predict every legal move for both seats.
"""

import numpy as np
import torch
from torch import nn


class Rating(nn.Module):
    def __init__(self, inputs, options, outputs, width=72):
        super().__init__()
        self.state = nn.Sequential(
            nn.Linear(inputs, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.key = nn.Sequential(nn.Linear(options, width), nn.SiLU(), nn.Linear(width, width))
        self.rate = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, outputs))

    def forward(self, x, k):
        h = self.state(x)[:, None, :].expand(-1, k.shape[1], -1)
        c = self.key(k)
        result = self.rate(torch.cat([h, c, h * c], dim=-1))
        return result - result[:, :1]


def scale(z):
    return z.mean(0), z.std(0, unbiased=False).clamp_min(0.04)


def apply(z, m, s):
    return ((z - m) / s).clamp(-5, 5)


def estimate(networks, x, key):
    return torch.stack([agent(x, key) for agent in networks])


def choices(y, minimum, penalty):
    # Variability across independently resampled source games is a
    # caution term, not an estimate of a formal confidence interval.
    score = y[..., 0]
    merit = score.mean(0) - penalty * score.std(0, unbiased=False)
    value, idx = merit.max(1)
    return torch.where(value > minimum, idx, 0), value


class Lesson:
    def __init__(self, state, features, targets, games, train, seed):
        self.games = games
        self.device = state.device
        self.index = torch.nonzero(train).flatten()
        if len(self.index) < 8 or not train.any():
            raise ValueError("Not enough distinct plays to fit the model")
        xm, xs = scale(state[train])
        km, ks = scale(features[train].flatten(0, 1))
        self.stats = xm, xs, km, ks
        self.x = apply(state, xm, xs)
        self.k = apply(features, km, ks)
        self.y = targets
        self.seed = seed
        self.config = dict(inputs=state.shape[1], options=features.shape[2], outputs=targets.shape[-1])
        if self.y.shape[:2] != self.k.shape[:2] or not torch.isfinite(self.y).all():
            raise ValueError("Incorrect action labels")
        self.nets = []

    def fit(self, count, steps, weight=None):
        for j in range(count):
            torch.manual_seed(self.seed + 3451 * j)
            net = Rating(**self.config).to(self.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.14)
            group, group_id = torch.unique(self.games[self.index], return_inverse=True)
            w = 0.25 + 0.75 * torch.empty(len(group), device=self.device).exponential_()[group_id]
            if weight is not None:
                w = w * weight[self.index]
            draws = self.index[torch.multinomial(w, steps * 144, replacement=True)].reshape(steps, -1)
            for step, ids in enumerate(draws):
                if step == int(0.65 * steps):
                    opt.param_groups[0]["lr"] = 0.00067
                out = net(self.x[ids], self.k[ids])
                want = self.y[ids]
                error = nn.functional.smooth_l1_loss(out, want, reduction="none", beta=0.28)
                # Fit the difference to the neutral move and compare a
                # pair of active alternatives within this same play.
                a = out[..., 0] - want[..., 0]
                between = nn.functional.smooth_l1_loss(
                    a[:, 1:] - a[:, 1:].roll(1, 1), torch.zeros_like(a[:, 1:]), beta=0.33
                )
                loss = error[:, :, 0].mean() + 0.45 * error[:, :, 1:].mean() + 0.18 * between
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.3)
                opt.step()
            self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def rate(self):
        return estimate(self.nets, self.x, self.k)

    def pack(self, prefix):
        data = {}
        for m, value in zip(("xm", "xs", "km", "ks"), self.stats):
            data[prefix + "." + m] = value.detach().cpu().numpy()
        for j, network in enumerate(self.nets):
            data.update(
                {f"{prefix}.{j}." + k: v.detach().cpu().numpy() for k, v in network.state_dict().items()}
            )
        return data


def unpack(f, prefix, cfg):
    models = []
    for i in range(cfg["count"]):
        model = Rating(**cfg["config"])
        model.load_state_dict({k: torch.from_numpy(f[f"{prefix}.{i}." + k]) for k in model.state_dict()})
        models.append(model.eval())
    xm, xs, km, ks = [torch.from_numpy(f[prefix + "." + k]) for k in ("xm", "xs", "km", "ks")]

    @torch.inference_mode()
    def pick(state, features):
        x = apply(torch.from_numpy(state), xm, xs)
        k = apply(torch.from_numpy(features), km, ks)
        scores = estimate(models, x, k)
        if cfg.get("centered", False):
            scores = scores - scores[:, :, :1]
        return choices(scores, cfg["threshold"], cfg["penalty"])

    return pick


def practice(path, fields, actions, *, total, expected, preview=False, extra=(), horizon=None):
    """Check every shard, reply pair and input partition before mixing any data."""
    from .pool import GROUPS

    ref = None
    ids, keep = [], []
    for file in sorted(path.glob("practice-*/b-*.npz")):
        with np.load(file, allow_pickle=False) as f:
            if horizon is not None and int(f["horizon"]) != horizon:
                raise ValueError("Changed practice horizon")
            stamp = (tuple(f["models"]), int(f["seed"]))
            if ref is None:
                ref = stamp
            if stamp != ref or not np.array_equal(f["actions"], actions) or list(f["fields"]) != fields:
                raise ValueError("Mixed trials")
            if not np.isin(f["attempts"], np.arange(total)).all():
                raise ValueError("Wrong trial pool")
            ids.extend(f["attempts"].tolist())
            if "x" not in f:
                continue
            data = {k: f[k] for k in ("x", "scores", "changes", "route", "drift", *extra)}
            r = data["route"]
            if not np.isin(r[:, 0], GROUPS["learn"]).all() or not np.isin(r[:, -1], f["attempts"]).all():
                raise ValueError("A game or source index escaped its partition")
            if data["scores"].shape[1:] != expected or data["changes"][:, [0, -1]].any():
                raise ValueError("Invalid baseline")
            if any(not np.isfinite(a).all() or len(a) != len(r) for a in data.values()):
                raise ValueError("Invalid training rows")
            keep.append(data)
    if len(set(ids)) != len(ids) or not keep or (not preview and sorted(ids) != list(range(total))):
        raise ValueError("Missing or repeated attempts")
    raw = {k: np.concatenate([d[k] for d in keep]) for k in keep[0]}
    labels = raw["route"][:, -1]
    if len(np.unique(labels)) != len(labels):
        raise ValueError("Repeated lessons")
    raw = {k: v[labels.argsort()] for k, v in raw.items()}
    return raw, dict(
        models=list(ref[0]), seed=ref[1], attempts=len(ids), used=len(labels), partial=bool(preview)
    )
