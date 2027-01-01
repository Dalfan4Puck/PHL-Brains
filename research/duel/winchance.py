"""Forecast an uninterrupted recovery from practice with intact touch clocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import data, mind, pool, rating

VERSION = "half-second-1"
WIDTH = 121
LENGTH = 140
TICKS = 50
COUNT = 3
STEPS = 1600
SEED = 440302
TASKS = ("hold", "lose", "touch", "soon", "next", "rival", "carry")


def outcome(trace, other, when):
    """No replay identifier, contact or future pose enters the feature vector."""
    if len(trace) != len(other) or (when < 0).any() or (when + LENGTH > len(trace)).any():
        raise ValueError("Not a complete chance")
    index = when[:, None] + np.arange(LENGTH)
    own = trace[index, 0].astype(bool)
    rival = other[index, 0].astype(bool)
    if (own & rival).any():
        raise ValueError("Impossible possession")

    def hold(y):
        c = np.pad(y.cumsum(1), [(0, 0), (1, 0)])
        return (c[:, TICKS:] - c[:, :-TICKS]).max(1) == TICKS

    return np.column_stack(
        [
            hold(own),
            hold(rival),
            trace[index[:, :27], 1].any(1),
            own[:, :40].mean(1),
            own[:, 40:].mean(1),
            rival[:, 40:].mean(1),
            own[:, :75].mean(1),
        ]
    ).astype("f")


def batch(z):
    q = data.collate(z)
    game = q["row"][:, 0]
    if not np.isin(game, pool.GROUPS["learn"]).all():
        raise ValueError("Expected only the training pool")
    o = data.expand(q["view"])
    clock = data.CLOCK[:-1]
    ok = (
        q["valid"]
        & (clock[None] + LENGTH <= np.diff(z["tcuts"])[:, None])
        & (o[..., 9] < 0.5)
        & (o[..., 17] <= 5.2)
        & (o[..., 18] < 0.6)
        & (o[..., 29] <= 3.6)
        & (o[..., 82] < 7)
    )
    ok[:, 0] = False
    i, j = np.nonzero(ok)
    if not len(i):
        return None
    x = mind.perception(o[i, j], o[i, j - 1], o[i, np.maximum(j - 3, 0)])
    y = np.empty((len(i), len(TASKS)), "f")
    for row in np.unique(i):

        def tape(r):
            return z["trace"][z["tcuts"][r] : z["tcuts"][r + 1]]

        hit = i == row
        y[hit] = outcome(tape(row), tape(row ^ 1), clock[j[hit]])
    return x, y, game[i]


def load_data(paths):
    files = sorted(k for d in paths for k in d.glob("ice-*/link-*.npz"))
    if not files or len({p.resolve() for p in files}) != len(files):
        raise ValueError("Need distinct practices")
    rows = []
    for i, file in enumerate(files):
        with np.load(file, allow_pickle=False) as z:
            q = batch({k: z[k] for k in ["obs", "cuts", "tcuts", "coord", "ctrl", "trace"]})
        if q is not None:
            rows.append(q)
        if i % 80 == 0:
            print("blocks", i + 1, len(files), flush=True)
    x, y, g = [np.concatenate(v) for v in zip(*rows, strict=True)]
    if x.shape[1] != WIDTH or not np.isfinite(x).all() or set(g) != set(pool.GROUPS["learn"]):
        raise ValueError(f"Incomplete decisions {x.shape}, {sorted(set(g))}")
    return x, y, g


class Chance(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, len(TASKS)),
        )

    def forward(self, x):
        return self.predict(x)


def diagnostic(pred, y, prior):
    if not len(y):
        raise ValueError("Empty check")
    return dict(
        n=int(len(y)),
        observed=float(y.mean()),
        prior=float(prior),
        model=float(((pred - y) ** 2).mean()),
        reference=float(((prior - y) ** 2).mean()),
        protected=int((pred >= 0.35).sum()),
        hits=int(((pred >= 0.35) & (y >= 0.5)).sum()),
    )


def train(a):
    x, y, g = load_data(a.inputs)
    train = g % 7 != 0

    def t(v):
        return torch.as_tensor(v, device=a.device)

    idx = t(np.flatnonzero(train))
    test = t(np.flatnonzero(~train))
    x, y = t(x), t(y)
    mu, sd = rating.scale(x[idx])
    x = rating.apply(x, mu, sd)
    state = {"deny.chance.mu": mu.cpu().numpy(), "deny.chance.sd": sd.cpu().numpy()}
    preds = []
    for j in range(COUNT):
        torch.manual_seed(SEED + 37 * j)
        m = Chance().to(a.device)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0021, weight_decay=0.09)
        weights = t(np.asarray([1, 0.35, 0.22, 0.28, 0.41, 0.24, 0.27], "f"))
        for step in range(STEPS):
            if step == 1200:
                opt.param_groups[0]["lr"] = 0.00057
            k = idx[torch.randint(len(idx), (768,), device=x.device)]
            pred = m(x[k])
            v = F.binary_cross_entropy_with_logits(pred, y[k], reduction="none")
            loss = (v * weights).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.3)
            opt.step()
        with torch.no_grad():
            m.eval()
            preds.append(torch.cat([m(x[i]).sigmoid() for i in test.split(4096)]))
        state.update(mind.arrays(m, f"deny.chance.{j}."))
        print(j + 1, len(idx), float(loss.detach()), flush=True)
    mean = torch.stack(preds).mean(0)
    check = {k: diagnostic(mean[:, j], y[test, j], y[idx, j].mean()) for j, k in enumerate(TASKS)}
    passed = check["hold"]["model"] < check["hold"]["reference"]
    cfg = dict(
        version=VERSION,
        count=COUNT,
        steps=STEPS,
        seed=SEED,
        training=len(idx),
        check=check,
        passed=passed,
    )
    with a.report.open("x") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    if passed:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **state, chancecfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )
    print(check["hold"], flush=True)


def read(weights, cfg):
    if cfg["version"] != VERSION or cfg["count"] != COUNT or cfg["steps"] != STEPS or not cfg["passed"]:
        raise ValueError("Need qualified recovery forecast")
    mu, sd = [torch.from_numpy(weights["deny.chance." + k]) for k in ("mu", "sd")]
    networks = []
    for i in range(COUNT):
        m = Chance()
        m.load_state_dict(
            {k: torch.from_numpy(weights[f"deny.chance.{i}." + k]) for k in m.state_dict()}
        )
        networks.append(m.eval())

    @torch.inference_mode()
    def predict(x):
        if x.ndim != 2 or x.shape[1] not in (WIDTH, 159):
            raise ValueError("Wrong history")
        x = rating.apply(x[:, :WIDTH].cpu(), mu, sd)
        return torch.stack([net(x)[:, 0].sigmoid() for net in networks]).mean(0)

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    train(p.parse_args())
