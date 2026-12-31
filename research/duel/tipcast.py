"""Predict the other stick's path in a fixed frame. Only the training labels see both views."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import data, mind, pool

STEPS = (0, 3, 6)
LAG = 3
WINDOW = np.asarray(STEPS, "f")[:, None] / 30 + 0.1
VERSION = "other-blade-v1"


def reference(o):
    return o[..., None, 86:88] + o[..., None, 84:86] * WINDOW


def relative(o, other, point):
    # The two skaters see opposite world axes. Project into the initial body frame.
    s, c = o[..., 13:14], o[..., 14:15]
    delta = -other[..., 11:13] - o[..., 11:13]
    x, z = delta[..., 0:1], delta[..., 1:2]
    return np.concatenate([x * c + z * s, z * c - x * s], -1) - mind.rot(other, o, point)


def signals(o, one, three):
    now = o[..., 86:88] - o[..., 80:82]
    prev = mind.rot(one, o, one[..., 86:88] - one[..., 80:82])
    start = mind.rot(three, o, three[..., 86:88] - three[..., 80:82])
    return np.concatenate(
        [
            mind.perception(o, one, three),
            now,
            prev,
            start,
            (now - prev) * 30,
            (now - start) * 10,
            o[..., 84:86] - mind.rot(three, o, three[..., 84:86]),
        ],
        -1,
    ).astype("f")


def extract(o, valid, games):
    t = np.arange(o.shape[1])
    if len(o) % 2 or not np.array_equal(valid[::2], valid[1::2]):
        raise ValueError("Different clocks")
    rival = o[np.arange(len(o)) ^ 1]
    use = valid & (t >= LAG) & (t + max(STEPS) < valid.sum(1, keepdims=True))
    use &= (o[..., 82] < 8) & (o[..., 17] < 6) & (o[..., 18] < 0.5) & (o[..., 9] < 0.5)
    if not use.any():
        return None
    a, i = np.where(use)
    now = o[a, i]
    past = rival[a, i - LAG]
    other = rival[a, i]
    if not (
        np.allclose(relative(now, past, past[:, 24:26]), now[:, 86:88], atol=5e-4, rtol=0)
        and np.allclose(relative(now, other, other[:, 15:17]), now[:, 15:17], atol=5e-4, rtol=0)
    ):
        raise ValueError("Opposing blade delay or puck frame does not match")
    target = []
    for step in STEPS:
        player = rival[a, i + step]
        tip = relative(now, player, player[:, 24:26])
        close = (np.linalg.norm(player[:, 24:26] - player[:, 15:17], axis=-1) < 0.48) & (
            abs(player[:, 26] - player[:, 18]) < 0.32
        )
        target.append(np.column_stack((tip, close)))
    return dict(
        x=signals(now, o[a, i - 1], o[a, i - 3]),
        ref=reference(now),
        old=now[:, 86:88],
        dest=np.stack(target, 1).astype("f"),
        game=games[a],
        near=(now[:, 82] < 5.3) & (now[:, 29] < 1.25),
    )


def stream(paths, device):
    bins = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            rows = f["row"]
            if not (
                len(rows) % 2 == 0
                and np.all(rows[::2, 2] == 0)
                and np.all(rows[1::2, 2] == 5)
                and np.array_equal(rows[::2, :2], rows[1::2, :2])
                and np.isin(rows[:, 0], range(1, 41)).all()
            ):
                raise ValueError("Use paired training views")
            view, valid = f["view"], f["valid"]
        take = np.flatnonzero(np.isin(rows[:, 0], pool.GROUPS["learn"]))
        for t in range(0, len(take), 128):
            j = take[t : t + 128]
            block = extract(data.expand(view[j]), valid[j].astype(bool), rows[j, 0])
            if block:
                for k, v in block.items():
                    bins.setdefault(k, []).append(torch.as_tensor(v, device=device))
        print(path.stem, sum(len(a) for a in bins.get("game", [])), flush=True)
        del view, valid
    return {k: torch.cat(v) for k, v in bins.items()}


class Forecast(nn.Module):
    def __init__(self, inputs, width=144):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.net = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 9)
        )

    def forward(self, x):
        return self.net(x).reshape(-1, 3, 3)


def assess(y, pred, ref, old, prior):
    out = []
    for i, k in enumerate(STEPS):
        positions = y[:, i, :2]
        prob = y[:, i, 2]
        close = prob > 0
        estimate = pred[:, i, 2].sigmoid()

        def error(a):
            return (a - positions).norm(dim=-1)

        learned = error(ref[:, i] + pred[:, i, :2])
        plain = error(ref[:, i])
        if not close.any():
            raise ValueError("Missing blade pressure examples")
        out.append(
            dict(
                delay=k,
                n=len(y),
                close=int(close.sum()),
                learned=float(learned.mean()),
                old=float(error(old).mean()),
                linear=float(plain.mean()),
                nearLearned=float(learned[close].mean()),
                nearLinear=float(plain[close].mean()),
                brier=float(((estimate - prob) ** 2).mean()),
                constant=float(((prior[i] - prob) ** 2).mean()),
            )
        )
    return out


def passed(group):
    return len(group) == 3 and all(
        r["learned"] < r["linear"] and r["brier"] < r["constant"] for r in group
    )


def fit(args):
    torch.manual_seed(args.seed)
    d = stream(args.source, args.device)
    x = d.pop("x")
    y = d["dest"]
    use = d["game"] % 7 != 0
    if not use.any() or not (~use).any():
        raise ValueError("Missing split")
    mu = x[use].mean(0)
    sd = x[use].std(0).clamp_min(0.002)
    x = ((x - mu) / sd).clamp(-7, 7)
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Invalid training value")
    model = Forecast(x.shape[-1]).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00015)
    ordinary = torch.where(use)[0]
    close = torch.where(use & d["near"])[0]

    def pick(ids):
        return ids[torch.randint(len(ids), (768,), device=args.device)]

    for i in range(args.steps):
        j = torch.cat((pick(ordinary), pick(close)))
        pred = model(x[j])
        err = pred[..., :2] + d["ref"][j] - y[j, :, :2]
        loss = torch.sqrt(
            0.001 + err.square().sum(-1)
        ).mean() + 0.39 * F.binary_cross_entropy_with_logits(pred[..., 2], y[j, :, 2])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        schedule.step()
        if i % 1500 == 0:
            print(i, round(loss.item(), 4), flush=True)
    model.eval()
    results = {}
    with torch.inference_mode():
        for name, mask in (("near", d["near"]), ("all", torch.ones_like(use))):
            a = torch.where(~use & mask)[0]
            prior = y[use & mask, :, 2].mean(0)
            pred = torch.cat([model(x[j]) for j in a.split(16384)])
            result = assess(y[a], pred, d["ref"][a], d["old"][a], prior)
            results[name] = result
            for r in result:
                print(name, *(round(v, 5) for v in r.values()), flush=True)
    cfg = dict(
        version=VERSION,
        model=model.cfg,
        fit=len(ordinary),
        steps=args.steps,
        seed=args.seed,
        accepted=passed(results["near"]),
    )
    with args.report.open("x") as f:
        json.dump(dict(settings=cfg, held=results), f, indent=2, allow_nan=False)
    if cfg["accepted"]:
        with args.dest.open("xb") as f:
            np.savez_compressed(
                f,
                **mind.arrays(model, "other."),
                **{"other.mu": mu.cpu().numpy(), "other.sd": sd.cpu().numpy()},
                othercfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            )
    print("accepted", cfg["accepted"])


def read(f, cfg):
    if cfg["version"] != VERSION or not cfg["accepted"]:
        raise ValueError("Unknown or rejected blade predictor")
    net = Forecast(**cfg["model"])
    net.load_state_dict({k: torch.from_numpy(f["other." + k]) for k in net.state_dict()})
    mu, sd = f["other.mu"], f["other.sd"]
    if mu.shape != sd.shape or mu.shape != (cfg["model"]["inputs"],) or not np.all(sd > 0):
        raise ValueError("Bad normalization")
    return net.eval(), mu, sd


@torch.inference_mode()
def predict(bundle, o, one, three):
    net, mu, sd = bundle
    x = torch.from_numpy((signals(o, one, three) - mu) / sd).clamp(-7, 7)
    q = net(x)
    return reference(o) + q[..., :2].numpy(), q[..., 2].sigmoid().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("source", nargs="+", type=Path)
    p.add_argument("--steps", type=int, default=5400)
    p.add_argument("--seed", type=int, default=191333)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    fit(p.parse_args())
