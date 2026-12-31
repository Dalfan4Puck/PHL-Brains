"""Predict a return rather than treating current possession as a promise of another second."""

from pathlib import Path
import argparse
import json
import torch
from torch import nn
import numpy as np
from . import compete, pool, run, lead

WIDTH = 70
TARGETS = len(compete.FIELDS)


class Contest(nn.Module):
    def __init__(self, width=112, inputs=WIDTH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, TARGETS),
        )

    def forward(self, v):
        return self.net(v)


def input_size(mode):
    return compete.select(np.empty((1, WIDTH)), mode).shape[1]


def active(x, mode):
    # Same architecture and seeds. The masked models never see the held columns.
    n = WIDTH + 4 if mode == "approach" else input_size(mode)
    if n > x.shape[-1]:
        raise ValueError("Missing pressure features")
    if n == x.shape[-1]:
        return x
    v = x.clone()
    v[..., n:] = 0
    return v


def quality(pred, truth, mask):
    p = pred[mask]
    y = truth[mask]
    return dict(
        n=len(p),
        auc=lead.auc(y > 0.5, p),
        brier=float(((p - y) ** 2).mean()),
        forecast=float(p.mean()),
        rate=float(y.mean()),
    )


def trial(x, y, mode, train, seed, steps):
    torch.manual_seed(seed)
    device = x.device
    m = Contest(inputs=x.shape[-1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0018, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0024, steps, pct_start=0.12)
    ids = torch.where(train)[0]
    w = torch.tensor([2.0, 2.0, 1.0, 1.0, 0.8, 0.8, 0.4, 0.48, 0.48, 0.32, 1.0, 1.0], device=device)
    for t in range(steps):
        k = ids[torch.randint(len(ids), (1536,), device=device)]
        target = y[k]
        visible = active(x[k], mode)
        out = m(visible)
        # Put additional weight on recovering a contest, not on the frequency of a check.
        emphasis = 1.0 + 2.4 * target[:, 9] + 2.0 * (target[:, 7] + target[:, 8])
        cost = nn.functional.binary_cross_entropy_with_logits(out, target, reduction="none")
        loss = ((cost * w)[:, :7].mean(1) * emphasis).mean() + 0.6 * (cost * w)[:, 7:].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m.eval()


def train(a):
    torch.manual_seed(a.seed)

    def tensor(v):
        return torch.as_tensor(v, device=a.device)

    with np.load(a.raw, allow_pickle=False) as f:
        meta = json.loads(f["settings"].tobytes())
        if (
            meta["fields"] != list(compete.FIELDS)
            or meta["horizon"] != compete.HORIZON
            or not np.isin(f["row"][:, 0], pool.GROUPS["learn"]).all()
        ):
            raise ValueError("Wrong training pool")
        x = tensor(f["x"])
        y = tensor(f["y"])
        fit = tensor(f["row"][:, 0] % 7 != 0)
        poke = f["poked"][~fit.cpu().numpy()]
    check = ~fit
    if x.shape[1] != WIDTH or not torch.isfinite(x).all() or not poke.any() or not fit.any():
        raise ValueError("Need complete practice")
    meta.update(
        steps=a.steps, seed=a.seed, source=run.digest(a.raw), fit=int(fit.sum()), held=int(check.sum())
    )
    ref = x[check, 1].cpu().numpy()
    truth = y[check].cpu().numpy()
    mu = x[fit].mean(0)
    sd = x[fit].std(0).clamp_min(0.04)
    x = ((x - mu) / sd).clamp(-6, 6)
    print(meta, flush=True)
    all_checks = truth[:, 7] > 0.5
    stats = {
        "current": dict(
            poke=quality(ref, truth[:, 0], poke), allHits=quality(ref, truth[:, 0], all_checks)
        )
    }
    print("current", stats["current"]["poke"], flush=True)
    values = dict(mean=mu.cpu().numpy(), std=sd.cpu().numpy())
    for mode in compete.PROBES:
        model = trial(x, y, mode, fit, a.seed, a.steps)
        with torch.inference_mode():
            p = torch.cat([model(active(v, mode)).sigmoid() for v in x[check].split(8192)]).cpu().numpy()
        stats[mode] = dict(
            poke=quality(p[:, 0], truth[:, 0], poke),
            allHits=quality(p[:, 0], truth[:, 0], all_checks),
            win=quality(p[:, 4], truth[:, 4], poke),
            next=quality(p[:, 0], truth[:, 0], np.ones(len(p), bool)),
            scramble=quality(p[:, 0], truth[:, 0], truth[:, 9] > 0.5),
        )
        print(
            mode,
            [(k, round(w["auc"], 4), round(w["brier"], 4)) for k, w in stats[mode].items()],
            flush=True,
        )
        values.update({mode + "." + k: v.cpu().numpy() for k, v in model.state_dict().items()})
    with a.report.open("x") as f:
        json.dump(dict(meta=meta, stats=stats), f, indent=2, allow_nan=False)
    values["meta"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1")
    with a.out.open("xb") as f:
        np.savez_compressed(f, **values)


def read(f, mode, prefix=""):
    if mode not in compete.PROBES:
        raise ValueError("Unknown view")
    model = Contest()
    model.load_state_dict({k: torch.from_numpy(f[prefix + mode + "." + k]) for k in model.state_dict()})
    return model.eval(), torch.from_numpy(f[prefix + "mean"]), torch.from_numpy(f[prefix + "std"]), mode


def predict(x, weights):
    model, mean, std, mode = weights
    return model(active(((x - mean) / std).clamp(-6, 6), mode)).sigmoid()


def scores(plays):
    good = np.array([r["denial"] for r in plays], bool)
    ours = np.array([r["win"] for r in plays], bool)
    if not len(good):
        return {}

    def evaluate(name):
        preds = np.asarray([r[name] for r in plays])
        return quality(preds, good, np.ones(len(good), bool))

    info = dict(n=len(good), denial=int(good.sum()), hold=int(ours.sum()))
    info["current"] = evaluate("now")
    for mode in compete.PROBES:
        info[mode] = evaluate(mode)
        p = np.asarray([r["hold." + mode] for r in plays])
        info["take." + mode] = lead.auc(ours, p)
    return info


@torch.inference_mode()
def audit(a):
    with np.load(a.model, allow_pickle=False) as f:
        models = {m: read(f, m) for m in compete.PROBES}
    out = {}
    for name in a.sets:
        raw = json.loads((a.reports / (name + "All.json")).read_bytes())["byStart"]
        checks = []
        for key, info in raw.items():
            if not info["events"]["defender"]["hits"]:
                continue
            folder = a.root / name / key
            idx = 1 - info["meta"]["carrier"] // 5
            with np.load(folder / "views.npz", allow_pickle=False) as f:
                o = f["obs"][:, idx]
                r = f[f"read_{idx}"][:, :3]
            events = {q["tick"]: q for q in info["events"]["defender"]["hits"]}
            for hit in lead.data(folder, info):
                t = hit["second"]
                feat = compete.features(*[v[t - j : t - j + 1] for v in (o, r) for j in (0, 1, 3)])
                row = dict(
                    name=key,
                    denial=hit["denial"],
                    win=events[hit["hit"]]["held"],
                    hit=hit["hit"],
                    behind=hit["beaten"],
                    now=float(r[t, 1]),
                    game=info["meta"]["opening"].split("-")[1],
                )
                for mode, weights in models.items():
                    p = predict(torch.from_numpy(feat), weights)[0]
                    row[mode] = float(p[0])
                    row["hold." + mode] = float(p[4])
                checks.append(row)
        rows = [r for r in checks if r["game"] != "G081"]
        total = scores(rows)
        rear = scores([r for r in rows if r["behind"]])
        print(
            name,
            *[
                (z["n"], [round(z[v]["auc"], 3) for v in ("current", *compete.PROBES)])
                for z in (total, rear)
            ],
            flush=True,
        )
        out[name] = dict(
            all=total,
            behind=rear,
            allChecksIncludingExample=checks,
            goalsFor=sum(v["defender"]["gf"] for v in raw.values()),
            goalsAgainst=sum(v["defender"]["ga"] for v in raw.values()),
        )
    with a.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("train")
    for k in ("raw", "out", "report"):
        t.add_argument(k, type=Path)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--seed", type=int, default=76857)
    t.add_argument("--steps", type=int, default=2720)
    t.set_defaults(fn=train)
    r = sub.add_parser("audit")
    for k in ("model", "root", "reports", "out"):
        r.add_argument(k, type=Path)
    r.add_argument("sets", nargs="+")
    r.set_defaults(fn=audit)
    torch.set_num_threads(1)
    opts = p.parse_args()
    opts.fn(opts)
