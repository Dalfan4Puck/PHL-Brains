"""Learn a distribution over *observed motions* during PHL challenges.

The different future sweeps are a training loss, never copied movements.
At inference we will track just the first part and look again every tick.
"""

from pathlib import Path
import argparse
import json
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from . import battles, pool, run, mind

SIGMA = ((0.30, 0.22, 0.17), (0.55, 0.38, 0.28), (0.85, 0.52, 0.37))
# At the current pose, in both historical differences and in each geometry
# comparison. Columns 55:59 and 75:79 are the two self-only gaps.
RIVAL = tuple(np.r_[4:8, 15:17, 23:25, 31:35, 37:39, 45:49, 51:53, 59:75, 79:83].tolist())


def blind(x):
    if x.shape[-1] != 83:
        raise ValueError("Unexpected columns")
    out = x.clone()
    out[..., RIVAL] = 0
    return out


class Sweep(nn.Module):
    def __init__(self, width=160, modes=4):
        super().__init__()
        self.cfg = dict(width=width, modes=modes)
        self.sense = nn.Sequential(
            nn.Linear(83, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.logits = nn.Linear(width, modes)
        self.moves = nn.Linear(width, modes * 9)
        self.scale = nn.Linear(width, modes * 3)
        self.register_buffer("unit", torch.tensor(SIGMA))

    def forward(self, x):
        z = self.sense(x)
        logp = self.logits(z).log_softmax(-1)
        value = self.moves(z).reshape(len(z), -1, 3, 3)
        sigma = 0.115 + F.softplus(self.scale(z).reshape(len(z), -1, 3, 1))
        return logp, value * self.unit, sigma * self.unit


def nll(output, y):
    weight, location, width = output
    # Common mixture component for all three times.
    error = ((location - y[:, None]) / width).abs() + torch.log(2 * width)
    return -torch.logsumexp(weight - error.sum((-1, -2)), 1)


def estimate(output):
    """Minimize ambiguity when two equally likely sweeps have opposite signs."""
    logp, modes, _ = output
    prob = logp.exp().unsqueeze(-1).unsqueeze(-1)
    mean = (prob * modes).sum(1)
    peak = modes[torch.arange(len(prob), device=logp.device), logp.argmax(-1)]
    return mean, peak


def forecast(model, x, mu, sd):
    return model(((x - mu) / sd).clamp(-6, 6))


def compute(x, mu, sd, y, w, g, seed, steps, visible, paired=False):
    torch.manual_seed(seed)
    train = g % 7 != 0
    order = torch.where(train)[0]
    model = Sweep().to(g.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.06)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=steps, pct_start=0.08)
    z = ((x - mu) / sd).clamp(-6, 6)
    if not visible:
        z = blind(z)
    unseen = blind(z) if paired else None
    for n in range(steps):
        k = order[torch.randint(len(order), (448,), device=g.device)]
        batch = z[k]
        if paired:
            batch = torch.where(torch.rand((len(k), 1), device=g.device) < 0.40, unseen[k], batch)
        p = model(batch + 0.018 * torch.randn_like(batch))
        val = nll(p, y[k]) / 9
        mean, _ = estimate(p)
        extra = F.smooth_l1_loss(mean, y[k], reduction="none", beta=0.2).mean((1, 2))
        cost = ((val + 0.56 * extra) * w[k]).mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.1)
        opt.step()
        sch.step()
        if (n + 1) % 1000 == 0:
            print("visible", visible, n + 1, round(float(cost.detach()), 4), flush=True)
    return model.eval()


def stats(target, pred):
    error = torch.linalg.vector_norm(pred - target, dim=-1)
    span = target[:, -1, 0]
    projected = pred[:, -1, 0]
    broad = span.abs() >= 0.52
    return dict(
        mae=error.mean(0).tolist(),
        median=error.median(0).values.tolist(),
        direction=float(((span * projected)[broad] > 0).float().mean()),
        predictedBroad=float((projected.abs() >= 0.52).float().mean()),
        distance=torch.linalg.vector_norm(pred, dim=2).median(0).values.tolist(),
    )


@torch.no_grad()
def diagnostic(model, x, mu, sd, y, recent, role, visible):
    z = ((x - mu) / sd).clamp(-6, 6)
    if not visible:
        z = blind(z)
    p = model(z)
    mean, peak = estimate(p)
    cost = nll(p, y) / 9
    rate = recent[:, None] * torch.tensor(battles.FUTURE, device=z.device)[None, :, None] / battles.PAST
    result = {}
    p0 = x[:, 59:61]
    p1 = x[:, 37:39] * 8
    closing = (p0 * p1).sum(-1) < -torch.linalg.vector_norm(p0, dim=1)
    across = (recent[:, 0] * y[:, -1, 0] < -0.12) & (y[:, -1, 0].abs() >= 0.52)
    for key, idx in (
        ("carrier", role == 1),
        ("defender", role == 2),
        ("closing", closing),
        ("turn", across),
        ("both", role > 0),
    ):
        q = y[idx]
        m = mean[idx]
        k = peak[idx]
        result[key] = dict(
            n=len(q),
            nll=float(cost[idx].mean()),
            mean=stats(q, m),
            peak=stats(q, k),
            blend=stats(q, 0.50 * m + 0.50 * k),
            stay=stats(q, torch.zeros_like(q)),
            truth=stats(q, q),
            moving=stats(q, rate[idx]),
        )
        t = result[key]
        print(
            key,
            visible,
            len(q),
            "loss",
            round(t["nll"], 4),
            "4t",
            *(round(t[u]["mae"][1], 4) for u in ("stay", "moving", "mean", "peak", "blend")),
            "sweepDir",
            round(t["blend"]["direction"], 4),
            flush=True,
        )
    return result


def train(a):
    with np.load(a.plays, allow_pickle=False) as pack:
        meta = json.loads(pack["settings"].tobytes())
        if set(np.unique(pack["g"])) != set(pool.GROUPS["learn"]) or meta != dict(
            past=battles.PAST, delay=battles.DELAY, future=list(battles.FUTURE)
        ):
            raise ValueError("Need the PHL practice split")
        x, y, w, g, r, old = (
            torch.as_tensor(pack[k], device=a.device)
            for k in ("x", "target", "weight", "g", "role", "recent")
        )
    train = g % 7 != 0
    mu = x[train].double().mean(0).float()
    sd = x[train].double().std(0).float().clamp_min(0.06)
    res = {}
    print(int(train.sum()), int((~train).sum()), flush=True)
    if a.paired:
        model = compute(x, mu, sd, y, w, g, a.seed, a.steps, True, True)
    for visible, name in ((False, "blind"), (True, "full")):
        if not a.paired:
            model = compute(x, mu, sd, y, w, g, a.seed, a.steps, visible)
        res[name] = diagnostic(model, x[~train], mu, sd, y[~train], old[~train], r[~train], visible)
    full = res["full"]
    passed = {
        k: q["blend"]["mae"][1] < min(q["stay"]["mae"][1], q["moving"]["mae"][1])
        and q["nll"] < res["blind"][k]["nll"]
        for k, q in full.items()
    }
    info = dict(
        meta,
        paired=a.paired,
        model=model.cfg,
        passed=passed,
        seed=a.seed,
        steps=a.steps,
        digest=run.digest(a.plays),
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(spec=info, results=res), f, indent=2, allow_nan=False)
    if passed["both"]:
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f,
                style=np.frombuffer(json.dumps(info, sort_keys=True).encode(), "u1"),
                mu=mu.cpu().numpy(),
                sd=sd.cpu().numpy(),
                **mind.arrays(model),
            )


def read(data, meta, prefix=""):
    model = Sweep(**meta["model"])
    model.load_state_dict({k: torch.from_numpy(data[prefix + k]) for k in model.state_dict()})
    return model.eval(), torch.from_numpy(data[prefix + "mu"]), torch.from_numpy(data[prefix + "sd"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plays", "dest", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--seed", type=int, default=206650)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    train(p.parse_args())
