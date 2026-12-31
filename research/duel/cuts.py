"""Predict a PHL turn using the observed check and with that same opponent masked."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import separation as sep, imitate, pool, run

MASK = imitate.RIVAL + tuple(range(sep.BASE + sep.SOLO, sep.N))
COUNT = len(sep.DELAYS)


class Change(nn.Module):
    def __init__(self, width=160):
        super().__init__()
        self.cfg = dict(width=width)
        self.register_buffer("mask", torch.ones(sep.N))
        self.mask[list(MASK)] = 0
        self.core = nn.Sequential(
            nn.Linear(sep.N + 2, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 9 * COUNT),
        )

    def forward(self, x, role, visible):
        z = x * (self.mask + (1.0 - self.mask) * visible)
        v = self.core(torch.cat([z, role], 1))
        return v.reshape(len(x), COUNT, 9)


def rolecode(role):
    return torch.stack([role == 1, role == 2], 1).float()


def targets(pred, u):
    lateral = pred[:, :, :3].log_softmax(-1)
    r = pred[:, :, 3:6].log_softmax(-1)
    lat = -lateral.gather(2, (u[:, :, 0:1] + 1).long()).squeeze(-1)
    along = -r.gather(2, (u[:, :, 1:2] + 1).long()).squeeze(-1)
    keys = F.binary_cross_entropy_with_logits(pred[:, :, 6:], u[:, :, 2:].float(), reduction="none")
    return lat, along, keys


@torch.inference_mode()
def report(model, x, role, keys, prev, closing, dist, held, games):
    ids = torch.where(held)[0]
    y = keys[ids]
    choice = y[:, :, 0].long() + 1
    known = prev[ids, :1].long() + 1
    typ = role[ids]
    here = rolecode(typ)
    rival = torch.cat([model(z, h, 1.0) for z, h in zip(x[ids].split(8192), here.split(8192))])
    blind = torch.cat([model(z, h, 0.0) for z, h in zip(x[ids].split(8192), here.split(8192))])
    changes = choice != known
    reverse = (choice - 1) * (known - 1) < 0

    def describe(pred):
        t, d, b = targets(pred, y)
        success = (pred[:, :, :3].argmax(-1) == choice).float()
        return torch.stack([success, t, d, b.mean(-1)], -1)

    z0 = describe(blind)
    z1 = describe(rival)

    def stat(where):
        def summary(z):
            if not where.any():
                return None
            return [round(float(v), 6) for v in z[where].mean(0)]

        return dict(
            n=int(where.sum()),
            blind=summary(z0),
            rival=summary(z1),
            hold=round(float((~changes)[where].float().mean()), 5) if where.any() else None,
        )

    def split(which):
        broad = (typ == which)[:, None].expand_as(choice)
        later = broad.clone()
        later[:, 0] = False
        return dict(
            all=stat(later),
            changing=stat(later & changes),
            opposite=stat(later & reverse),
            closing=stat(later & closing[ids, None]),
            early=stat(later & (dist[ids, None] > 4.0)),
            perHorizon=[
                stat(broad & (torch.arange(COUNT, device=ids.device) == k)) for k in range(COUNT)
            ],
            byGame={str(int(k)): stat(later & (games[ids, None] == k)) for k in games[ids].unique()},
        )

    return {name: split(r) for r, name in [(1, "carrier"), (2, "defender")]}


def qualifies(r):
    def wins(z):
        return z["n"] >= 40 and z["rival"][0] > z["blind"][0] and z["rival"][1] < z["blind"][1]

    return wins(r["all"]) and wins(r["closing"]) and wins(r["changing"])


def train(a):
    torch.manual_seed(a.seed)
    with np.load(a.collection, allow_pickle=False) as f:
        meta = json.loads(f["settings"].tobytes())
        if meta != {"after": sep.END, "rivalDelay": 3, "horizons": list(sep.DELAYS)}:
            raise ValueError("Wrong clocks")
        if not np.isin(f["game"], pool.GROUPS["learn"]).all():
            raise ValueError("Practice games only")
        x, role, u, previous, weight, closing, dist, game = [
            torch.as_tensor(f[k], device=a.device)
            for k in ("x", "role", "u", "previous", "weight", "closing", "distance", "game")
        ]
    held = game % 7 == 0
    fit = torch.where(~held)[0]
    if not len(fit) or not held.any() or not torch.isfinite(x).all():
        raise ValueError("Missing training or check")
    meta.update(
        source=run.digest(a.collection),
        fit=len(fit),
        check=int(held.sum()),
        steps=a.steps,
        seed=a.seed,
        changes=a.changes,
    )
    print(meta, flush=True)
    mu = x[fit].mean(0)
    sd = x[fit].std(0).clamp_min(0.07)
    x = ((x - mu) / sd).clamp(-6, 6)
    m = Change().to(a.device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0018, weight_decay=0.02)
    ramp = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0024, a.steps, pct_start=0.12, final_div_factor=8.0
    )
    timing = torch.tensor([0.42, 1.0, 1.0, 0.92], device=a.device)
    roles = rolecode(role)
    for step in range(a.steps):
        k = fit[torch.randint(len(fit), (1536,), device=a.device)]
        visible = (torch.rand(len(k), 1, device=a.device) > 0.40).float()
        z = m(x[k], roles[k], visible)
        lat, drive, keys = targets(z, u[k])
        emphasize = 1.0 + (a.changes - 1.0) * (u[k, :, 0] != previous[k, :1])
        loss = ((emphasize * lat + 0.42 * drive + 0.44 * keys.sum(-1)) * timing * weight[k, None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        ramp.step()
        if step % 600 == 599:
            print(step + 1, round(float(loss.detach()), 4), flush=True)
    meta["model"] = m.cfg
    result = report(m.eval(), x, role, u, previous, closing, dist, held, game)
    meta["passed"] = {k: qualifies(v) for k, v in result.items()}
    with a.report.open("x") as f:
        json.dump(dict(details=meta, results=result), f, indent=2)
    for name, r in result.items():
        print(name, meta["passed"][name])
        for typ in ["all", "closing", "changing", "opposite"]:
            w = r[typ]
            print(typ, w["n"], w["hold"], w["blind"][:2], w["rival"][:2])
    if not any(meta["passed"].values()):
        return
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            turns=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"),
            mean=mu.cpu().numpy(),
            std=sd.cpu().numpy(),
            **{k: v.cpu().numpy() for k, v in m.state_dict().items()},
        )


def read(f, info, prefix=""):
    if info["horizons"] != list(sep.DELAYS) or info["rivalDelay"] != 3:
        raise ValueError("Incompatible clocks")
    net = Change(**info["model"])
    mask = net.mask.clone()
    net.load_state_dict({k: torch.from_numpy(f[prefix + k]) for k in net.state_dict()})
    if not torch.equal(net.mask, mask):
        raise ValueError("Incompatible rival mask")
    return net.eval(), torch.from_numpy(f[prefix + "mean"]), torch.from_numpy(f[prefix + "std"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("collection", "out", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--changes", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=3350)
    p.add_argument("--seed", type=int, default=217653)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    train(p.parse_args())
