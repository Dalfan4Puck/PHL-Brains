"""Learn when different skating routes lead to a better contest or a safer carry."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import actor, mind


class Paths(nn.Module):
    def __init__(self, inputs, width=160):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.trunk = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.legs = nn.Linear(width, 2 * len(actor.ACTIONS) + 1)

    def forward(self, x):
        y = self.legs(self.trunk(x))
        return y[:, :18], y[:, 18:36], y[:, 36]


def save(parent, dest, net, mu, sd, meta):
    with np.load(parent, allow_pickle=False) as f:
        d = dict(f)
    cfg = json.loads(d["settings"].tobytes())
    if cfg["format"] != "duel-press-1" or "paths" in cfg:
        raise ValueError("Expected an initial defender")
    cfg["paths"] = dict(cfg=net.cfg, **meta)
    d["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    d.update(pmu=mu.cpu().numpy(), psd=sd.cpu().numpy(), **mind.arrays(net, "path."))
    with dest.open("xb") as f:
        np.savez_compressed(f, **d)


def read(f, meta):
    net = Paths(**meta["cfg"])
    net.load_state_dict({k: torch.from_numpy(f["path." + k]) for k in net.state_dict()})
    return net.eval(), f["pmu"], f["psd"], meta


def scores(y):
    policy, utility, odds = y
    return policy + 0.50 * utility, odds.sigmoid()


def choose(model, x, prev):
    net, mu, sd, meta = model
    y = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
    vote, odds = scores(y)
    opinion = vote.softmax(1).numpy()[0]
    if prev is not None:
        opinion = 0.58 * opinion + 0.42 * prev
    return opinion, float(odds[0]), meta


def train(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with np.load(a.values, allow_pickle=False) as f:
        if not np.array_equal(f["options"], actor.ACTIONS):
            raise ValueError("Wrong moves")
        if not np.isin(f["route"][:, 0], [i for i in range(1, 41) if i % 8]).all():
            raise ValueError("Wrong games")
        x, who, reward, source = [
            torch.as_tensor(f[k], device=a.device) for k in ("x", "who", "reward", "route")
        ]
    ix = torch.arange(len(x), device=x.device)
    val = source[:, 0] % 7 == 0
    fit = ix[~val]
    mu = x[fit].double().mean(0).float()
    sd = x[fit].double().std(0).float().clamp(min=0.05)
    x = ((x - mu) / sd).clamp(-6, 6)
    q = reward[:, 1:]
    gain = q.amax(1) - reward[:, 0]
    avg = q.mean(1, keepdim=True)
    size = q.std(1, keepdim=True)
    advantage = ((q - avg) / size.clamp(0.07, 0.58)).clamp(-3.0, 4.0)
    act = (advantage * 2.45).softmax(-1)
    useful = (gain > 0.095).float()
    weight = 0.48 + size[:, 0].clamp(max=0.4) + gain.clamp(0, 1.0)
    net = Paths(x.shape[1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0024, pct_start=0.10, total_steps=a.steps)
    for i in range(a.steps):
        j = fit[torch.randint(len(fit), (896,), device=x.device)]
        policy, value, odds = net(x[j])
        qloss = F.smooth_l1_loss(value, advantage[j], reduction="none", beta=0.35).mean(1)
        ploss = F.cross_entropy(policy, act[j], reduction="none")
        confidence = F.binary_cross_entropy_with_logits(odds, useful[j], reduction="none")
        loss = ((ploss + qloss + 0.42 * confidence) * weight[j]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
    with torch.inference_mode():
        vote, risk = scores(net.eval()(x))
        pick = vote.argmax(-1)
        change = q[ix, pick] - reward[:, 0]
        for group in (1, 2):
            keep = val & (who == group)
            for floor in (0.0, 0.45, 0.70):
                use = keep & (risk >= floor)
                t = change[use]
                print(
                    group,
                    floor,
                    len(t),
                    float(t.mean()),
                    int((t > 0.04).sum()),
                    int((t < -0.04).sum()),
                    flush=True,
                )
    save(
        a.parent,
        a.dest,
        net,
        mu,
        sd,
        dict(seed=a.seed, steps=a.steps, attack=a.attack, chase=a.chase, examples=len(fit)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("values", "parent", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=8420)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1680)
    p.add_argument("--attack", type=float, default=0.0)
    p.add_argument("--chase", type=float, default=1.0)
    train(p.parse_args())
