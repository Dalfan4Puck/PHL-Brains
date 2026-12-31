"""Learn when a small touch can keep the puck away or break a carry.
Contrast a change with the *same* initial wrist. Keep the unchanged wrist
among the actions and discount lessons where practice replay was inaccurate.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import adjust, mind
from .rivals import STEPS


class Reaction(nn.Module):
    def __init__(self, inputs, width=160):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.trunk = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.065),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.step = nn.Linear(width, len(STEPS) * 2)

    def forward(self, x):
        return self.step(self.trunk(x)).reshape(len(x), 2, len(STEPS))


def load(values, spec):
    models = []
    for i in range(spec["count"]):
        net = Reaction(**spec["cfg"])
        net.load_state_dict({k: torch.from_numpy(values[f"tap{i}." + k]) for k in net.state_dict()})
        models.append(net.eval())
    return models, values["tmu"], values["tsd"], spec


def ranking(fits, penalty=0.07):
    # Estimate a conservative relative gain. Different initializations can
    # disagree about a chance. No reward is paid for changing a request.
    delta = fits - fits[..., :1]
    value = delta.mean(0) - 0.43 * delta.std(0, unbiased=False)
    size = torch.tensor(STEPS, device=value.device).square().sum(1) / 25.0
    return value - penalty * size


def infer(bundle, x, o, prior, order, belief, carry_read, late):
    members, mu, sd, spec = bundle
    z = adjust.features(x, o, prior, order)
    entry = torch.from_numpy(((z - mu) / sd).clip(-6, 6))
    score = ranking(torch.stack([m(entry) for m in members]))[0]
    # Predict impulse, never a sequence. The next choice uses the actual
    # feedback after this request. No hardcoded left/right cycle.
    me, other = float(belief[0, 1]), float(belief[0, 2])
    secure = float(carry_read[1]) if carry_read is not None else 0.0
    risk = float(belief[0, 10])
    defend = other * min(1.0, 2.8 * float(belief[0, 6])) * late
    attack = me * secure * min(1.0, 2.1 * risk)
    mode = int(defend > attack)
    confidence = min(1.0, max(0.0, (max(attack, defend) - 0.14) * 1.4))
    gain = confidence * spec["gains"][mode]
    q = score[mode]
    margin = float(q.max())
    chance = min(1.0, max(0.0, (margin - spec["limits"][mode]) / 0.45))
    direction = q.mul(5.3).softmax(0).numpy() @ STEPS
    return direction * gain * chance, [float(mode), confidence, margin, gain * chance]


def examples(z):
    if not np.array_equal(z["options"], STEPS):
        raise ValueError("Wrong action order")
    x = z["x"]
    g = z["route"][:, 0]
    side = z["who"] - 1
    if (g % 8 == 0).any() or not np.isin(g, range(1, 41)).all() or not np.isin(side, [0, 1]).all():
        raise ValueError("Not paired practice")
    # The fitted board can miss a collision. Discount by early agreement
    # on the unaltered branch only, never by the outcome of an alternative.
    f = np.array([0.47, 0.30, 0.16, 0.07], "f")
    trace = np.exp(-5 * z["miss"]) @ f
    confidence = trace * (0.15 + 0.85 * (z["agreement"] @ f))
    y = z["value"]
    scale = np.ptp(y, axis=1)
    weight = (0.23 + 0.77 * confidence) * (0.30 + 0.70 * (scale / 1.25).clip(0, 1))
    return x, y, weight, g, side


def fit(a):
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    with np.load(a.labels, allow_pickle=False) as f:
        x, y, w, g, role = [torch.as_tensor(z, device=a.device) for z in examples(f)]
    test = g % 7 == 0
    rows = torch.where(~test)[0]
    mu = x[rows].double().mean(0).float()
    sd = x[rows].double().std(0).float().clamp_min(0.04)
    x = ((x - mu) / sd).clamp(-6, 6)
    targets = (y - y[:, :1]).clamp(-5, 5)
    votes = torch.softmax((y - y.mean(1, keepdim=True)) * 2.1, 1)
    members = []
    for i in range(a.count):
        net = Reaction(x.shape[-1]).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.04)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0022, total_steps=a.steps, pct_start=0.10)
        for _ in range(a.steps):
            j = rows[torch.randint(len(rows), (768,), device=a.device)]
            z = net(x[j])[torch.arange(len(j), device=a.device), role[j].long()]
            d = z - z[:, :1]
            v = F.smooth_l1_loss(d, targets[j], reduction="none", beta=0.65).mean(1)
            choice = F.cross_entropy(z * 2.1, votes[j], reduction="none")
            # Preserve a useful gradient on uncommon actions with a large
            # consequence, including a weak-side sweep or a late clearance.
            sq = F.mse_loss(d, targets[j], reduction="none").mean(1)
            loss = ((v + 0.16 * sq + 0.40 * choice) * w[j]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.25)
            opt.step()
            sched.step()
        members.append(net.eval())
    print("training", len(rows), "diagnostics", int(test.sum()), flush=True)
    with torch.inference_mode():
        q = ranking(torch.stack([m(x[test]) for m in members]))
        for k in (0, 1):
            idx = role[test] == k
            leg = q[idx, k]
            advantage = targets[test][idx].gather(1, leg.argmax(1)[:, None]).flatten()
            for threshold in (0.08, 0.24, 0.45, 0.70):
                use = leg.amax(1) > threshold
                if use.any():
                    print(
                        k,
                        threshold,
                        int(use.sum()),
                        round(float(advantage[use].mean()), 3),
                        round(float((advantage[use] > 0.12).float().mean()), 3),
                        round(float((advantage[use] < -0.12).float().mean()), 3),
                        flush=True,
                    )
    with np.load(a.parent, allow_pickle=False) as f:
        d = dict(f)
    cfg = json.loads(d["settings"].tobytes())
    if "response" in cfg or cfg["format"] != "duel-press-1":
        raise ValueError("Wrong parent")
    cfg["response"] = dict(
        cfg=members[0].cfg,
        fit=len(rows),
        count=len(members),
        seed=a.seed,
        steps=a.steps,
        gains=a.gains,
        limits=a.limits,
    )
    for i, net in enumerate(members):
        d.update(mind.arrays(net, f"tap{i}."))
    d.update(
        tmu=mu.cpu().numpy(),
        tsd=sd.cpu().numpy(),
        settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("labels", "parent", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1950)
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--gains", type=float, nargs=2, default=[0.94, 0.95])
    p.add_argument("--limits", type=float, nargs=2, default=[0.23, 0.21])
    p.add_argument("--seed", type=int, default=107177)
    torch.set_num_threads(1)
    fit(p.parse_args())
