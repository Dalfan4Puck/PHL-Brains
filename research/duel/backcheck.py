"""A learned response to being passed. Train and choose on development starts only."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import mind
from .pursuit import ACTIONS


class Chase(nn.Module):
    def __init__(self, inputs, width=176):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.first = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Dropout(0.045),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.score = nn.Linear(width, len(ACTIONS))
        self.decision = nn.Linear(width, len(ACTIONS))
        self.sense = nn.Linear(width, 4)

    def forward(self, x):
        h = self.first(x)
        return self.decision(h), self.score(h), self.sense(h)


def read(f, cfg):
    model = Chase(**cfg["cfg"])
    model.load_state_dict({k: torch.from_numpy(f["chase." + k]) for k in model.state_dict()})
    return model.eval(), f["cmu"], f["csd"], cfg


def choose(net, x, history):
    model, mu, sd, meta = net
    logits, gain, aux = model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
    vote = (logits + 0.55 * gain).softmax(1)[0].numpy()
    late, reach = map(float, aux[0, :2].sigmoid())
    if history is not None:
        last, old = history
        vote = 0.62 * vote + 0.38 * last
        late = max(late, 0.85 * old)
    return (vote, late), reach, meta


def learn(args):
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with np.load(args.examples, allow_pickle=False) as z:
        x, scores, info, ok = [
            torch.as_tensor(z[k], device=args.device) for k in ("x", "utility", "info", "mask")
        ]
    game, late, lead, toward, age, reach = info.T
    if ((game < 1) | (game > 40) | (game % 8 == 0)).any():
        raise ValueError("Check training mask")
    other = game % 7 == 0
    ids = torch.where(~other)[0]
    v = other & ok & (late > 0)
    mu = x[ids].double().mean(0).float()
    sd = x[ids].double().std(0).float().clamp_min(0.07)
    x = ((x - mu) / sd).clamp(-6, 6)
    quality = scores - scores.mean(1, keepdim=True)
    norm = quality.std(1)
    act = (quality / norm[:, None].clamp(0.095, 2.8)).clamp(-3.2, 3.2)
    classes = (act * 3.05).softmax(1)
    weight = (
        ok
        * (0.28 + 0.72 * late)
        * (0.7 + 0.30 * (age / 30).clamp(0, 1))
        * (0.57 + 0.43 * (norm / 1.6).clamp(0, 1))
    )
    y = torch.stack([late, reach, (lead / 5).clamp(-1, 2), (toward / 7).clamp(-1.5, 2)], 1)
    net = Chase(x.shape[1]).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.04)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0024, total_steps=args.steps, pct_start=0.10)
    for _ in range(args.steps):
        j = ids[torch.randint(len(ids), (1280,), device=args.device)]
        policy, gain, extra = net(x[j])
        conf = F.binary_cross_entropy_with_logits(extra[:, :2], y[j, :2])
        race = F.smooth_l1_loss(extra[:, 2:], y[j, 2:], beta=0.15)
        vote = F.cross_entropy(policy, classes[j], reduction="none")
        value = F.smooth_l1_loss(gain, act[j], beta=0.24, reduction="none").mean(1)
        loss = ((vote + 0.58 * value) * weight[j]).mean() + 0.45 * conf + 0.58 * race
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.25)
        opt.step()
        scheduler.step()
    with torch.inference_mode():
        policy, gain, extra = net.eval()(x)
        gate = extra[other, 0] > 0
        print("late", len(gate), float((gate == (late[other] > 0.5)).float().mean()), flush=True)
        pick = (policy + 0.55 * gain)[v].argmax(-1)
        chosen = scores[v].gather(1, pick[:, None])[:, 0]
        best = scores[v].max(1).values
        neutral = scores[v, 1]
        print(
            "held games",
            len(chosen),
            float((chosen - neutral).mean()),
            float((best - neutral).mean()),
            torch.bincount(pick, minlength=len(ACTIONS)).cpu().numpy(),
            flush=True,
        )
    with np.load(args.parent, allow_pickle=False) as f:
        d = dict(f)
    cfg = json.loads(d["settings"].tobytes())
    if cfg["format"] != "duel-press-1" or "chase" in cfg or "late" in cfg:
        raise ValueError("Unmatched parent")
    cfg["chase"] = dict(
        cfg=net.cfg, limit=args.limit, seed=args.seed, steps=args.steps, fit=int((ok & ~other).sum())
    )
    d.update(mind.arrays(net, "chase."))
    d.update(
        settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
        cmu=mu.cpu().numpy(),
        csd=sd.cpu().numpy(),
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("examples", "parent", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--limit", type=float, default=0.53)
    p.add_argument("--seed", type=int, default=53300)
    p.add_argument("--steps", type=int, default=2350)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
