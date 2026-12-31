"""Learn a possession estimate to select between the two neural wrist policies."""

from pathlib import Path
import argparse
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .student import Wrist, load, save
from .fit import prepare, CLOCK


class Routed(torch.nn.Module):
    def __init__(self, receiver, carrier, judge):
        super().__init__()
        self.config = dict(receiver=receiver, carrier=carrier, judge=judge)
        for conf in (receiver, carrier, judge):
            if conf["inputs"] != receiver["inputs"]:
                raise ValueError("Different sensors")
        self.receiver = Wrist(**receiver)
        self.carrier = Wrist(**carrier)
        self.judge = Wrist(**judge)
        self.register_buffer("gain", torch.ones(receiver["inputs"]))
        self.register_buffer("bias", torch.zeros(receiver["inputs"]))

    def forward(self, x, state=None):
        sr, sc, sj = (None, None, None) if state is None else state
        receiver, sr = self.receiver(x, sr)
        carrier, sc = self.carrier((x * self.gain + self.bias).clamp(-6.0, 6.0), sc)
        phase, sj = self.judge(x, sj)
        # Confidence band avoids mixing tentative corrections when still
        # approaching the puck. Each recurrent model tracks the same played inputs.
        weight = ((phase[..., 0:1].sigmoid() - 0.32) / 0.46).clamp(0.0, 1.0)
        control = torch.lerp(receiver[..., :31], carrier[..., :31], weight)
        return torch.cat((control, weight, phase), -1), (sr, sc, sj)


def lessons(d):
    x, _, w, g = prepare(d, True)
    sizes = np.diff(d["cuts"])
    now = np.repeat(d["tcuts"][:-1], sizes)
    k = now + CLOCK[np.arange(len(d["obs"])) - np.repeat(d["cuts"][:-1], sizes)]
    own, tap, speed, back, fore = d["trace"].astype("f").T
    c = np.column_stack([own, own * tap, own * speed, own * back, own * fore])
    total = np.vstack([np.zeros(5), np.cumsum(c, 0)])

    # Targets use evidence up to but excluding the current action. The game
    # player estimates these from ordinary puck, stick and skater observations.
    def past(a, b):
        return total[np.maximum(now, k - a)] - total[np.maximum(now, k - b)]

    recent = past(0, 22)
    carry = past(0, 60)
    old = past(22, 60)
    held = past(0, 1)[:, 0]
    stable = (carry[:, 0] >= 35) & (recent[:, 1] > 0) & (old[:, 1] > 0) & (recent[:, 0] >= 15)
    scorecard = np.column_stack(
        [
            stable,
            held,
            recent[:, 1] > 0,
            recent[:, 2] / 22.0,
            carry[:, 0] / 60.0,
            carry[:, 3] > 0,
            carry[:, 4] > 0,
            (carry[:, 0] >= 40) & (carry[:, 2] >= 30),
        ]
    )
    out = np.zeros(x.shape[:2] + (scorecard.shape[1],), "f")
    out[np.arange(x.shape[1]) < sizes[:, None]] = scorecard
    return x, out, w, g


def train(args):
    torch.manual_seed(2208)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    r, mr, sr, nr = load(args.receiver)
    c, mc, sc, nc = load(args.carrier)
    if not nr.get("opposed") or not nc.get("renewal"):
        raise ValueError("Need opposed and follow-up wrists")
    data = []
    sha = hashlib.sha256()
    for folder in args.data:
        for file in sorted(folder.glob("ice-*/link-*.npz")):
            with np.load(file, allow_pickle=False) as q:
                d = dict(q)
                for name in ("ctrl", "trace", "coord"):
                    sha.update(d[name].tobytes())
                data.append(lessons(d))
    x, y, w, g = map(np.concatenate, zip(*data, strict=True))
    del data
    assert np.isin(g, np.arange(1, 41)).all()
    x = np.clip((x - mr) / sr, -6, 6)
    w = (w[..., 0] > 0).astype("f")
    check = g % 8 == 0

    def group(t):
        return [torch.tensor(q[t], device=args.device) for q in (x, y, w)]

    fit = group(~check)
    validation = group(check)
    notes = dict(
        kind="lesson2",
        opposed=True,
        router=True,
        seed=2208,
        training=sha.hexdigest(),
        clips=len(g),
        fit=int(w[~check].sum()),
        check=int(w[check].sum()),
        receiver=hashlib.sha256(args.receiver.read_bytes()).hexdigest(),
        carrier=hashlib.sha256(args.carrier.read_bytes()).hexdigest(),
    )
    print(notes, flush=True)
    m = Wrist(x.shape[-1], width=96, memory=64, outputs=8).to(args.device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.003, fused=args.device == "cuda")
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0028, total_steps=args.steps, pct_start=0.08)
    args.out.mkdir(parents=True, exist_ok=False)
    best = 1e9
    for i in range(args.steps):
        m.train()
        ix = torch.randint(0, len(fit[0]), (96,), device=args.device)
        b, targets, mask = [t[ix] for t in fit]
        p, _ = m(b)
        all_loss = F.binary_cross_entropy_with_logits(p, targets, reduction="none")
        loss = ((all_loss[:, :, 0] + 0.6 * all_loss[:, :, 1:].mean(-1)) * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        lr.step()
        if (i + 1) % 300 and i + 1 != args.steps:
            continue
        m.eval()
        with torch.inference_mode():
            b, targets, mask = validation
            logit = torch.cat([m(a)[0][:, :, 0] for a in b.split(128)])[mask.bool()]
            labels = targets[:, :, 0][mask.bool()]
            err = F.binary_cross_entropy_with_logits(logit, labels).item()
            a = logit > 0
            overlap = (a & labels.bool()).sum().item()
            print(
                i + 1,
                round(err, 5),
                "precision recall",
                round(overlap / max(1, int(a.sum())), 3),
                round(overlap / max(1, int(labels.sum())), 3),
            )
            if err < best:
                best = err
                # Building the inference package must not affect later minibatches.
                with torch.random.fork_rng(devices=[]):
                    model = Routed(r.config, c.config, m.config)
                model.receiver.load_state_dict(r.state_dict())
                model.carrier.load_state_dict(c.state_dict())
                model.judge.load_state_dict(m.state_dict())
                model.gain.copy_(torch.from_numpy(sr / sc))
                model.bias.copy_(torch.from_numpy((mr - mc) / sc))
                save(
                    args.out / f"select-{i + 1}.npz",
                    model,
                    mr,
                    sr,
                    dict(**notes, steps=i + 1, validation=best),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receiver", type=Path)
    p.add_argument("carrier", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("data", nargs="+", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", default=3000, type=int)
    train(p.parse_args())
