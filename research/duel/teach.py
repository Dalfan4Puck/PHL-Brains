"""Distil CTU contests and estimated skating arcs into one small defensive policy."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.mentor import student
from . import actor, coach, data, mind


def samples(files, reader, device, side=2, block=256, far=False):
    model, mu, sd, _ = reader
    model.to(device)
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            q = dict(f)
        games = q["row"][:, 0]
        if np.any((games < 1) | (games > 40)):
            raise ValueError("Training games only")
        use = np.flatnonzero(games % 8 != 0)
        for start in range(0, len(use), block):
            ids = use[start : start + block]
            o = data.expand(q["view"][ids])
            one, three = mind.past(o, 1), mind.past(o, 3)
            label = q["owner"][ids]
            valid = q["valid"][ids]
            actual = q["controls"][ids, :, 1]
            prior = mind.past(actual, 1)
            prior[:, 0, :5] = 0
            prior[:, 0, 5:8] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
            x = mind.perception(o, one, three)
            with torch.no_grad():
                pred = (
                    mind.summary(model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device))[0])
                    .cpu()
                    .numpy()
                )
            take = valid & ((label == side) | (pred[..., side] > 0.23))
            if not take.any():
                continue
            # Observed future is a training label only. Use the forecast at truncated ends.
            traj = pred[..., 11:].reshape(*label.shape, -1, 2) * mind.SCALES[:, None]
            reference = mind.forecast(o)
            can = (np.arange(label.shape[1])[:, None] + mind.HORIZONS) < valid.sum(1)[:, None, None]
            traj = traj + 0.56 * can[..., None].astype("f") * (reference - traj)
            traj = traj[take] * student.flip(o[take][:, 10])[:, None, :2]
            steps = label.shape[1]
            future = np.minimum(np.arange(steps)[:, None] + np.arange(1, 18), steps - 1)
            watch = label[:, future]
            values = watch[take]
            batch = dict(
                x=actor.scene(o[take], one[take], three[take], pred[take], prior[take]),
                o=o[take],
                previous=prior[take],
                teacher=q["controls"][ids, :, 0][take],
                actual=actual[take],
                future=traj,
                spin=(actor.turnrate(o, one, three)[..., 0] * o[..., 10])[take],
                score=np.stack([q["touch"][ids][take][:, 2], (values == 1).mean(1)], 1).astype("f"),
                belief=pred[take],
                weight=np.where(label[take] == side, 1.0, 0.43).astype("f"),
            )
            if far:
                # Offline route traces, always in the hand-normalized current
                # frame. Blend genuine future and extrapolated lines because
                # taking a different route changes the opponent's future.
                steps = np.arange(9, 64, 9)
                count = valid.sum(1)[:, None]
                future = mind.forecast(o, steps)
                length = count - np.arange(o.shape[1])[None, :] - 1
                horizon = np.minimum(length[..., None], steps).clip(0)
                velocity = 0.73 * o[..., 84:86] + 0.27 * o[..., 19:21]
                a = o[..., 33:35] - o[..., 15:17]
                direct = a / mind.norm(a).clip(0.5)
                v = 0.85 * velocity + 0.15 * direct * mind.norm(velocity)
                extra = future - v[..., None, :] * (horizon[..., None] / 30.0).astype("f")
                future = v[..., None, :] * (steps[:, None] / 30.0).astype("f") + 0.69 * extra.clip(-5, 5)
                target = (o[..., None, 15:17] + future)[take] * student.flip(o[take][:, 10])[:, None, :2]
                batch["route"] = target.astype("f")
            yield {k: torch.from_numpy(np.ascontiguousarray(x)).to(device) for k, x in batch.items()}


def defend(d, run=False):
    o = d["o"]
    hands = coach.playing(o, d["spin"], d["previous"], d["future"], run)
    feet = torch.cat(
        [
            coach.skating(o[s], d["spin"][s], d["future"][s], run)
            for s in torch.arange(len(o), device=o.device).split(3072)
        ]
    )
    # Genuine recoveries provide a second signal for how to finish a challenge.
    observed = (d["actual"][:, 6:] - d["previous"][:, 6:]) * torch.stack(
        (torch.full_like(o[:, 10], 0.1), o[:, 10] / 15), -1
    )
    win = d["score"][:, 0] * d["score"][:, 1]
    hands = torch.lerp(hands, observed.clamp(-1.12, 1.12), 0.50 * win[:, None])
    near = (1.6 - o[:, 17] * 0.23).clamp(0, 1)
    weight = d["weight"] * (0.60 + 0.6 * near + 0.66 * win)
    return d["x"], feet, torch.cat([hands, d["score"]], 1), weight


def learn(a, labeler=defend, side=2, info=None):
    begin = time.monotonic()
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    reader = mind.load(a.reader)
    batches = []
    for i, b in enumerate(samples(a.sources, reader, a.device, side, far=getattr(a, "long", False))):
        v = labeler(b)
        if v is not None:
            batches.append(v)
        if i % 6 == 0:
            print("batch", i, round(time.monotonic() - begin, 2), flush=True)
    x, feet, hand, w = [torch.cat(g) for g in zip(*batches)]
    if not all(torch.isfinite(t).all().item() for t in (x, feet, hand, w)):
        raise ValueError("Invalid label")
    if len(x) < 1024:
        raise ValueError("Too few training decisions")
    mu = x.double().mean(0).float()
    sd = x.double().std(0).float().clamp(min=0.05)
    x = ((x - mu) / sd).clamp(-6, 6)
    print(x.shape, feet.mean(0).cpu().numpy().round(3), hand.mean(0).cpu().numpy().round(3), flush=True)
    net = actor.Advice(x.shape[-1], width=a.width, outputs=hand.shape[1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.0025, pct_start=0.09, total_steps=a.steps)
    for i in range(a.steps):
        ix = torch.randint(len(x), (a.batch,), device=a.device)
        z, y = net(x[ix])
        movement = F.cross_entropy(z, feet[ix], reduction="none")
        strike = F.smooth_l1_loss(y[:, :2], hand[ix, :2], reduction="none", beta=0.18).sum(1)
        aux = F.binary_cross_entropy_with_logits(y[:, 2:], hand[ix, 2:], reduction="none").sum(1)
        loss = ((movement + 2.8 * strike + 0.25 * aux) * w[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
        opt.step()
        sched.step()
        if (i + 1) % 400 == 0 or i + 1 == a.steps:
            acc = (z.argmax(1) == feet[ix].argmax(1)).float().mean()
            print(
                i + 1,
                *[round(float(t.detach()), 4) for t in (loss, acc, strike.mean())],
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    meta = dict(steps=a.steps, examples=len(x), batch=a.batch, seed=a.seed, side=side)
    if info:
        meta.update(info)
    actor.save(a.dest, reader, net, mu.cpu().numpy(), sd.cpu().numpy(), meta)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=2800)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=1536)
    p.add_argument("--width", type=int, default=144)
    p.add_argument("--seed", type=int, default=42135)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    learn(
        a,
        lambda d: defend(d, a.follow),
        info=dict(follow=True, amount=0.73, threshold=0.59) if a.follow else None,
    )
