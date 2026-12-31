"""Train toward controlled contacts separated by real gaps in the blade impulses.

Training-only labels use the 100 Hz traces. The deployed network sees 30 Hz
observations, its motion history and the skating requests it will execute.
"""

from pathlib import Path
from hashlib import sha256
import argparse
import numpy as np
import torch
from torch.nn import functional as F

from .fit import prepare, CLOCK
from .student import Wrist, approach, load, save, flip, reset_wrist, SCALE, LIMIT


def labels(q, *, legacy=False):
    # Causal features are built independently of the outcome labels.
    x, y, weights, games = prepare(q, True, played_rate=not legacy)
    obs = q["obs"]
    count = np.diff(q["cuts"])
    first = np.repeat(q["cuts"][:-1], count)
    decision = np.arange(len(obs))
    prev = np.maximum(decision - 1, first)
    seen = np.arange(x.shape[1]) < count[:, None]
    watch = approach(obs, obs[np.maximum(decision - 3, first)])
    a = np.zeros((*x.shape[:2], watch.shape[1]), "f")
    a[seen] = watch
    x = np.concatenate([x, a], -1)
    start = np.repeat(q["tcuts"][:-1], count)
    stop = np.repeat(q["tcuts"][1:], count)
    ticks = start + CLOCK[decision - first]
    own, tap, speed, back, fore = q["trace"].astype(bool).T
    run = np.arange(len(own))
    src = np.repeat(q["tcuts"][:-1], np.diff(q["tcuts"]))
    clean = own & tap & (fore ^ back)
    unmarked = own & tap & ~(fore | back)
    last = np.maximum.accumulate(np.where(tap, run, -999))
    # An entire stretch of constant pressure counts as a single touch.
    old = np.r_[-999, last[:-1]]
    earlier = np.r_[-999, np.maximum.accumulate(np.where(own & tap, run, -999))[:-1]]
    recontact = clean & (run - old >= 4) & (earlier >= src) & (run - earlier <= 31)
    if not legacy:
        last_loss = np.maximum.accumulate(np.where(~own, run, -999))
        recontact &= earlier > last_loss
    totals = np.stack(
        (own, own & speed, clean, unmarked, recontact, clean & back, clean & fore, own & tap), -1
    )
    sums = np.vstack([np.zeros(8), np.cumsum(totals, axis=0)])

    def scan(i, j):
        left = (ticks + i).clip(start, stop)
        right = (ticks + j).clip(start, stop)
        return (sums[right] - sums[left]).T

    trail = scan(-30, 0)
    nex = scan(0, 18)
    late = scan(12, 51)
    full = scan(0, 51)
    safe = scan(3, 43)
    keep = safe[0] / 40.0
    face = full[2] > 0
    both = (full[5] > 0) & (full[6] > 0)
    new = full[4] > 0
    pressure = full[3] >= 30
    cue = (trail[7] > 0) & (trail[0] >= 9)
    early = (trail[0] < 15) & (nex[7] > 0)
    renewed = (late[2] > 0) & (late[4] > 0)
    success = face & ((early & (late[0] >= 32)) | (new & (keep > 0.78)) | (both & (keep > 0.70)))
    # Keep a successful actual correction from the pupil. For the other
    # off-policy moves use Link's re-anchored advice from the same observation.
    teacher, actual = q["ctrl"][:, 1, 5:8], q["ctrl"][:, 2, 5:8]
    h = flip(obs[:, 10])
    old_w = actual[prev] * h
    old_w[q["cuts"][:-1]] = reset_wrist(obs[q["cuts"][:-1]])
    legal = (np.abs(actual * h - old_w) <= LIMIT + 0.001).all(-1)
    expert = np.isclose(teacher, actual, atol=0.0001).all(-1)
    imitate = success & legal & ~expert & ~pressure
    recorded = expert | imitate
    d = (actual * h - old_w) / SCALE
    target = y[seen]
    target[imitate, :3] = d[imitate]
    target[imitate, 28] = np.clip(np.rint(d[imitate, 0]), -1, 1) + 1
    # Fit failed expert trajectories with a separate residual during training.
    # This makes their mistakes predictable without rewarding reproduction.
    near = np.clip((1.9 - obs[:, 29]) / 1.4, 0, 1) * (obs[:, 18] < 0.25)
    extra = np.column_stack([1 - keep, pressure * 1.0, ~face, ~new, obs[:, 26] > obs[:, 18] + 0.08])
    aux = np.column_stack(
        [
            nex[0] / 18,
            nex[2] > 0,
            keep,
            new,
            face,
            pressure,
            both,
            renewed,
            trail[0] / 30.0,
            cue,
            early,
            full[1] / 51,
        ]
    )
    labels = np.column_stack([target[:, :29], extra * near[:, None] * recorded[:, None], aux])
    y = np.zeros((*x.shape[:2], labels.shape[1]), "f")
    y[seen] = labels
    w = weights[seen]
    w[:, 0] *= 0.80 + near * (0.6 * cue + 2 * success + 1.5 * renewed + 0.55 * both + 0.65 * (~recorded))
    w[:, 0] *= np.where(expert & pressure, 0.25, 1.0)
    weights[seen] = w
    return x, y, weights, games


def dataset(folders, mu, sd, *, legacy=False):
    h = sha256()
    data = []
    for folder in folders:
        files = sorted(folder.glob("ice-*/link-*.npz"))
        if not files:
            raise ValueError(f"No drills in {folder}")
        for path in files:
            with np.load(path, allow_pickle=False) as f:
                q = dict(f)
            for k in sorted(q):
                h.update(q[k].tobytes())
            data.append(labels(q, legacy=legacy))
    x, y, w, g = map(np.concatenate, zip(*data, strict=True))
    del data
    if not np.isin(g, np.arange(1, 41)).all():
        raise ValueError("Training games only")
    validation = g % 8 == 0
    valid = w[..., 0] > 0
    dv = x[(~validation[:, None]) & valid][:, len(mu) :]
    mu = np.r_[mu, dv.mean(0, dtype="d").astype("f")]
    sd = np.r_[sd, dv.std(0, dtype="d").astype("f").clip(0.035)]
    notes = dict(
        kind="lesson2",
        opposed=True,
        approach=1,
        training=h.hexdigest(),
        clips=len(g),
        fit=int(valid[~validation].sum()),
        check=int(valid[validation].sum()),
    )
    return (np.clip((x - mu) / sd, -6, 6), y, w), validation, mu, sd, notes


def loss_per_step(p, z):
    err = F.smooth_l1_loss(p[..., :20], z[..., :20], reduction="none", beta=0.12)
    residual = p[..., 31:41].unflatten(-1, (2, 5))
    full = p[..., 1:3] + (residual * z[..., None, 29:34]).sum(-1)
    adjusted = F.smooth_l1_loss(full, z[..., 1:3], reduction="none", beta=0.12).mean(-1)
    forecast = F.binary_cross_entropy_with_logits(p[..., 20:28], z[..., 20:28], reduction="none")
    touch = F.binary_cross_entropy_with_logits(p[..., 41:53], z[..., 34:46], reduction="none").mean(-1)
    turn = z[..., 28].long()
    roll = F.cross_entropy(p[..., 28:31].transpose(1, 2), turn, reduction="none") * torch.where(
        turn == 1, 0.65, 3.75
    )
    return (
        0.1 * err[..., 0]
        + 0.58 * err[..., 1:3].mean(-1)
        + 0.42 * adjusted
        + 0.05 * residual.square().sum((-1, -2))
        + 0.19 * err[..., 3:12].mean(-1)
        + 0.06 * err[..., 12:20].mean(-1)
        + 0.09 * forecast[..., :7].mean(-1)
        + 0.18 * forecast[..., 7]
        + 0.13 * roll
        + 0.21 * touch
    )


def train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    base, m, s, n = load(a.start)
    if base.config.get("outputs") != 37 or not n.get("opposed"):
        raise ValueError("Use third student")
    arrays, hold, mu, sd, info = dataset(a.lessons, m, s, legacy=a.legacy)
    if not a.legacy:
        info.update(playedRate=True, uninterrupted=True)
    info.update(start=sha256(a.start.read_bytes()).hexdigest(), seed=a.seed, scheduled=a.steps)
    print(info, flush=True)

    def part(section):
        return [torch.tensor(x[section], device=a.device) for x in arrays]

    fit = part(~hold)
    valid = part(hold)
    model = Wrist(len(mu), outputs=53).to(a.device)
    with torch.no_grad():
        for param, old in zip(model.parameters(), base.parameters(), strict=True):
            param.zero_()
            # The old residual layout is deliberately left unused.
            if old.shape[0] == 37:
                old = old[:31]
            param[tuple(slice(0, t) for t in old.shape)].copy_(old)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.002, fused=a.device == "cuda")
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00060, total_steps=a.steps, pct_start=0.12)
    a.output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for j in range(a.steps):
        model.train()
        sample = torch.randint(0, len(fit[0]), (96,), device=a.device)
        x, y, w = [t[sample] for t in fit]
        p, _ = model(x + 0.005 * torch.randn_like(x))
        cost = loss_per_step(p, y)
        loss = (cost * w[:, :, 0]).sum() / w[:, :, 0].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr.step()
        if (j + 1) % a.every and j + 1 != a.steps:
            continue
        model.eval()
        with torch.inference_mode():
            x, y, w = valid
            p = torch.cat([model(t)[0] for t in x.split(128)])
            valid_loss = loss_per_step(p, y)
            # Validation on natural unaugmented labels from separate games.
            value = float((valid_loss * w[:, :, 0]).sum() / w[:, :, 0].sum())
            print(j + 1, value, flush=True)
            if value < best:
                best = value
                save(
                    a.output / f"touch-{j + 1}.npz",
                    model,
                    mu,
                    sd,
                    dict(**info, steps=j + 1, validation=best),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("start", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("lessons", nargs="+", type=Path)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--every", type=int, default=300)
    p.add_argument("--seed", type=int, default=7201)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--legacy", action="store_true", help="Reproduce the warmup and labels of the first retouch fit"
    )
    train(p.parse_args())
