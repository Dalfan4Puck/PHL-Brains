"""Sequence distillation. Labels see the next touches, policy features never do."""

from pathlib import Path
import argparse
import hashlib
import numpy as np
from time import perf_counter
import torch
from torch.nn import functional as F
from .student import Wrist, features, flip, reset_wrist, SCALE, save, pressure, load
from phl_brains.ctu.protocol import timing

T = 60
CLOCK = np.cumsum([0] + [timing(i) for i in range(90)])


def prepare(q, opposed=False, renewal=False, *, played_rate=False):
    o = q["obs"]
    old, command, actual = q["ctrl"].transpose(1, 0, 2)
    n = q["cuts"]
    cuts = np.diff(n)
    ix = np.arange(len(o))
    start = np.repeat(n[:-1], cuts)
    end = np.repeat(n[1:], cuts) - 1
    r = np.maximum(start, ix - 1)
    n0 = n[:-1]
    tick = np.repeat(q["tcuts"][:-1], cuts) + CLOCK[ix - start]
    last_tick = np.repeat(q["tcuts"][1:], cuts)
    signal = q["trace"].astype("f")
    hand = flip(o[:, 10])
    prev = actual[r, 5:8] * hand
    prev[n0] = reset_wrist(o[n0])
    rate = prev - prev[r]
    # The live controller's second observation includes the change from its reset aim.
    # Retain the older two-decision warmup to reproduce students 1 through 6.
    rate[ix - start < (1 if played_rate else 2)] = 0
    x = features(o, o[r], prev, rate, actual[:, :5])
    wrist = command[:, 5:8] * hand

    def future(ahead):
        return np.minimum(end, ix + ahead)

    # Quality labels are causal only in the recording direction. Use these as
    # auxiliary targets and weights, never feed the scorer into the policy.
    def fraction(a, b):
        i = np.minimum(tick + a, last_tick)
        j = np.minimum(tick + b, last_tick)
        return (total[j] - total[i]) / np.maximum(j - i, 1)[:, None]

    held, tap, speed, back, fore = signal.T
    totals = np.stack([held, held * tap, held * speed, held * back, held * fore], axis=1)
    total = np.vstack([np.zeros(5), np.cumsum(totals, 0)])
    soon = fraction(0, 12)
    nexts = fraction(10, 32)
    roll = fraction(0, 53)
    quality = np.column_stack(
        [
            soon[:, 0],
            soon[:, 1] > 0,
            nexts[:, 0],
            nexts[:, 1] > 0,
            nexts[:, 2],
            roll[:, 3] > 0,
            roll[:, 4] > 0,
        ]
    )
    # Extra credit for a sustained moving carry or both sides of the blade in use.
    weight = (
        0.65
        + 0.55 * (o[:, 29] < 1.55)
        + 0.85 * roll[:, 0]
        + 0.45 * roll[:, 2]
        + 0.85 * ((roll[:, 3] > 0) & (roll[:, 4] > 0))
    )
    d = (wrist - prev) / SCALE
    angles = [(wrist[future(k)] - prev) / (SCALE * np.sqrt(k + 1)) for k in (2, 5, 9)]
    pos = [o[future(k)][:, [15, 16, 24, 25]] * hand[:, [0, 1, 0, 1]] for k in (3, 8)]
    soon_close = np.minimum.reduce([o[future(k), 29] for k in (0, 2, 4, 6, 9, 12)])
    gate = np.clip((1.90 - soon_close) / 0.98, 0, 1)
    gate = np.maximum(gate, np.clip((1.48 - o[:, 29]) / 0.42, 0, 1))
    # Actions from an expert after the student's move matter. Match the
    # current correction. Later teacher actions assume the student's path.
    delta = np.rint(d[:, 0]).clip(-1, 1) + 1
    y = np.column_stack([d, *angles, *pos, quality, gate, delta]).astype("f").clip(-5.0, 5.0)
    if opposed:
        x = np.column_stack([x, pressure(o, o[r])])
        # Express the recorded action as a correction to a successful-reception
        # estimate. A separate nuisance head models how the labels change for
        # a lifted blade, a puck getting away, or interrupted control.
        future_low = o[future(3)]
        height = np.clip((future_low[:, 26] - future_low[:, 18] - 0.04) / 0.25, 0.0, 1.0)
        miss = np.clip((future_low[:, 29] - 0.42) / 0.65, 0.0, 1.0)
        away = 1.0 - fraction(12, 46)[:, 0]
        seen = np.clip((1.65 - soon_close) / 0.85, 0, 1) * (o[:, 18] < 0.24)
        logged = np.isclose(command[:, 5:8], actual[:, 5:8], atol=0.0001).all(-1)
        effect = np.stack([height, miss, away], 1) * (seen * logged)[:, None]
        y = np.column_stack([y, effect]).astype("f")
        # Greater emphasis on the approach to the catch and examples of a stable carry.
        weight *= 1 + 0.9 * seen * (0.4 + 1.0 - away) + 0.55 * (o[:, 82] < 6)
        if renewal:
            # When a student actually renewed a controlled touch while carrying,
            # preserve some of that response rather than erasing it with an imitation label.
            pulse = (held > 0) & (tap > 0)
            take = np.maximum.accumulate(np.where(pulse, np.arange(len(held)), -1000))
            before = np.maximum(0, tick - 1)
            safe = np.repeat(q["tcuts"][:-1], cuts)
            elapsed = np.clip(np.where(take[before] >= safe, tick - take[before], 40), 0, 40) / 40.0
            recent = np.where(tick > safe, elapsed, 1.0)
            prior = np.where(tick > safe, held[before], 0.0)
            new = fraction(10, 28)
            follow = fraction(26, 52)
            moving = fraction(6, 42)
            keep = fraction(0, 40)[:, 0]
            # These windows overlap at ticks 26 and 27. Activity in both can be one long touch.
            repeat = (new[:, 1] > 0) & (follow[:, 1] > 0)
            confirmed = (keep > 0.945) & (moving[:, 2] > 0.62) & repeat
            reward = (
                keep * 0.38
                + moving[:, 2] * 0.29
                + 0.22 * repeat
                + 0.11 * ((roll[:, 3] > 0) & (roll[:, 4] > 0))
            )
            real = (actual[:, 5:8] * hand - prev) / SCALE
            viable = (abs(real[:, 0]) < 1.05) & (abs(real[:, 1]) < 1.155) & (abs(real[:, 2]) < 1.14)
            prefer = confirmed & (~logged) & viable
            y[prefer, :3] = real[prefer]
            y[prefer, 28] = np.rint(real[prefer, 0]) + 1
            effect = 1.0 - reward
            y[:, 29:32] = (
                np.column_stack([np.clip((future_low[:, 29] - 0.42) / 0.55, 0, 1), ~repeat, effect])
                * (seen * logged)[:, None]
            )
            y = np.column_stack(
                [y, prior, recent, new[:, 1] > 0, follow[:, 1] > 0, keep, moving[:, 2], repeat, reward]
            ).astype("f")
            weight *= (
                0.80 + reward * 1.3 + 0.65 * (prior * (recent > 0.25)) + 1.4 * (~logged) * (1.0 - keep)
            )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite data")
    info = np.column_stack(
        [np.where((o[:, 17] < 4.1) & (o[:, 18] < 0.4), weight, 0.45), o[:, 29]]
    ).astype("f")

    length = 90 if opposed else T

    def pad(mat):
        a = np.zeros((len(cuts), length, mat.shape[1]), "f")
        a[np.arange(length) < cuts[:, None]] = mat
        return a

    return pad(x), pad(y), pad(info), q["coord"][:, 0]


def dataset(folder, clips=None, contests=None, initial=None, renewal=None):
    files = sorted(folder.glob("ice-*/link-*.npz"))
    if contests is not None:
        files += sorted(contests.glob("ice-*/link-*.npz"))
    if renewal:
        files += sorted(renewal.glob("ice-5-*/link-*.npz"))
    if clips is not None:
        files = [
            f
            for f in files
            if int(f.parent.name.split("-")[1]) < len(clips)
            and int(f.stem.split("-")[-1]) < clips[int(f.parent.name.split("-")[1])]
        ]
    data = []
    h = hashlib.sha256()
    for f in files:
        with np.load(f, allow_pickle=False) as q:
            h.update(q["coord"].tobytes())
            h.update(q["ctrl"].tobytes())
            data.append(prepare(q, contests is not None, renewal is not None))
    x, y, a, g = map(np.concatenate, zip(*data, strict=True))
    valid = a[..., 0] > 0
    train = (g % 8 != 0) & (g >= 1) & (g <= 40)
    check = (g % 8 == 0) & (g >= 1) & (g <= 40)
    if not (train | check).all() or not check.any():
        raise ValueError("Use G001 to G040")
    z = x[valid & train[:, None]]
    mu, sd = z.mean(0, dtype="d").astype("f"), z.std(0, dtype="d").astype("f").clip(0.035)
    records = dict(
        games=len(np.unique(g)),
        clips=len(x),
        fit=len(z),
        check=int(valid[check].sum()),
        data=h.hexdigest(),
    )
    if initial:
        _, prior_mu, prior_sd, _ = load(initial)
        mu[: len(prior_mu)], sd[: len(prior_sd)] = prior_mu, prior_sd
    return ((x - mu) / sd).clip(-6, 6), y, a, train, check, mu, sd, records


def train(args):
    torch.manual_seed(args.seed)
    device = args.device
    if device == "cuda":
        print(torch.cuda.get_device_name(), flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    x, y, a, t, v, mu, sd, records = dataset(
        args.folder, args.clips, args.contests, args.initial, args.renewal
    )
    if args.contests:
        args.correct = True
        if args.initial is None:
            raise ValueError("Initialize with second lesson")
        base, prior_mu, prior_sd, notes = load(args.initial)
        records["initial"] = hashlib.sha256(args.initial.read_bytes()).hexdigest()
        records["opposed"] = True
        if args.renewal:
            records["renewal"] = 1
        if notes.get("kind") != "lesson2" or base.config["outputs"] != 31:
            raise ValueError("Need second lesson")
    print(records, flush=True)

    def part(which):
        return [torch.from_numpy(z[which]).to(device) for z in (x, y, a)]

    data = part(t)
    held = part(v)
    model = Wrist(
        x.shape[-1],
        outputs=(45 if args.renewal else 37) if args.contests else (31 if args.correct else 27),
    ).to(device)
    if args.contests:
        with torch.no_grad():
            for param, prev in zip(model.parameters(), base.parameters(), strict=True):
                param.zero_()
                param[tuple(slice(0, extent) for extent in prev.shape)].copy_(prev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0015, fused=(device == "cuda"))
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.00125 if args.contests else 0.0025,
        total_steps=args.steps,
        pct_start=0.06,
        div_factor=9.0,
        final_div_factor=12.0,
    )
    begin = perf_counter()
    best = float("inf")
    args.out.mkdir(parents=True, exist_ok=False)
    for i in range(args.steps):
        model.train()
        where = torch.randint(0, len(data[0]), (args.batch,), device=device)
        X, Y, W = [z[where] for z in data]
        W = W[:, :, 0]
        # A controller will see small errors from applying its own last action.
        X = X + torch.randn_like(X) * 0.007
        pred, _ = model(X)
        err = F.smooth_l1_loss(pred[..., :20], Y[..., :20], reduction="none", beta=0.12)
        future = F.binary_cross_entropy_with_logits(
            pred[..., 20:27], Y[..., 20:27], reduction="none"
        ).mean(-1)
        if args.correct:
            gate = F.binary_cross_entropy_with_logits(pred[..., 27], Y[..., 27], reduction="none")
            c = Y[..., 28].long()
            roll = F.cross_entropy(pred[..., 28:31].transpose(1, 2), c, reduction="none") * torch.where(
                c == 1, 0.64 if args.renewal else 0.65, 4.15 if args.renewal else 3.7
            )
            loss = (
                0.10 * err[..., 0]
                + err[..., 1:3].mean(-1)
                + 0.205 * err[..., 3:12].mean(-1)
                + 0.08 * err[..., 12:20].mean(-1)
                + 0.09 * future
                + 0.18 * gate
                + 0.13 * roll
            )
        else:
            loss = (
                0.18 * err[..., 0]
                + err[..., 1:3].mean(-1)
                + 0.34 * err[..., 3:12].mean(-1)
                + 0.10 * err[..., 12:20].mean(-1)
                + 0.11 * future
            )
        if args.contests:
            # Only the first, desired-action head runs the skater. The outcome
            # features and this training loss never enter the GRU.
            residual = pred[..., 31:37].reshape(*W.shape, 2, 3)
            action = pred[..., 1:3] + (Y[..., None, 29:32] * residual).sum(-1)
            teacher = F.smooth_l1_loss(action, Y[..., 1:3], beta=0.12, reduction="none").mean(-1)
            loss = (
                loss
                + (0.58 if args.renewal else 0.8) * (teacher - err[..., 1:3].mean(-1))
                + 0.06 * residual.square().sum((-2, -1))
            )
            if args.renewal:
                recall = F.binary_cross_entropy_with_logits(
                    pred[..., 37:45], Y[..., 32:40], reduction="none"
                ).mean(-1)
                loss = loss + 0.18 * recall
        loss = (W * loss).sum() / W.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr.step()
        if (i + 1) % args.every and i + 1 != args.steps:
            continue
        model.eval()
        with torch.inference_mode():
            X, Y, W = held
            yhat = torch.cat([model(z)[0] for z in X.split(128)])
            errors = (yhat[..., :3] - Y[..., :3]).abs()
            ok = (W[..., 0] > 0) & (W[..., 1] < 1.5)
            q = errors[ok].mean(0)
            value = float(q[1:].mean() + 0.1 * q[0])
            print(
                i + 1,
                round(perf_counter() - begin, 2),
                round(float(loss.detach()), 4),
                "held error",
                np.round(q.cpu().numpy() * SCALE, 3),
                flush=True,
            )
            if value < best:
                best = value
                save(
                    args.out / f"wrist-{i + 1}.npz",
                    model,
                    mu,
                    sd,
                    dict(
                        **records,
                        **({"kind": "lesson2"} if args.correct else {}),
                        seed=args.seed,
                        steps=i + 1,
                        scheduled=args.steps,
                        validation=value,
                    ),
                )
            if (args.out / "stop").exists():
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--steps", type=int, default=4600)
    p.add_argument("--every", type=int, default=400)
    p.add_argument("--seed", type=int, default=1222)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--clips", type=int, nargs="+", help="Clips per shard for each training pass, in multiples of 32"
    )
    p.add_argument(
        "--correct",
        action="store_true",
        help="Predict near-contact confidence and discrete roll corrections for the second lesson",
    )
    p.add_argument(
        "--contests", type=Path, help="Add opposed demonstrations and condition on reception quality"
    )
    p.add_argument("--initial", type=Path)
    p.add_argument(
        "--renewal", type=Path, help="Night practice shard folder to train for sustained contacts"
    )
    a = p.parse_args()
    if (a.renewal and not a.contests) or bool(a.contests) != bool(a.initial):
        p.error("Use --contests and --initial together for opposed or renewal training")
    train(a)


if __name__ == "__main__":
    main()
