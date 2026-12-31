"""Learn which attempt to make when the puck carrier has gone past.

Two sources of feedback. A larger contact exercise teaches blade response.
A smaller set of contests with a responding carrier teaches what is worth
trying now. At play time the model scores the current request alongside
the alternatives. Training labels and future rival responses are unavailable.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import mind, rescue


def mechanics(x):
    """Resolve puck, relative speed and blade movement in each candidate's frame.

    The hand is already normalized. The simple projections are inputs to a
    learned contact model. They do not award a touch or displace the puck.
    """
    if x.ndim != 3 or x.shape[1:] != (len(rescue.ACTIONS), 109):
        raise ValueError("Expected the 11 physical wrist candidates")
    yaw = torch.deg2rad(x[..., 70])
    axis = torch.stack((yaw.sin(), yaw.cos()), -1)
    normal = torch.stack((axis[..., 1], -axis[..., 0]), -1)

    def local(r):
        return torch.stack(((r * normal).sum(-1), (r * axis).sum(-1)), -1)

    def mag(r):
        return r.square().sum(-1, keepdim=True).sqrt()

    offset = local(x[..., 18:20])
    blade = local(x[..., 16:18])
    v = local(x[..., 22:24])
    desire = x[..., 79:81]
    aim = local(x[..., 39:41])
    rv = local(x[..., 28:30])
    tip = local(x[..., 35:37])
    vnext = local(x[..., 61:63] * 4.5 - x[..., 12:14])
    pot = x[..., 71:74]
    rows = [aim, v, blade, offset, desire, rv, tip, vnext]
    for t in (0.035, 0.067, 0.11):
        # Blend the measured velocity toward the reader's short forecast.
        flight = (v * 0.63 + vnext * 0.37) * t
        slide = blade * (0.028 * (1 - np.exp(-t / 0.028))) + desire * (
            1 - np.exp(-max(0, t - 0.018) / 0.056)
        )
        gap = offset + flight - slide
        side = gap[..., 0:1]
        relative = slide / t - flight / t
        into = -(relative * aim).sum(-1, keepdim=True)
        near = torch.exp(-4.75 * mag(gap))
        closing = (relative * gap).sum(-1, keepdim=True) / mag(gap).clamp_min(0.04)
        opponent = tip + rv * t - flight
        rows.extend(
            [
                gap,
                mag(gap),
                near,
                closing,
                into,
                into * near,
                near * relative,
                near * (opponent * relative).sum(-1, keepdim=True),
                gap * pot[..., 1:3],
                side * pot[..., :1],
            ]
        )
    expanded = torch.cat(rows, -1).clamp(-22, 22)
    return torch.cat((x, expanded, expanded - expanded[:, :1]), -1)


class Contact(nn.Module):
    def __init__(self, n, width=96):
        super().__init__()
        self.cfg = dict(n=n, width=width)
        self.start = nn.Sequential(nn.Linear(65, width), nn.SiLU(), nn.Linear(width, width))
        self.blade = nn.Sequential(nn.Linear(n - 65, width), nn.SiLU(), nn.Linear(width, width))
        self.join = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.head = nn.Linear(width, 9)

    def forward(self, x):
        a = self.start(x[:, :1, :65])
        b = self.blade(x[..., 65:])
        h = self.join(torch.cat((F.silu(a + b), a * b), dim=-1))
        y = self.head(h)
        return y[..., 0], y[..., 1:]


def center(y):
    return y - y.mean(1, keepdim=True)


def predict(nets, x):
    raw = torch.stack([net(x)[0] for net in nets])
    gain = raw - raw[..., :1]
    return gain.mean(0) - 0.46 * gain.std(0, unbiased=False)


def utility(scores, long):
    """New labels for a live contest. Press for a recovery if there is one.
    A late clear can also succeed. Charging a loose puck toward our net costs credit.
    """
    if long:
        from .scrimmage import FIELDS_OUT

        d = {name: scores[..., i] for i, name in enumerate(FIELDS_OUT)}
        return (
            1.1 * d["own"]
            + 0.65 * d["lastOwn"]
            + 0.4 * d["stable"]
            + 0.35 * d["moving"]
            + 0.86 * d["clean"]
            + 1.35 * d["emergency"]
            + 0.54 * d["direct"]
            + 0.78 * d["lateHit"]
            + 1.25 * d["separate"]
            + 1.95 * d["lateClear"]
            - 0.92 * d["them"]
            - 0.52 * d["lastThem"]
            - 0.46 * d["turn"]
            - 0.52 * d["breakaway"]
            - 0.30 * d["simultaneous"]
            - 0.95 * d["shotDanger"]
            - 0.21 * d["crowded"]
            + 0.22 * (d["progress"] / 3).clip(-1, 1)
            + 0.16 * d["clearance"]
            + 6 * d["goal"]
        )
    from .native import MEASURES

    d = {k: scores[..., i] for i, k in enumerate(MEASURES)}
    return (
        1.15 * d["own"]
        + 0.73 * d["lateOwn"]
        + 0.25 * d["speedOwn"]
        + 0.52 * d["best"]
        - 1.15 * d["theirs"]
        - 0.73 * d["lateTheirs"]
        + 1.0 * d["exact"]
        + 1.85 * d["clear"]
        + 0.63 * d["safe"]
        - 0.86 * d["bad"]
        - 0.32 * d["battle"]
        + 0.2 * d["separation"]
        + 5 * d["ended"]
    )


def target(raw, long):
    # Average two untouched controls, including on probabilistic labels.
    t = raw[:, :-1].copy()
    t[:, 0] = 0.5 * (raw[:, 0] + raw[:, -1])
    # Our control, theirs, both late estimates, contact, direct loss, clearance, danger.
    aux = t[:, :, [7, 8, 9, 10, 18, 2, 25, 14] if long else [0, 1, 3, 4, 6, 7, 8, 10]]
    return t, utility(t, long), aux


def fit(nets, x, y, aux, weight, game, train, steps, seed, lr):
    for k, net in enumerate(nets):
        torch.manual_seed(seed + 101 + k)
        net.train()
        fit = train & ((game + k) % 9 != 0)
        ix = torch.nonzero(fit, as_tuple=True)[0]
        if not len(ix):
            raise ValueError("Empty training sample")
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.085)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.13)
        for _ in range(steps):
            j = ix[torch.randint(len(ix), (128,), device=x.device)]
            u = x[j]
            value, logits = net(u + torch.randn_like(u[:, :1]) * 0.025)
            rank = F.smooth_l1_loss(center(value), center(y[j]), beta=0.5, reduction="none").mean(1)
            first = F.smooth_l1_loss(value, y[j], beta=1, reduction="none").mean(1)
            task = F.binary_cross_entropy_with_logits(logits, aux[j], reduction="none").mean((1, 2))
            diff = F.smooth_l1_loss(
                center(logits.sigmoid()), center(aux[j]), beta=0.13, reduction="none"
            ).mean((1, 2))
            cost = (weight[j] * (rank + 0.10 * first + 0.62 * task + 0.52 * diff)).mean()
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
            opt.step()
            schedule.step()
        net.eval()


def experience(folder, complete=True):
    from .scrimmage import FIELDS_OUT

    cases = []
    ids = set()
    held = None
    for path in sorted(folder.glob("practice-*/b-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            stamp = (tuple(z["models"].tolist()), int(z["seed"]))
            if held is None:
                held = stamp
            if (
                stamp != held
                or z["fields"].tolist() != FIELDS_OUT
                or not np.array_equal(z["actions"], rescue.ACTIONS)
            ):
                raise ValueError("Mixed wrist exercises")
            tried = z["attempts"].tolist()
            if len(tried) != len(set(tried)) or ids.intersection(tried):
                raise ValueError("Duplicate attempt")
            ids.update(tried)
            if "x" not in z:
                continue
            r = z["route"]
            if not np.isin(r[:, 4], tried).all():
                raise ValueError("Wrong exercise index")
            cases.append((r, z["x"], z["scores"], z["changes"], z["drift"]))
    if complete and ids != set(range(2662)):
        raise ValueError("Incomplete wrist exercise")
    if not cases:
        raise ValueError("Missing wrist trials")
    route, x, y, changes, drift = [np.concatenate(q) for q in zip(*cases)]
    if (
        len(set(route[:, 4])) != len(x)
        or x.shape[1:] != (11, 109)
        or y.shape != (len(x), 12, len(FIELDS_OUT))
    ):
        raise ValueError("Repeated or invalid example")
    if (
        any(not np.isfinite(a).all() for a in (x, y, drift))
        or np.any(changes[:, [0, -1]])
        or changes.max() > 1
    ):
        raise ValueError("Invalid control")
    return x, y, route[:, 0], held, len(ids)


def dataset(args):
    if args.mode == "prepare":
        from .physical import gather

        x, _, _, w, g, who, raw, late, drift, _, _ = gather(args.contacts, args.opening)
        clean = (np.abs(raw[:, 0, [0, 1]] - raw[:, -1, [0, 1]]).max(1) < 0.08) & (drift <= 0.0001)
        keep = (who == 2) & clean
        return (x[keep], raw[keep], w[keep].clip(0.08, 1.5), g[keep], late[keep], dict(stage="warm"))
    from .angle import reliable

    x, raw, g, stamp, n = experience(args.trials, not args.preview)
    # A duplicate with a different late hit or clearance cannot supervise a rescue.
    keep = reliable(raw) & (raw[:, 0, 24:26] == raw[:, -1, 24:26]).all(1)
    print("tried", n, "usable", len(x), "discarded repeat", int((~keep).sum()), flush=True)
    meta = dict(stage="last", attacker=stamp[0][0], reference=stamp[0][1], trials=len(x), attempts=n)
    return (x[keep], raw[keep], np.ones(keep.sum(), "f"), g[keep], raw[keep, 0, 23] > 0, meta)


def bundle(f, spec):
    models = []
    for i in range(spec["count"]):
        model = Contact(**spec["architecture"])
        model.load_state_dict({k: torch.from_numpy(f[f"save.{i}." + k]) for k in model.state_dict()})
        models.append(model.eval())
    return models, torch.from_numpy(f["save.mu"]), torch.from_numpy(f["save.sd"])


def read(f, spec):
    if spec["stage"] != "last":
        raise ValueError("Uncalibrated wrist")
    nets, mu, sd = bundle(f, spec)

    @torch.inference_mode()
    def select(x):
        obs = mechanics(torch.from_numpy(x[None]))
        scores = predict(nets, ((obs - mu) / sd).clamp(-5.0, 5.0))[0]
        value, index = scores.max(0)
        return (int(index) if float(value) > spec["threshold"] else 0), float(value)

    return select


def diagnostics(values, matrix, aux, game, late, threshold):
    result = {}
    for name, mask in (("all", game % 7 == 0), ("behind", (game % 7 == 0) & late)):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        v = values[idx]
        sel = np.where(v.max(1) > threshold, v.argmax(1), 0)
        reward = matrix[idx, sel] - matrix[idx, 0]
        samples = [aux[idx, 0].sum(0), aux[idx, sel].sum(0)]
        rec = dict(
            n=len(idx),
            actions=np.bincount(sel, minlength=11).tolist(),
            gain=float(reward.mean()),
            wins=int((reward > 0.1).sum()),
            losses=int((reward < -0.1).sum()),
            choices=int((sel > 0).sum()),
            base=samples[0].tolist(),
            after=samples[1].tolist(),
        )
        print(
            name,
            rec["n"],
            rec["choices"],
            round(rec["gain"], 4),
            rec["wins"],
            rec["losses"],
            "change",
            np.round(samples[1] - samples[0], 2).tolist(),
            flush=True,
        )
        result[name] = rec
    return result


def practice(args):
    from . import pool

    long = args.mode == "learn"
    x, raw, w, g, late, spec = dataset(args)
    if not np.isin(g, pool.GROUPS["learn"]).all():
        raise ValueError("Training games only")
    dev = args.device
    torch.manual_seed(args.seed)

    def asfloat(v):
        return torch.as_tensor(v, dtype=torch.float32, device=dev)

    _, y, aux = target(raw, long)
    if not np.isfinite(y).all() or aux.min() < -1e-5 or aux.max() > 1.00001:
        raise ValueError("Bad contact labels")
    panel = mechanics(asfloat(x))
    game = torch.as_tensor(g, device=dev)
    train = game % 7 != 0
    if not train.any() or train.all():
        raise ValueError("Need independent diagnostic games")
    if long:
        with np.load(args.start, allow_pickle=False) as tmp:
            config = json.loads(tmp["lifecfg"].tobytes())
            if config["stage"] != "warm":
                raise ValueError("Need the initial calibration")
            nets, mu, sd = bundle(tmp, config)
        mu, sd = mu.to(dev), sd.to(dev)
        for net in nets:
            net.to(dev)
    else:
        n = panel.shape[-1]
        nets = [Contact(n).to(dev) for _ in range(args.count)]
        mu = panel[train].double().mean((0, 1)).float()
        sd = panel[train].double().std((0, 1)).float().clamp_min(0.045)
    z = ((panel - mu) / sd).clamp(-5.0, 5.0)
    weight = asfloat(w)
    weight = weight / weight[train].mean().clamp_min(0.05)
    print("fit", int(train.sum()), "diagnostic", int((~train).sum()), "device", dev, flush=True)
    raw_y = asfloat(y)
    target_aux = asfloat(aux)
    before = {}
    if long:
        with torch.no_grad():
            before = diagnostics(predict(nets, z).cpu().numpy(), y, aux, g, late, args.threshold)
    fit(nets, z, raw_y, target_aux, weight, game, train, args.steps, args.seed, args.lr)
    with torch.inference_mode():
        checks = diagnostics(predict(nets, z).cpu().numpy(), y, aux, g, late, args.threshold)
    if args.preview:
        return
    if not args.dest:
        raise ValueError("Missing output")
    spec.update(
        count=len(nets),
        architecture=nets[0].cfg,
        steps=args.steps,
        seed=args.seed,
        lr=args.lr,
        threshold=args.threshold,
        fit=int(train.sum()),
        check=int((~train).sum()),
    )
    package = {
        "save.mu": mu.cpu().numpy(),
        "save.sd": sd.cpu().numpy(),
        "lifecfg": np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"),
    }
    for i, model in enumerate(nets):
        package.update(mind.arrays(model, f"save.{i}."))
    with args.dest.open("xb") as fp:
        np.savez_compressed(fp, **package)
    if args.report:
        with args.report.open("x") as fp:
            json.dump(dict(settings=spec, checks=checks, before=before), fp, indent=2, allow_nan=False)


def equip(args):
    from . import actor, run

    with np.load(args.parent, allow_pickle=False) as f:
        state = dict(f)
    cfg = json.loads(state["settings"].tobytes())
    if cfg["format"] != "duel-press-1" or "rescue" in cfg:
        raise ValueError("Need original player")
    with np.load(args.value, allow_pickle=False) as f:
        spec = json.loads(f["lifecfg"].tobytes())
        if spec["stage"] != "last" or spec["reference"] != run.digest(args.parent):
            raise ValueError("Wrong assignment")
        state.update({k: f[k] for k in f if k.startswith("save.")})
    cfg["rescue"] = spec
    state["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    with args.dest.open("xb") as fp:
        np.savez_compressed(fp, **state)
    actor.load(args.dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_subparsers(dest="mode", required=True)
    for key in ("prepare", "learn"):
        q = a.add_parser(key)
        q.set_defaults(func=practice)
        for k in ("contacts", "opening") if key == "prepare" else ("start", "trials"):
            q.add_argument(k, type=Path)
        q.add_argument("dest", type=Path, nargs="?")
        q.add_argument("--preview", action="store_true")
        q.add_argument("--report", type=Path)
        q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        q.add_argument("--seed", type=int, default=2590 if key == "prepare" else 2591)
        q.add_argument("--steps", type=int, default=420 if key == "prepare" else 145)
        q.add_argument("--lr", type=float, default=0.002 if key == "prepare" else 0.00047)
        q.add_argument("--threshold", type=float, default=0.15)
        if key == "prepare":
            q.add_argument("--count", type=int, default=7)
    q = a.add_parser("equip")
    q.set_defaults(func=equip)
    for arg in ("parent", "value", "dest"):
        q.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.func(args)
