"""Choose a neural first step into the puck carrier's path from ordinary sensors."""

from pathlib import Path
import argparse
import io
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import routes, mind, run, pool


class Line(nn.Module):
    def __init__(self, n, width=176):
        super().__init__()
        self.cfg = dict(n=n, width=width)
        self.encoder = nn.Sequential(
            nn.Linear(n, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.forecast = nn.Linear(width, routes.WINDOW * 6)
        self.effect = nn.Sequential(nn.Linear(width + 5, 96), nn.SiLU(), nn.Linear(96, 8))

    def forward(self, x, base):
        z = self.encoder(x)
        # Candidate zero uses the current request. If an alternative is
        # identical it has exactly the same score and cannot be a new choice.
        actions = torch.as_tensor(routes.KEYS, device=x.device)[None].expand(len(z), -1, -1).clone()
        actions[:, 0] = base
        a = torch.cat([z[:, None].expand(-1, actions.shape[1], -1), actions], -1)
        out = self.effect(a)
        return out - out.mean(1, keepdim=True), self.forecast(z).unflatten(-1, (routes.WINDOW, 6))


def advantage(models, x, base):
    pred = torch.stack([m(x, base)[0] for m in models])
    gain = pred[:, :, :, 0] - pred[:, :, :1, 0]
    return gain.mean(0) - 0.56 * gain.std(0, unbiased=False)


def fit(a):
    def t(v):
        return torch.as_tensor(v, dtype=torch.float32, device=a.device)

    with np.load(a.source, allow_pickle=False) as f:
        if not np.isin(f["game"], pool.GROUPS["learn"]).all() or not np.array_equal(
            f["options"], routes.KEYS
        ):
            raise ValueError("Wrong games or different control options")
        info = json.loads(f["info"].tobytes())
        x, y, g, base, future, conf = map(
            t, (f["x"], f["outcomes"], f["game"], f["base"], f["future"], f["weight"])
        )
    learn = g % 7 != 0
    mx = x[learn].double().mean(0).float()
    sx = x[learn].double().std(0).float().clamp_min(0.03)
    x = ((x - mx) / sx).clamp(-5, 5)
    centered = y - y.mean(1, keepdim=True)
    params = t([0.25, 0.22, 0.20, 0.28, 0.14, 1.0, 0.15, 0.5])
    axis = t([5.0, 5.0, 5.0, 5.0, 6.0, 6.0])
    models = []
    if not learn.any() or learn.all():
        raise ValueError("Need separate practice games")
    print(
        "practice", int(learn.sum()), "diagnostic", int((~learn).sum()), "device", a.device, flush=True
    )
    for k in range(a.count):
        torch.manual_seed(a.seed + k)
        net = Line(x.shape[-1]).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=a.steps, pct_start=0.10)
        ids = torch.where(learn & ((g + k) % 11 != 0))[0]
        for _ in range(a.steps):
            i = ids[torch.randint(len(ids), (640,), device=a.device)]
            obs = x[i]
            pred, guess = net(obs + 0.016 * torch.randn_like(obs), base[i])
            # The training target is the difference between options in the
            # very same play. Do not imitate the earlier defender's keys.
            e = F.smooth_l1_loss(pred / params, centered[i] / params, beta=0.25, reduction="none")
            errors = e[:, :, 0].mean(1) + 0.39 * e[:, :, 1:].mean((1, 2))
            choices = F.cross_entropy(
                pred[:, :, 0] / 0.17, (centered[i, :, 0] / 0.17).softmax(-1), reduction="none"
            )
            labels = future[i]
            forecast = F.smooth_l1_loss(
                guess, labels[:, :, :6] / axis, beta=0.14, reduction="none"
            ).mean(-1)
            cue = (forecast * labels[:, :, 6]).mean(-1)
            loss = (
                (errors + 0.26 * choices + 0.49 * cue) * (0.34 + 0.66 * conf[i] / routes.WINDOW)
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.1)
            opt.step()
            sch.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite outcome")
        models.append(net.eval())
        print("fit", k + 1, flush=True)
    with torch.no_grad():
        j = torch.where(~learn)[0]
        gain = torch.cat([advantage(models, x[b], base[b]) for b in j.split(1024)])
        reward = y[j]
        choice = torch.where(gain.max(1).values > a.threshold, gain.argmax(1), 0)
        change = reward[torch.arange(len(j), device=a.device), choice] - reward[:, 0]
        changed = choice > 0
        summary = dict(
            n=len(j),
            counts=torch.bincount(choice, minlength=len(routes.KEYS)).tolist(),
            best=float((reward[:, :, 0].amax(1) - reward[:, 0, 0]).mean()),
            changed=int(changed.sum()),
            better=int((change[:, 0] > 0.06).sum()),
            worse=int((change[:, 0] < -0.06).sum()),
            mean=change.mean(0).tolist(),
        )
        print(summary, flush=True)
    spec = dict(
        stride=info["stride"],
        count=a.count,
        seed=a.seed,
        steps=a.steps,
        threshold=a.threshold,
        learn=int(learn.sum()),
        architecture=models[0].cfg,
    )
    if info.get("recovery"):
        spec["recovery"] = info["recovery"]
    with a.report.open("x") as f:
        json.dump(dict(spec=spec, held=summary), f, indent=2, allow_nan=False)
    if not (summary["mean"][0] > 0 and summary["better"] > summary["worse"]):
        print("No skating benefit")
        return
    data = {"lane.mx": mx.cpu().numpy(), "lane.sx": sx.cpu().numpy()}
    for k, m in enumerate(models):
        data.update(mind.arrays(m, f"lane.{k}."))
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, **data, lane_cfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1")
        )


def read(f, cfg):
    models = []
    for k in range(cfg["count"]):
        m = Line(**cfg["architecture"])
        m.load_state_dict({p: torch.from_numpy(f[f"lane.{k}." + p]) for p in m.state_dict()})
        models.append(m.eval())
    mx, sx = f["lane.mx"], f["lane.sx"]

    @torch.inference_mode()
    def select(o, two, u):
        z = routes.sense(o, two, u)
        base = u[:, :5].copy()
        base[:, 0] *= o[:, 10]
        value = advantage(models, torch.from_numpy(((z - mx) / sx).clip(-5, 5)), torch.from_numpy(base))
        gain, index = value[0].max(0)
        return (int(index) if gain > cfg["threshold"] else 0), float(gain)

    return select


class Pursuit:
    """Reconsider a route before a complete stride and stop it on a turnover."""

    def __init__(self, select):
        self.select = select
        self.reset()

    def reset(self):
        self.previous = []
        self.count = 0
        self.option = 0
        self.gain = 0.0
        self.output = [0.0] * 4

    def act(self, o, belief, request):
        two = self.previous[0] if len(self.previous) == 2 else None
        self.previous = (self.previous + [o.copy()])[-2:]
        self.output = [0.0] * 4
        # Restrict to the observed support of practice and leave the final
        # challenge to the wrist and normal short-range skating.
        if (
            two is None
            or o[0, 9] >= 0.5
            or not 2.4 <= o[0, 17] < 20
            or o[0, 82] >= 22
            or o[0, 18] >= 0.55
            or o[0, 29] <= 0.48
            or belief[0, 2] < 0.42
            or belief[0, 1] > 0.30
        ):
            self.count = 0
            return
        if not self.count:
            if belief[0, 2] < 0.60:
                return
            self.option, self.gain = self.select(o, two, request[:1])
            if not 0 <= self.option < len(routes.KEYS):
                raise ValueError("Bad pursuit action")
            self.count = 5 if self.option else 2
        age = (5 if self.option else 2) + 1 - self.count
        self.count -= 1
        changed = False
        if self.option:
            key = routes.KEYS[self.option].copy()
            key[0] *= o[0, 10]
            changed = not np.array_equal(request[0, :5], key)
            request[0, :5] = key
        self.output = [self.option, self.gain, age, float(changed)]


def equip(a):
    from . import actor

    with np.load(a.player, allow_pickle=False) as f:
        data = dict(f)
    spec = json.loads(data["settings"].tobytes())
    if "lane" in spec or any(k in data for k in ("lane.mx", "lane.sx")):
        raise ValueError("Already a path reader")
    with np.load(a.model, allow_pickle=False) as f:
        meta = json.loads(f["lane_cfg"].tobytes())
        spec["lane"] = {**meta, "parent": run.digest(a.player)}
        data.update({k: f[k] for k in f if k.startswith("lane.")})
    data["settings"] = np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1")
    stream = io.BytesIO()
    np.savez_compressed(stream, **data)
    stream.seek(0)
    actor.load(stream)
    with a.dest.open("xb") as f:
        f.write(stream.getvalue())
    print(run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("fit")
    a.set_defaults(fn=fit)
    for k in ("source", "dest", "report"):
        a.add_argument(k, type=Path)
    a.add_argument("--steps", type=int, default=1850)
    a.add_argument("--count", type=int, default=4)
    a.add_argument("--threshold", type=float, default=0.10)
    a.add_argument("--seed", type=int, default=245136)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    b = sub.add_parser("equip")
    b.set_defaults(fn=equip)
    for k in ("player", "model", "dest"):
        b.add_argument(k, type=Path)
    opts = p.parse_args()
    torch.set_num_threads(1)
    opts.fn(opts)
