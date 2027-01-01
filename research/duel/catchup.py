"""Forecast where a change of stride would put the skater trying to catch an attacker."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from . import contrast, rally, spar, stridepath as paths

SEED = 701482
TRIALS = 4
UPDATES = 2500
MIN_GAIN = 0.075
SPREAD = 0.60
OPTIONS = np.asarray(
    [(0, 0, 0), *((k, 0, 0) for k in range(1, 4)), *((0, k, 0) for k in range(1, 5))], "i8"
)
AXIS = np.r_[np.arange(4), np.arange(5, 9)].astype("i8")
OUTPUT = len(paths.FIELDS) + 1


def coast(x):
    # All axes are those at the decision, including for a player turning sharply.
    r = x[:, 67:69] * 6
    p = x[:, 81:83] * (x[:, -14:-13] * 4)
    me = x[:, 49:51] * 8
    rival = x[:, 53:55] * 8
    puck = x[:, 51:53] * 10
    t = x.new_tensor(paths.LOOK)[None, :, None] * 0.01
    return torch.cat(
        (t * me[:, None], r[:, None] + t * rival[:, None], p[:, None] + t * puck[:, None]), -1
    )


def span(x, ours, future):
    """Distance left for a turning skater. Lower is better."""
    opponent = future[..., 0:2]
    disk = future[..., 2:4]
    home = x[:, 45:47] * (x[:, 48:49] * 30)
    line = nn.functional.normalize(home[:, None] - opponent, dim=-1)
    reach = (ours - disk[:, None]).norm(dim=-1)
    relative = opponent[:, None] - ours
    behind = (relative * line[:, None]).sum(-1).relu()
    cost = (reach - 2.35).relu() + 0.35 * behind + (1.4 - relative.norm(dim=-1)).relu()
    return (cost * x.new_tensor([0.2, 0.4, 0.4])).sum(-1)


class Travel(nn.Module):
    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Linear(spar.INPUT, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(128, 96),
            nn.SiLU(),
        )
        # This branch never sees the new skating choice.
        self.track = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 18))
        self.motion = nn.Sequential(nn.Linear(contrast.COUNT + 10, 64), nn.SiLU(), nn.Linear(64, 96))
        self.route = nn.Sequential(nn.Linear(3 * 96, 112), nn.SiLU(), nn.Linear(112, 6 + OUTPUT))

    def forward(self, z, keys):
        r = self.read(z)
        history = r[:, None, :].expand(-1, keys.shape[1], -1)
        act = self.motion(keys)
        effects = self.route(torch.cat([history, act, history * act], -1))
        return (
            self.track(r).reshape(-1, 3, 6),
            effects[:, :, :6].reshape(len(r), -1, 3, 2),
            effects[:, :, 6:],
        )


class Pursuit(nn.Module):
    def __init__(self):
        super().__init__()
        self.votes = nn.ModuleList(Travel() for _ in range(TRIALS))
        self.register_buffer("center", torch.zeros(spar.INPUT))
        self.register_buffer("spread", torch.ones(spar.INPUT))
        self.register_buffer("options", torch.from_numpy(OPTIONS), persistent=False)
        self.register_buffer("axis", torch.from_numpy(AXIS), persistent=False)
        self.register_buffer("controls", torch.from_numpy(spar.DRIVE), persistent=False)
        self.register_buffer("indicators", torch.eye(contrast.COUNT), persistent=False)
        self.register_buffer(
            "scale",
            torch.tensor(
                [
                    [0.18, 0.18, 0.34, 0.34, 0.82, 0.82],
                    [0.66, 0.66, 0.87, 0.87, 1.96, 1.96],
                    [1.45, 1.45, 1.65, 1.65, 3.4, 3.4],
                ]
            ),
            persistent=False,
        )

    def inputs(self, x):
        return ((x - self.center) / self.spread).clamp(-5, 5)

    def keys(self, x, a):
        lat, drive, wrist = a.long().unbind(-1)
        original = x[:, None, 16:21].expand(-1, a.shape[1], -1)
        move = torch.where((drive != 0)[..., None], self.controls[drive], original[..., 1:5])
        turn = torch.where(lat != 0, lat - 2, original[..., 0])
        issued = torch.cat([turn[..., None], move], -1)
        onehot = self.indicators[lat] + self.indicators[drive + 4] + self.indicators[wrist + 9]
        return torch.cat([onehot, issued, issued - original], -1)

    def forecast(self, x, a):
        z = self.inputs(x)
        ids = self.keys(x, a)
        lines, skates, value = (
            torch.stack(v, 0) for v in zip(*(m(z, ids) for m in self.votes), strict=True)
        )
        origin = coast(x)
        projected = origin + lines * self.scale
        ours = origin[:, None, :, :2] + skates * self.scale[:, :2]
        return projected, ours, value

    def select(self, x):
        a = self.options[None].expand(len(x), -1, -1)
        line, me, _ = self.forecast(x, a)
        risk = torch.stack(
            [span(x, leg, course[:, :, 2:]) for leg, course in zip(me, line, strict=True)]
        )
        gain = risk[:, :, :1] - risk
        score = gain.mean(0) - SPREAD * gain.std(0, unbiased=False)
        value, pick = score.max(-1)
        return torch.where((value > MIN_GAIN) & paths.active(x), pick, 0)

    def decide(self, x, allowed):
        out = x.new_zeros(1, contrast.COUNT)
        if not allowed[0] or not allowed[1] or not bool(paths.active(x)[0]):
            return out
        return out.scatter_(1, self.axis[self.select(x)][:, None], 1.0)


def restore(meta):
    if (
        meta["mode"] != "feet"
        or meta.get("votes") != TRIALS
        or meta.get("version") != paths.VERSION
        or meta.get("stepsFit") != UPDATES
        or not meta.get("eligible")
    ):
        raise ValueError("Unexpected pursuit model")
    return Pursuit()


def view(data, device):
    x, actions, mask, games, y, p, _ = contrast.tensors(data, device)
    readings = y[:, : paths.MOVES].reshape(-1, 3, 7)
    scores = torch.as_tensor(data["base"], device=device)
    actual = torch.cat([y[:, paths.MOVES :], contrast.scalar(scores)[:, None]], -1)
    return x, actions.long(), games, readings[:, :, :6], readings[:, :, 6], actual, p


def fit(net, data, device, updates):
    x, commands, games, target, valid, values, _ = view(data, device)
    net.center.copy_(x.mean(0))
    net.spread.copy_(x.std(0, unbiased=False).clamp_min(0.045))
    z = net.inputs(x)
    keys = net.keys(x, commands[:, None])
    residual = (target - coast(x)) / net.scale
    group, idx = torch.unique(games, return_inverse=True)
    for n, member in enumerate(net.votes):
        torch.manual_seed(SEED + 3319 * n)
        weights = 0.25 + 0.75 * torch.empty(len(group), device=device).exponential_()[idx]
        draws = torch.multinomial(weights, updates * 256, replacement=True).reshape(updates, 256)
        opt = torch.optim.AdamW(member.parameters(), lr=0.0024, weight_decay=0.11)
        for i, j in enumerate(draws):
            if i == int(0.71 * updates):
                opt.param_groups[0]["lr"] = 0.00065
            line, skate, stats = member(z[j], keys[j])

            def motion_error(want, got):
                e = nn.functional.smooth_l1_loss(got, want, beta=0.36, reduction="none")
                return (valid[j] * e.mean(-1)).mean()

            speed = motion_error(residual[j, :, :2], skate[:, 0])
            path = motion_error(residual[j], line)
            score = nn.functional.smooth_l1_loss(stats[:, 0], values[j], beta=0.28)
            loss = speed + 0.85 * path + 0.55 * score
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(member.parameters(), 1.25)
            opt.step()
        print(n + 1, "fits", round(float(loss.detach()), 5), flush=True)
    net.eval()
    if not all(torch.isfinite(q).all() for q in net.parameters()):
        raise ValueError("Non-finite fit")


def motion_errors(valid, target, ordinary, blind, new):
    out = {}
    for name, estimate in dict(coast=ordinary, blind=blind, chosen=new).items():
        d = (target[:, :, :2] - estimate[:, :, :2]).norm(dim=-1)
        avg = (d * valid).sum(0) / valid.sum(0).clamp_min(1.0)
        out[name] = [round(float(v), 5) for v in avg]
    for k, name in ((2, "rival"), (4, "puck")):
        for method, v in (("coast", ordinary), ("forecast", blind)):
            d = (target[:, :, k : k + 2] - v[:, :, k : k + 2]).norm(dim=-1)
            avg = (d * valid).sum(0) / valid.sum(0).clamp_min(1.0)
            out[name + "-" + method] = [round(float(q), 5) for q in avg]
    return out


def corrections(act, want, prob, measured, est):
    """Only one axis changes. Preserve every observation on the other two axes."""
    axis = (want[:, 1] != 0).long()
    row = torch.arange(len(want), device=want.device)
    select = want[row, axis]
    done = act[row, axis]
    q = prob[row, 4 * axis + select]
    r = prob[row, 4 * axis]
    chosen = done == select
    original = done == 0
    support = (q >= 0.03) & (r >= 0.03) & (select != 0)
    weight = chosen / q.clamp_min(0.03) - original / r.clamp_min(0.03)
    prediction = est[:, 1] - est[:, 0]
    actual = prediction + (measured - est[:, 2]) * weight[:, None]
    return dict(
        eligible=support,
        ordinary=original,
        selected=chosen,
        prediction=prediction,
        corrected=actual,
        raw=weight[:, None] * measured,
    )


@torch.inference_mode()
def evaluate(net, data, device, *, condition=paths.active):
    subset = condition(data["x"])
    if not subset.any():
        raise ValueError("No chases")
    raw = {k: v[subset] for k, v in data.items()}
    x, act, games, truth, valid, measured, prob = view(raw, device)
    take = net.select(x)
    want = net.options[take]
    zero = act.clone()
    zero[:, 0] = torch.where(want[:, 1] == 0, 0, act[:, 0])
    zero[:, 1] = torch.where(want[:, 1] != 0, 0, act[:, 1])
    proposed = zero + want
    sequence = torch.stack([zero, proposed, act], dim=1)
    line, skate, est = net.forecast(x, sequence)
    err = motion_errors(valid, truth, coast(x), line.mean(0), skate.mean(0)[:, 2])
    correction = corrections(act, want, prob, measured, est.mean(0))
    stats = {k: v.cpu().numpy() for k, v in correction.items()}
    out = {}
    for j, name in enumerate(paths.FIELDS + ["original"]):
        values = {k: v[:, j] if v.ndim == 2 else v for k, v in stats.items()}
        values.update(game=raw["game"])
        for t in ("fast", "middle", "slow"):
            values[t] = values["corrected"]
        q = contrast.summarize(values, take.cpu().numpy() != 0)
        for field in ("fast", "middle", "slow"):
            q.pop(field, None)
        out[name] = q
    return dict(
        n=len(x), forecast=err, effect=out, recommendations=torch.bincount(take, minlength=8).tolist()
    ), take.cpu().numpy()


def passes(result):
    err = result["forecast"]
    effect = result["effect"]
    return bool(
        sum(err["chosen"]) < sum(err["blind"])
        and effect["margin"]["supported"] >= 250
        and effect["threat"]["corrected"] < 0
        and effect["margin"]["corrected"] > 0
        and effect["original"]["corrected"] >= 0
    )


def banks(a):
    files = [paths.dataset(p) for p in a.banks]
    cfg = [c for _, c in files]
    if not a.preview and [(c["start"], c["stop"]) for c in cfg] != [(18, 144), (144, 272), (272, 320)]:
        raise ValueError("Unexpected sample boundaries")
    if any(c["config"] != dict(cfg[0]["config"], trained=c["stop"]) for c in cfg):
        raise ValueError("Different run")
    data = {k: np.concatenate([v[k] for v, _ in files[:-1]]) for k in files[0][0]}
    return data, files[-1][0], cfg


def learn(a):
    data, later, cfg = banks(a)
    torch.manual_seed(SEED)
    net = Pursuit().to(a.device)
    fit(net, data, a.device, 10 if a.preview else UPDATES)
    result, asked = evaluate(net, later, a.device)
    eligible = not a.preview and passes(result)
    net = net.cpu()
    local = torch.from_numpy(later["x"][paths.active(later["x"])])
    with torch.inference_mode():
        if not np.array_equal(net.select(local).numpy(), asked):
            raise ValueError("CPU choice differs from training")
    meta = dict(
        cfg[1]["config"],
        algorithm="catch-up-1",
        mode="feet",
        votes=TRIALS,
        stepsFit=UPDATES if not a.preview else 10,
        seedFit=SEED,
        eligible=eligible,
        version=paths.VERSION,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(sets=cfg, model=meta, result=result), f, indent=2, allow_nan=False)
    print("eligible", eligible, result["n"], result["recommendations"])
    print(result["forecast"])
    for label in ("margin", "threat", "original"):
        print(label, result["effect"][label])
    if eligible:
        rally.save(a.player, net, meta)


def arguments(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("banks", nargs=3, type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("player", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--preview", action="store_true")
    torch.set_num_threads(1)
    return parser.parse_args()


if __name__ == "__main__":
    learn(arguments())
