"""Learn which part of a randomized change of skating direction is worth taking."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import arrivalpath, catchup as travel, contrast, rally, spar, stridepath as paths

STEPS = 1750
SEED = 80493
VERSION = "stride-response-1"
EXTRA_PRACTICE = "68a13d0f8513f6ab81288dddac28b3036fb2a4d4edf33376a8b351a005781380"
CHECKPOINT_40 = "21351b71a87fb6a7fce8551d541a5fc45fad7d32a75c383c09bf7ef46fd580ac"
TASKS = {"late": (paths.active, travel.passes), "pickup": (arrivalpath.active, arrivalpath.qualifies)}


def surprise(motion, act, prob):
    """For the chosen turn and drive, subtract each average displacement. Shape N x 6."""
    if motion.shape != (len(prob), 8, 6):
        raise ValueError("Expected seven alternatives and a reference")
    # Column 0 serves both unmodified choices, 1-3 are turns, and 4-7 are drive choices.
    both = torch.cat([motion[:, :4], motion[:, :1], motion[:, 4:]], 1)
    picked = nn.functional.one_hot(act[:, 0].long(), 4)
    gear = nn.functional.one_hot(act[:, 1].long(), 5)
    centered = torch.cat((picked, gear), 1) - prob[:, :9]
    return (both * centered[..., None]).sum(1)


def payoff(data):
    idx = paths.FIELDS.index
    return data[:, idx("payoff")] + 0.6 * data[:, idx("own")] - 0.10 * data[:, idx("separate")]


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(
            nn.Linear(spar.INPUT, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Linear(112, 72),
            nn.SiLU(),
            nn.Dropout(0.12),
        )
        self.normal = nn.Linear(72, 1)
        self.gradient = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 6, bias=False))

    def forward(self, z):
        view = self.scene(z)
        # Fit a baseline without requiring it to anticipate which intervention was drawn.
        return self.normal(view).squeeze(-1), self.gradient(view)


def value_of_change(models, z, course):
    slopes = torch.stack([m(z)[1] for m in models])
    gain = (course[None] * slopes[:, :, None]).sum(-1)
    return gain.mean(0) - 0.60 * gain.std(0, unbiased=False)


class Response(travel.Pursuit):
    def __init__(self):
        super().__init__()
        self.models = nn.ModuleList(Value() for _ in range(travel.TRIALS))
        self.tasks = list(TASKS)

    def enabled(self, x):
        flag = TASKS[self.tasks[0]][0](x)
        for key in self.tasks[1:]:
            flag = flag | TASKS[key][0](x)
        return flag

    def deviations(self, x):
        choices = self.options[None].expand(len(x), -1, -1)
        _, body, _ = self.forecast(x, choices)
        pose = body.mean(0)
        return ((pose - pose[:, :1]) / self.scale[:, :2]).flatten(2)

    def select(self, x):
        outputs = []
        for row in x.split(768):
            score = value_of_change(self.models, self.inputs(row), self.deviations(row))
            value, idx = score.max(-1)
            outputs.append(torch.where(self.enabled(row) & (value > 0.015), idx, 0))
        return torch.cat(outputs)

    def decide(self, x, allowed):
        out = x.new_zeros(1, contrast.COUNT)
        if not (allowed[0] and allowed[1] and bool(self.enabled(x)[0])):
            return out
        return out.scatter_(1, self.axis[self.select(x)][:, None], 1.0)


def restore(meta):
    usable = meta.get("tasks", [])
    if (
        meta.get("algorithm") != VERSION
        or meta.get("strideUpdates") != STEPS
        or meta.get("strideSeed") != SEED
        or not usable
        or not isinstance(usable, list)
        or set(usable) - set(TASKS)
        or len(set(usable)) != len(usable)
    ):
        raise ValueError("Invalid response weights")
    travel.restore(meta)
    net = Response()
    net.tasks = usable
    return net


def fit(net, data, device, steps):
    x, act, game, _, _, values, prob = travel.view(data, device)
    with torch.no_grad():
        # The displacement estimates have never seen the outcomes or assignments in this part.
        effect = torch.cat([net.deviations(rows) for rows in x.split(768)])
        adjusted = surprise(effect, act, prob)
        z = net.inputs(x)
    outcome = payoff(values)
    groups, index = torch.unique(game, return_inverse=True)
    reuse = 1.0 + net.enabled(x).float()
    for i, model in enumerate(net.models):
        torch.manual_seed(SEED + 119 * i)
        model.train()
        w = 0.30 + 0.70 * torch.empty(len(groups), device=device).exponential_()[index]
        samples = torch.multinomial(w * reuse, 320 * steps, replacement=True)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0023, weight_decay=0.14)
        for t, j in enumerate(samples.reshape(steps, 320)):
            if t == int(0.70 * steps):
                opt.param_groups[0]["lr"] = 0.0006
            base, slope = model(z[j])
            r = outcome[j] - base
            contribution = (adjusted[j] * slope).sum(1)
            mse = (r.detach() - contribution).square().mean()
            loss = r.square().mean() + mse + 0.04 * slope.square().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.3)
            opt.step()
        print(i + 1, "treatments", round(float(loss.detach()), 6), flush=True)
    net.eval()


def validate(cfg):
    a, b, c, d = cfg
    if [(q["start"], q["stop"]) for q in cfg] != [(18, 144), (144, 272), (272, 320), (0, 96)]:
        raise ValueError("Incompatible update windows")
    ref = a["config"]
    if ref["seeds"] != 908021 or any(q["config"] != dict(ref, trained=q["stop"]) for q in (b, c)):
        raise ValueError("Unexpected practice")
    expected = dict(
        ref,
        trained=96,
        batch=48,
        seeds=593447,
        warm=CHECKPOINT_40,
        source=[EXTRA_PRACTICE] * 2 + ref["source"],
    )
    if d["config"] != expected:
        raise ValueError("Need the contact run with both extra practice draws")


def learn(a):
    samples = [paths.dataset(path) for path in a.banks]
    cfg = [m for _, m in samples]
    if not a.preview:
        validate(cfg)
    first, u, v, later = [q for q, _ in samples]
    torch.manual_seed(travel.SEED)
    net = Response().to(a.device)
    travel.fit(net, first, a.device, 10 if a.preview else travel.UPDATES)
    learn = {k: np.concatenate([u[k], v[k]]) for k in u}
    fit(net, learn, a.device, 10 if a.preview else STEPS)
    result = {}
    votes = {}
    selected = []
    for name, (condition, passed) in TASKS.items():
        q, choice = travel.evaluate(net, later, a.device, condition=condition)
        result[name] = q
        votes[name] = choice
        if not a.preview and passed(q):
            selected.append(name)
        print(name, name in selected, q["n"], q["recommendations"])
        for key in ("own", "margin", "threat", "loose", "original"):
            print(key, q["effect"][key])
    net.cpu()
    with torch.inference_mode():
        for name, (condition, _) in TASKS.items():
            x = torch.from_numpy(later["x"][condition(later["x"])])
            if not np.array_equal(net.select(x).numpy(), votes[name]):
                raise ValueError("Action differs on CPU")
    meta = dict(
        cfg[2]["config"],
        algorithm=VERSION,
        version=paths.VERSION,
        mode="feet",
        votes=travel.TRIALS,
        stepsFit=travel.UPDATES if not a.preview else 10,
        seedFit=travel.SEED,
        strideSeed=SEED,
        strideUpdates=STEPS if not a.preview else 10,
        eligible=bool(selected),
        tasks=selected,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(sets=cfg, model=meta, **result), f, indent=2, allow_nan=False)
    if selected:
        net.tasks = selected
        rally.save(a.player, net, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("banks", nargs=4, type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("player", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--preview", action="store_true")
    torch.set_num_threads(1)
    learn(p.parse_args())
