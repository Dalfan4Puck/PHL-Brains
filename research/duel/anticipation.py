"""Predict pressure from PHL games. Compare two matching neural decisions on CTU ice."""

from pathlib import Path
import argparse
import json

import numpy as np
import torch
from torch import nn

from . import rating, rushview as human, shoulderfit as base

SEED = 928741
STEPS = 2750
BATCH = 512
AUX = human.WIDTH * len(human.AHEAD)
COUNT = 7
FIT = 320
THRESHOLD = 0.045
PENALTY = 0.65
VERSION = "rush-anticipation-1"
DIMS = dict(base.DIMS, inputs=base.DIMS["inputs"] + AUX)


def new():
    return nn.Sequential(
        nn.Linear(human.sep.N, 192),
        nn.LayerNorm(192),
        nn.SiLU(),
        nn.Dropout(0.07),
        nn.Linear(192, 160),
        nn.LayerNorm(160),
        nn.SiLU(),
        nn.Linear(160, 128),
        nn.SiLU(),
        nn.Linear(128, AUX),
    )


def export(net, mu, sd):
    p = {"cover.human." + k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    p["cover.human.mean"] = mu.cpu().numpy()
    p["cover.human.std"] = sd.cpu().numpy()
    return p


def predictor(source, device):
    with np.load(source, allow_pickle=False) as f:
        if not np.array_equal(f["after"], human.AHEAD) or set(f["game"]) != set(human.LEARN):
            raise ValueError("Wrong replay split or timing")
        x, y = (torch.from_numpy(f[k]).to(device) for k in ("x", "y"))
        if x.shape != (len(y), human.sep.N) or y.shape != (len(x), AUX) or len(x) != 162643:
            raise ValueError("Missing PHL examples")
    mu, sd = rating.scale(x)
    x = rating.apply(x, mu, sd)
    y = rating.apply(y, *rating.scale(y))
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Bad replay data")
    torch.manual_seed(SEED)
    model = new().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0024, weight_decay=0.06)
    batches = torch.randint(len(x), (STEPS, BATCH), device=device)
    for step, idx in enumerate(batches):
        if step in (1700, 2400):
            opt.param_groups[0]["lr"] *= 0.32
        result = model(x[idx])
        loss = nn.functional.smooth_l1_loss(result, y[idx], beta=0.35)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
    model.eval()
    with torch.no_grad():
        guess = torch.cat([model(z) for z in x.split(2048)])
        errors = (guess - y).abs().mean(0).reshape(len(human.AHEAD), -1).mean(1)
        zero = y.abs().mean(0).reshape(len(human.AHEAD), -1).mean(1)
    print("PHL training only", len(x), errors.tolist(), zero.tolist(), flush=True)
    return export(model, mu, sd)


def anticipate(f):
    net = new()
    net.load_state_dict({k: torch.from_numpy(f["cover.human." + k]) for k in net.state_dict()})
    net.eval()
    mu, sd = [torch.from_numpy(f["cover.human." + k]) for k in ("mean", "std")]
    if mu.shape != (human.sep.N,) or sd.shape != mu.shape or not (sd >= 0.04).all():
        raise ValueError("Wrong feature scales")

    @torch.inference_mode()
    def augment(x):
        if x.ndim != 2 or x.shape[1] != base.DIMS["inputs"] or not np.isfinite(x).all():
            raise ValueError("Expected the skater's legal pressure view")
        visible = torch.from_numpy(x[:, : human.sep.N])
        forecast = net(rating.apply(visible, mu, sd))
        return np.column_stack([x, forecast.clip(-5, 5).numpy()])

    return augment


def header():
    return dict(
        version=VERSION,
        count=COUNT,
        config=DIMS,
        threshold=THRESHOLD,
        penalty=PENALTY,
        steps=FIT,
        seed=SEED,
        pretrain=STEPS,
        games=list(human.LEARN),
        after=list(human.AHEAD),
    )


def check(result):
    def held(which):
        return sum(result[which][tag]["player"]["current"] for tag in base.NAMES)

    if held("forecast") <= held("alone"):
        return False
    for tag in base.NAMES:
        r = result["forecast"][tag]
        if (
            r["changed"] < 10
            or not r["passed"]
            or not all(
                base.qualifies(r["player"], r[k]) and r["player"]["opponentTook"] <= r[k]["opponentTook"]
                for k in ("first", "second")
            )
        ):
            return False
    return True


def validate(cfg):
    if any(cfg[k] != v for k, v in header().items()) or not cfg["passed"] or not check(cfg["results"]):
        raise ValueError("Unqualified movement model")
    for name in base.NAMES:
        info = cfg["source"][name]
        if (
            info["models"] != base.stamp(name)
            or info["partial"]
            or info["attempts"] != base.TOTAL
            or not 0 < info["held"] < info["stable"] <= base.TOTAL
            or info["seed"] != 486013
        ):
            raise ValueError("Different opponents or practice pool")


def unpack(f, cfg):
    validate(cfg)
    augment = anticipate(f)
    choose = rating.unpack(f, "cover", cfg)
    return lambda x, u: choose(augment(x), u)


def train(a):
    src = {name: base.examples(getattr(a, name), name, a.preview) for name in base.NAMES}

    def joined(k):
        return np.concatenate([src[name][0][k] for name in base.NAMES])

    x = joined("x")
    keys = base.action_features(x)
    games = joined("route")[:, 0]
    y = base.labels(joined("scores"), joined("changes"))
    with np.load(a.pretrained, allow_pickle=False) as f:
        params = dict(f)
    aug = anticipate(params)
    results = {}
    cfg = header()
    cfg["source"] = {name: src[name][1] for name in base.NAMES}
    for mode, features in (("alone", x), ("forecast", aug(x))):
        terms = [torch.as_tensor(v, device=a.device) for v in (features, keys, y, games, games % 7 != 0)]
        lesson = rating.Lesson(*terms, SEED).fit(2 if a.preview else COUNT, 8 if a.preview else FIT)
        ids = rating.choices(lesson.rate(), THRESHOLD, PENALTY)[0].cpu().numpy()
        results[mode] = {}
        start = 0
        for name in base.NAMES:
            trial, _, fit = src[name]
            n = len(fit)
            stats = base.assess(trial, ids[start : start + n], fit if a.preview else ~fit)
            results[mode][name] = stats
            start += n
            print(
                mode,
                name,
                stats["changed"],
                stats["together"],
                [
                    [
                        stats[k][t]
                        for t in (
                            "current",
                            "margin",
                            "movingFree",
                            "opponentTook",
                            "swings",
                            "gf",
                            "ga",
                        )
                    ]
                    for k in ("first", "player", "second")
                ],
                flush=True,
            )
    if a.preview:
        return
    cfg["results"] = results
    cfg["passed"] = check(results)
    print("qualifies", cfg["passed"])
    with a.report.open("x", encoding="utf8") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    if cfg["passed"]:
        params.update(lesson.pack("cover"))
        decide = unpack(params, cfg)
        test = games % 7 == 0
        single = decide(x[test], keys[test])[0].numpy()
        if not np.array_equal(single, ids[test]):
            raise ValueError("On-ice CPU cannot reproduce the decisions")
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f, **params, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    s = sub.add_parser("pretrain")
    t = sub.add_parser("train")
    s.add_argument("source", type=Path)
    s.add_argument("weights", type=Path)
    for key in ("pretrained", *base.NAMES, "report", "dest"):
        t.add_argument(key, type=Path)
    t.add_argument("--preview", action="store_true")
    for cmd in (s, t):
        cmd.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.task == "pretrain":
        data = predictor(a.source, a.device)
        with a.weights.open("xb") as f:
            np.savez_compressed(f, **data)
    else:
        train(a)
