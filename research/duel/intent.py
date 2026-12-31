"""Estimate control in the next 180 ms, separately from the currently visible owner.

The rival blade gap feature is suggested by Uriel at Calibrated Ghosts in issue 18.
The player sees its own observations and reader only. See INTENT.md.
"""

from pathlib import Path
import argparse
import json
import torch
import numpy as np
from . import compete, forecast, run, pool, mind

SIZE = forecast.WIDTH + 4
PREFIX = "intent."
VERSION = "duel-pressure-1"


def train(a):
    with np.load(a.raw, allow_pickle=False) as f:
        meta = json.loads(f["settings"].tobytes())
        game = f["row"][:, 0]
        if (
            meta["horizon"] != compete.HORIZON
            or meta["fields"] != list(compete.FIELDS)
            or not np.isin(game, pool.GROUPS["learn"]).all()
        ):
            raise ValueError("Practice and labels required")
        x = torch.as_tensor(np.column_stack([f["x"], f["approach"]]), device=a.device)
        y = torch.as_tensor(f["y"], device=a.device)
        check = game % 7 == 0
        fit = torch.as_tensor(~check, device=a.device)
    if (
        not check.any()
        or not fit.any()
        or x.shape[1] != SIZE
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("Incomplete approaches")
    mu = x[fit].mean(0)
    sd = x[fit].std(0).clamp_min(0.04)
    ref = x[~fit, :3].cpu().numpy()
    data = ((x - mu) / sd).clamp(-6, 6)
    val = y[~fit].cpu().numpy()
    report = {}
    label = compete.FIELDS.index("give")

    def assess(p):
        return {
            k: forecast.quality(p, val[:, label], m)
            for k, m in dict(
                all=np.ones(len(p), bool),
                ours=ref[:, 1] > 0.5,
                neutral=ref[:, 0] > 0.5,
                oldRelaxes=ref[:, 2] < 0.59,
                checked=val[:, 7] > 0.5,
                battle=val[:, 9] > 0.5,
            ).items()
        }

    report["current"] = assess(ref[:, 2])
    for mode in ("lead", "approach"):
        model = forecast.trial(data, y, mode, fit, a.seed, a.steps)
        with torch.inference_mode():
            p = torch.cat(
                [model(forecast.active(v, mode))[:, label].sigmoid() for v in data[~fit].split(4096)]
            )
        report[mode] = assess(p.cpu().numpy())
        print(
            mode,
            [(k, round(v["auc"], 4), round(v["brier"], 4)) for k, v in report[mode].items()],
            flush=True,
        )
    meta.update(
        version=VERSION,
        source=run.digest(a.raw),
        fit=int(fit.sum()),
        held=int(check.sum()),
        seed=a.seed,
        steps=a.steps,
    )
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"),
            **{PREFIX + "mean": mu.cpu().numpy(), PREFIX + "std": sd.cpu().numpy()},
            **mind.arrays(model, PREFIX),
        )
    with a.report.open("x") as f:
        json.dump(dict(meta=meta, reports=report), f, indent=2, allow_nan=False)


def equip(a):
    with np.load(a.base, allow_pickle=False) as f:
        old = dict(f)
    cfg = json.loads(old.pop("settings").tobytes())
    with np.load(a.model, allow_pickle=False) as f:
        values = dict(f)
    meta = json.loads(values.pop("meta").tobytes())
    if (
        meta["reader"] != run.digest(a.base)
        or "intent" in cfg
        or "observer" in cfg
        or not cfg.get("paths", {}).get("chase")
        or set(values) & set(old)
        or not all(k.startswith(PREFIX) for k in values)
    ):
        raise ValueError("Pressure must use its original parent")
    read(values, meta)
    cfg["intent"] = {**meta, "model": run.digest(a.model)}
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **old, **values
        )


def read(f, meta):
    if (
        meta.get("version") != VERSION
        or meta["fields"] != list(compete.FIELDS)
        or meta["horizon"] != compete.HORIZON
    ):
        raise ValueError("Unknown pressure forecast")
    net = forecast.Contest(inputs=SIZE)
    net.load_state_dict({k: torch.from_numpy(f[PREFIX + k]) for k in net.state_dict()})
    mu = torch.from_numpy(f[PREFIX + "mean"])
    sd = torch.from_numpy(f[PREFIX + "std"])
    if (
        mu.shape != (SIZE,)
        or sd.shape != (SIZE,)
        or not torch.isfinite(mu).all()
        or not torch.isfinite(sd).all()
        or sd.min() <= 0
    ):
        raise ValueError("Invalid forecast scale")
    return net.eval(), mu, sd, "approach"


class Read:
    """Use three earlier observations only. This history resets between shifts."""

    def __init__(self, bundle):
        self.weights = bundle
        self.reset()

    def reset(self):
        self.last = []
        self.step = 0
        self.output = [0.0] * 4

    def inputs(self, o, one, three, belief):
        q = belief[:, :3]
        a = self.last[-1] if self.last else q
        b = self.last[0] if self.last else q
        self.last = (self.last + [q.copy()])[-3:]
        self.step += 1
        self.output = [0.0] * 4
        if self.step <= 5 or o[0, 17] >= 9.0 or o[0, 82] >= 12.0:
            return None
        return np.column_stack([compete.features(o, one, three, q, a, b), compete.closing(o, three)])

    @torch.inference_mode()
    def estimate(self, o, one, three, belief):
        v = self.inputs(o, one, three, belief)
        if v is None:
            return None
        return forecast.predict(torch.from_numpy(v), self.weights)[0].numpy(), v

    def press(self, o, one, three, belief, p, threshold):
        result = self.estimate(o, one, three, belief)
        if result is None:
            return p
        forecast_now, x = result
        risk = float(forecast_now[compete.FIELDS.index("give")])
        self.output = [risk, float(x[0, -1]), float(p < threshold <= risk), 0.0]
        return max(risk, p)

    def note(self, pre, order):
        self.output[-1] = float(bool(self.output[-2]) and not np.array_equal(pre[0, :5], order[0, :5]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_subparsers(required=True)
    t = q.add_parser("train")
    for name in ("raw", "out", "report"):
        t.add_argument(name, type=Path)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--seed", type=int, default=76857)
    t.add_argument("--steps", type=int, default=2720)
    t.set_defaults(fn=train)
    e = q.add_parser("equip")
    for name in ("base", "model", "out"):
        e.add_argument(name, type=Path)
    e.set_defaults(fn=equip)
    torch.set_num_threads(1)
    a = p.parse_args()
    a.fn(a)
