"""Use the PHL wrist approach during a pursuit. The reach reader gets the last word."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.mentor import student
from . import arrival, calm, returnstroke, run


def read(f, cfg):
    if (
        cfg["version"] != arrival.VERSION
        or cfg["inputs"] != 47
        or not cfg["qualified"]
        or not arrival.supported(cfg["check"])
    ):
        raise ValueError("Unqualified approach")
    model = arrival.Address(cfg["inputs"])
    items = {k: torch.from_numpy(f["arrival." + k]) for k in model.state_dict()}
    model.load_state_dict(items)
    mu, sd = f["arrival.mu"], f["arrival.sd"]
    if (
        mu.shape != sd.shape
        or sd.shape != (cfg["inputs"],)
        or not (sd > 0).all()
        or not all(np.isfinite(z).all() for z in (mu, sd, *[p.numpy() for p in items.values()]))
    ):
        raise ValueError("Invalid approach weights")
    return model.eval(), mu, sd


def support(o):
    """Keep the approach in its training domain, with or without rival possession."""
    return bool(o[0, 9] < 0.5 and 2.8 < o[0, 17] <= 16 and o[0, 18] < 0.5 and 3 < o[0, 2] <= 13.5)


def guide(earlier, old, order, target):
    """Respond to the next target once per decision without replacing the roll."""
    aim = order.copy()
    aim[1:] = np.clip(target, student.LO[1:], student.HI[1:])
    aim[1:] = old[1:] + 0.36 * (aim[1:] - old[1:])
    aim = returnstroke.ease(earlier, old, aim)
    if aim[0] != order[0] or not np.isfinite(aim).all():
        raise ValueError("Incompatible approach")
    return aim


class Grip(calm.Quiet):
    def __init__(self, quiet, grip):
        super().__init__(quiet)
        self.policy, self.center, self.scale = grip

    def reset(self):
        super().reset()
        self.output = [0.0] * 8

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        before = self.before
        result = super().act(o, one, three, belief, prior, request)
        # The first four outputs describe the existing reach reader.
        self.output += [0.0, 0.0, 0.0, self.output[-1]]
        if self.step < 4 or not support(o):
            return result
        if self.output[0]:
            risk, current = self.output[1:3]
        else:
            x = calm.features(o, one, three)
            z = torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))
            risk = float(self.net(z).sigmoid().max())
            current = float(belief[0, 5:7].max())
            self.output[1:3] = [risk, current]
        if not (risk < calm.LIMIT and current < 0.15):
            return result
        old = prior[:, 5:8]
        x = arrival.observe(o, one, three, old)
        z = torch.from_numpy(((x - self.center) / self.scale).clip(-5, 5))
        pred = self.policy(z).numpy()
        target = arrival.degrees(pred)[0] * student.flip(o[:, 10])[0, 1:]
        aim = guide(before, old[0], result[0, 5:8], target)
        adjusted = result.copy()
        adjusted[0, 5:8] = aim
        self.output[4:] = [
            1.0,
            float(target[0]),
            float(target[1]),
            float(not np.array_equal(adjusted, request)),
        ]
        return adjusted


def equip(a):
    with np.load(a.base, allow_pickle=False) as f:
        weights = dict(f)
    cfg = json.loads(weights.pop("settings").tobytes())
    if "calm" not in cfg or set(cfg) - {
        "format",
        "meta",
        "motor",
        "native",
        "paths",
        "read",
        "reader",
        "ready",
        "steering",
        "calm",
    }:
        raise ValueError("Expected the reach window")
    calm.read(weights, cfg["calm"])
    with np.load(a.model, allow_pickle=False) as f:
        addition = dict(f)
    spec = json.loads(addition.pop("arrivalcfg").tobytes())
    read(addition, spec)
    if (
        any(not k.startswith("arrival.") or k in weights for k in addition)
        or spec["practice"] != cfg["calm"]["sources"][0]
    ):
        raise ValueError("Unrelated approach")
    cfg["address"] = {**spec, "base": run.digest(a.base), "model": run.digest(a.model)}
    with a.out.open("xb") as f:
        np.savez_compressed(
            f,
            settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            **weights,
            **addition,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "model", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    equip(a)
