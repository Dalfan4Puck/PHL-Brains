"""Learn the correction due to pressure. Never supply either player with the other player's keys."""

from pathlib import Path
import argparse
import io
import json
import numpy as np
import torch
from . import separation, cuts, run


class Challenge:
    """Forecast a human turn, then measure how much the rival influenced it."""

    def __init__(self, models, inside=False):
        self.models = models
        self.inside = inside
        self.reset()

    def reset(self):
        self.recent = None
        self.age = 0
        self.intent = -1

    def act(self, o, one, three, belief, order):
        if not (
            o[0, 9] < 0.5
            and 2.0 < o[0, 82] < separation.KEEP
            and o[0, 18] < 0.5
            and o[0, 17] < 10.0
            and belief[0, 2] > 0.54
            and belief[0, 1] < 0.3
        ):
            self.reset()
            return None
        x = torch.from_numpy(separation.inputs(o, one, three))
        visible = torch.tensor([[0.0], [1.0]])
        role = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        estimates = []
        for net, mean, std in self.models:
            z = ((x - mean) / std).clamp(-6, 6).expand(2, -1)
            prob = net(z, role, visible)[:, 1:, :3].softmax(-1)
            estimates.append(prob.mean(1))
        forecast = torch.stack(estimates).mean(0).numpy()
        if self.recent is not None:
            forecast = 0.48 * forecast + 0.52 * self.recent
        self.recent = forecast
        blind, seen = forecast
        turn = int(seen.argmax())
        if self.intent != turn:
            self.age = 0
            self.intent = turn
        self.age += 1
        influence = seen - blind
        hand = o[0, 10]
        old = int(order[0, 0] * hand) + 1
        diff = float(influence[turn] - influence[old])
        # Change only a lateral key, and only if the opposing skater
        # made this choice more likely relative to the existing line.
        enabled = self.age >= 2 and diff > 0.055 and seen[turn] - seen[old] > 0.13 and seen[turn] > 0.48
        # Decide whether a lateral intervention still applies. The existing
        # neural chase and wrist keep control through a failed approach.
        if enabled and self.inside:
            from .goalstep import depth

            enabled = depth(o[0]) <= 0.65
        if enabled:
            order[0, 0] = hand * (turn - 1)
        return [-float(turn + 1), diff, float(self.age), float(enabled)]


def read(f, config):
    defender = carrier = None
    if "inside" in config and (config["inside"] is not True or "check" not in config):
        raise ValueError("Inside coverage requires a learned turn")
    if "check" in config:
        settings = config["check"]
        if not settings or not all(model["passed"]["defender"] for model in settings):
            raise ValueError("Unqualified human forecast")
        defender = Challenge(
            [cuts.read(f, model, f"mark{i}.") for i, model in enumerate(settings)],
            inside=config.get("inside", False),
        )
    if "rush" in config:
        if defender is not None:
            raise ValueError("Only one defensive approach")
        from . import avoid, stridechoice

        skills = {k[5:]: f[k] for k in f if k.startswith("rush.avoid.")}
        defender = stridechoice.Step(avoid.read(skills, config["rush"], defense=True))
    if "carry" in config:
        from . import avoid

        carrier = avoid.read(f, config["carry"])
    if carrier is None and defender is None:
        raise ValueError("Empty player")
    return carrier, defender


def equip(a):
    from . import actor

    with np.load(a.base, allow_pickle=False) as f:
        data = dict(f)
    info = json.loads(data["settings"].tobytes())
    if "steering" in info:
        raise ValueError("Already present")
    config = dict(base=run.digest(a.base))
    if getattr(a, "inside", False):
        if not a.check:
            raise ValueError("Inside coverage requires a learned turn")
        config["inside"] = True
    if a.check:
        human = []
        for i, name in enumerate(a.check):
            with np.load(name, allow_pickle=False) as f:
                details = json.loads(f["turns"].tobytes())
                human.append(dict(**details, digest=run.digest(name)))
                for k in f:
                    if k != "turns":
                        data[f"mark{i}." + k] = f[k]
        if len({r["source"] for r in human}) != 1 or len({r["digest"] for r in human}) != len(human):
            raise ValueError("Use distinct models from the same practices")
        config["check"] = human
    if getattr(a, "rush", None):
        if a.check:
            raise ValueError("Only one defensive approach")
        with np.load(a.rush, allow_pickle=False) as f:
            cfg = json.loads(f["avoidcfg"].tobytes())
            if cfg["lesson"]["models"][3] != config["base"] or cfg["selected"] != "rush":
                raise ValueError("Wrong backcheck parent")
            config["rush"] = dict(**cfg, digest=run.digest(a.rush))
            for k in f:
                if k.startswith("avoid."):
                    data["rush." + k] = f[k]
    if a.carry:
        with np.load(a.carry, allow_pickle=False) as f:
            cfg = json.loads(f["avoidcfg"].tobytes())
            if cfg["lesson"]["models"][2] != config["base"]:
                raise ValueError("Wrong parent")
            config["carry"] = dict(**cfg, digest=run.digest(a.carry))
            for k in f:
                if k.startswith("avoid."):
                    data[k] = f[k]
    info["steering"] = config
    data["settings"] = np.frombuffer(json.dumps(info, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    actor.load(buf)
    with a.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--check", type=Path, nargs="+")
    p.add_argument("--inside", action="store_true", help="Keep the usual neural chase once beaten")
    p.add_argument("--carry", type=Path)
    p.add_argument("--rush", type=Path)
    torch.set_num_threads(1)
    equip(p.parse_args())
