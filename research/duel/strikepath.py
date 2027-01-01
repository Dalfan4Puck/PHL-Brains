"""Apply a measured three-request stroke to a reacting player, with the ordinary wrist as fallback."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch

from research.mentor import student
from . import deflect, mind, motion, rating, run, trajectory

ROLES = ("carrier", "defender")
COUNTDOWN = 10


def read(f, cfg):
    is_crossing = cfg["version"] == "deflection-crossing-1"
    longer = cfg["version"] == "next-second-1"
    resumed = cfg["version"] == "recent-contact-1" or longer
    open_carry = cfg["version"] == "in-stride-1"
    easing = cfg.get("ease")
    if open_carry or easing is not None:
        from . import returnstroke

        kind = "open" if open_carry else "contested"
        if (
            not easing
            or is_crossing
            or resumed
            or easing["kind"] != kind
            or not returnstroke.better(easing["results"], kind)
            or cfg["roles"] != (["open"] if open_carry else ["carrier"])
        ):
            raise ValueError("Unqualified return")
    inputs = 103
    options = 46
    if is_crossing or resumed:
        from . import crossing

        inputs, options = crossing.INPUTS, crossing.OPTIONS
    outputs = 12 + len(trajectory.EVENTS)
    if open_carry or resumed:
        from . import glidefit

        if open_carry:
            inputs, options = 117, 54
        outputs += len(glidefit.MORE) + (2 if longer else 0)
    if (
        (not is_crossing and not open_carry and not resumed and cfg["version"] != trajectory.VERSION)
        or (open_carry and not cfg["mechanics"])
        or not cfg["forecast"]
        or not cfg["roles"]
        or not set(cfg["roles"]) <= ({"open"} if open_carry else set(ROLES))
        or cfg["practice"]["preview"]
        or cfg["practice"]["attempts"] != (3672 if open_carry else 7417)
        or not np.array_equal(cfg["actions"], deflect.ACTIONS)
        or cfg["config"] != dict(inputs=inputs, options=options, outputs=outputs, width=112)
    ):
        raise ValueError("Need a complete, eligible intervention study")
    nets = []
    for i in range(cfg["count"]):
        net = rating.Rating(**cfg["config"])
        net.load_state_dict({k: torch.from_numpy(f[f"travel.{i}." + k]) for k in net.state_dict()})
        nets.append(net.eval())
    if not nets:
        raise ValueError("No policy")
    xm, xs, km, ks = [torch.from_numpy(f["travel." + k]) for k in ("xm", "xs", "km", "ks")]
    if (
        xm.shape != xs.shape
        or km.shape != ks.shape
        or xm.shape != (inputs,)
        or km.shape != (options,)
        or not (xs > 0).all()
        or not (ks > 0).all()
    ):
        raise ValueError("Mismatched normalization")
    response = motion.read(f, cfg["response"])

    def estimate(x, u):
        state = rating.apply(torch.from_numpy(x), xm, xs)
        keys = rating.apply(torch.from_numpy(u), km, ks)
        return rating.estimate(nets, state, keys).numpy()

    if is_crossing:
        return crossing.reader(f, cfg, estimate, response)
    if resumed:
        from . import remember

        return remember.reader(f, cfg, estimate, response)
    if open_carry:

        @torch.inference_mode()
        def open_move(o, last, old, order):
            x, u, plans, valid = glidefit.encode(o, last, old, order, response)
            idx, gain = glidefit.rank(estimate(x, u), valid, cfg["minimum"], cfg["penalty"])
            return int(idx[0]), float(gain[0]), plans[0, idx[0]]

        return ("open",), open_move, returnstroke.Blend

    @torch.inference_mode()
    def propose(o, old, order):
        x, u, plans = trajectory.encode(o, old, order, response)
        z = estimate(x, u)
        idx, value = trajectory.rank(
            z, trajectory.behind(o), cfg["minimum"], cfg["penalty"], trajectory.space(o)
        )
        return int(idx[0]), float(value[0]), plans[0, idx[0]]

    return tuple(cfg["roles"]), propose, returnstroke.Blend if easing else Stroke


def role(o, belief):
    # A pursuit includes the last approach from behind. No role is forced by the opening.
    if (
        o[0, 9] >= 0.5
        or o[0, 17] >= 3.4
        or o[0, 18] >= 0.38
        or o[0, 82] >= 5
        or max(belief[0, 1:3]) < 0.48
    ):
        return None
    if belief[0, 1] > belief[0, 2]:
        _, opposing, _ = mind.relative(o)
        if np.linalg.norm(opposing[0] - o[0, 15:17]) < 2.1 and o[0, 29] < 1.1:
            return "carrier"
    elif o[0, 29] < 1.6:
        return "defender"
    return None


def compatible(last, old, plan):
    if (
        plan.shape != (3, 3)
        or not np.isfinite(plan).all()
        or (plan < student.LO).any()
        or (plan > student.HI).any()
    ):
        return False
    speed = np.diff(np.vstack((last, old, plan)), axis=0)
    if (np.abs(speed[1:]) > student.LIMIT + 0.0001).any():
        return False
    abrupt = (speed[:-1] * speed[1:] < 0) & (np.minimum(abs(speed[:-1]), abs(speed[1:])) > 3)
    acceleration = np.linalg.norm(np.diff(speed[:, 1:], axis=0) / student.LIMIT[1:], axis=-1)
    return not abrupt.any() and acceleration.max() <= 1.0


class Stroke:
    def __init__(self, roles, decide):
        self.roles = roles
        self.decide = decide
        self.reset()

    def reset(self):
        self.before = self.plan = None
        self.count = self.off = self.left = self.t = 0
        self.output = [0.0] * 4

    def proposal(self, o, one, three, belief, last, old, request):
        if role(o, belief) not in self.roles:
            return None
        return self.decide(o, old, request)

    def act(self, o, one, three, belief, prior, request):
        t = self.t
        self.t += 1
        self.output = [0.0] * 4
        last = self.before
        self.before = prior[0, 5:8].copy()
        if self.off:
            self.off -= 1
        if t < 3:
            return request
        if self.left and (o[0, 9] >= 0.5 or o[0, 17] >= 3.8 or o[0, 18] > 0.50 or o[0, 29] > 2.1):
            self.left = 0
        if not self.left:
            if self.off:
                return request
            option = self.proposal(o, one, three, belief, last[None], prior[:, 5:8], request)
            if option is None:
                return request
            k, gain, plan = option
            if not 0 <= k < deflect.N or not np.isfinite(gain):
                raise ValueError("Invalid wrist decision")
            if not k or not compatible(last, self.before, plan):
                self.off = 2
                return request
            self.k, self.gain, self.plan = k, gain, plan.copy()
            self.left = 3
            self.off = COUNTDOWN
        key = self.plan[3 - self.left]
        if (abs(key - self.before) > student.LIMIT + 0.0001).any():
            self.left = 0
            return request
        result = request.copy()
        result[0, 5:8] = key
        self.left -= 1
        changed = not np.array_equal(result, request)
        self.count += int(changed)
        self.output = [float(-20 - self.k), self.gain, float(3 - self.left), float(changed)]
        return result


def equip(base, model, response, dest, other=None):
    with np.load(base, allow_pickle=False) as f:
        data = dict(f)
    settings = json.loads(data.pop("settings").tobytes())
    if set(settings) & {"travel", "deny", "motionGuide", "swing", "pull", "spar", "release"}:
        raise ValueError("Start with an unmodified wrist")
    with np.load(model, allow_pickle=False) as f:
        weights = dict(f)
    cfg = json.loads(weights.pop("travelcfg").tobytes())
    if cfg["motion"] != run.digest(response) or not all(k.startswith("travel.") for k in weights):
        raise ValueError("Unrelated wrist model")
    with np.load(response, allow_pickle=False) as f:
        cfg["response"] = json.loads(f["motioncfg"].tobytes())
        weights.update({k: f[k] for k in f if k.startswith("motion.")})
    if other is not None:
        if cfg.get("other") != run.digest(other) or cfg.get("base") != run.digest(base):
            raise ValueError("Expected the same second stick and reader")
        with np.load(other, allow_pickle=False) as f:
            cfg["othercfg"] = json.loads(f["othercfg"].tobytes())
            weights.update({k: f[k] for k in f if k.startswith("other.")})
    elif "other" in cfg:
        raise ValueError("Missing other blade model")
    if set(weights) & set(data) or not all(
        a.dtype.kind == "f" and np.isfinite(a).all() for a in weights.values()
    ):
        raise ValueError("Overlapping or invalid weights")
    read(weights, cfg)
    cfg["file"] = run.digest(model)
    settings["travel"] = cfg
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            settings=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1"),
            **weights,
            **data,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "model", "response", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--other", type=Path)
    equip(**vars(p.parse_args()))
