"""A small recurrent wrist correction to make the next touch under control."""

import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch

from research.mentor import student
from . import nexttouch, recount, run

PREFIX = "retention."
TAG = -40
VERSION = "close-carry-1"
LIMIT = np.array([1.5, 2.4], "f")


def steer(before, prior, request, bias):
    """Only change pitch and yaw, within both the recent motion and the usual limits."""
    if bias.shape != (2,) or not np.isfinite(bias).all():
        raise ValueError("Invalid wrist correction")
    if not np.any(bias):
        return request
    old = prior[0, 6:8]
    base = request[0, 6:8]
    velocity = old - before[0, 6:8]
    lo = np.maximum(student.LO[1:], old - student.LIMIT[1:])
    hi = np.minimum(student.HI[1:], old + student.LIMIT[1:])
    candidate = np.clip(base + np.clip(bias, -LIMIT, LIMIT), lo, hi)
    # If the original exceeded the player's limits, decline instead of
    # letting that clamp make a large, unmeasured intervention.
    candidate = np.where((base < lo) | (base > hi), base, candidate)
    changed = candidate - old
    turns = (changed * velocity < 0) & (np.minimum(abs(changed), abs(velocity)) > 3.0)
    candidate = np.where(turns, base, candidate)
    out = request.copy()
    out[0, 6:8] = candidate
    return out


class KeepClose:
    def __init__(self, model, gain=3.0):
        self.net, self.mu, self.sd = model
        self.gain = gain
        self.reset()

    def reset(self):
        self.state = self.before = None
        self.bias = np.zeros(2, "f")
        self.age = self.count = 0
        self.output = [0.0] * 4

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        if self.before is None:
            self.before = prior.copy()
        x = nexttouch.sense(o, one, prior, self.before, request[:, :5])
        y, self.state = self.net(
            torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))[:, None], self.state
        )
        values = y[0, 0]
        own, risk, _ = values[:3].sigmoid().tolist()
        motion = values[3:].numpy().reshape(2, 2, 2) * nexttouch.SCALE[:2]
        self.count += 1
        self.age = self.age + 1 if belief[0, 1] > 0.54 and own > 0.5 else 0
        active = (
            self.count >= 5
            and self.age >= 2
            and o[0, 9] < 0.5
            and o[0, 18] < 0.46
            and o[0, 17] < 3.4
            and o[0, 29] < 1.0
            and risk > 0.20
        )
        if active:
            amount = self.gain * min(1.0, (risk - 0.2) / 0.6)
            delta = (motion[1] - motion[0]).mean(0)
            delta[1] *= o[0, 10]
            self.bias = 0.35 * self.bias + 0.65 * np.clip(amount * delta, -LIMIT, LIMIT)
        else:
            self.bias.fill(0)
        target = steer(self.before, prior, request, self.bias)
        changed = not np.array_equal(target, request)
        self.output = [float(TAG), risk, own, float(changed)]
        self.before = prior.copy()
        return target


def read(f, cfg):
    if (
        cfg["method"] != VERSION
        or cfg["gain"] != 3.0
        or cfg["base"] not in (recount.ANGLECUT, recount.EVADE)
    ):
        raise ValueError("Unsupported wrist")
    pack = {k[len(PREFIX) :]: f[k] for k in f if k.startswith(PREFIX)}
    if json.loads(pack["keep"].tobytes()) != cfg["net"]:
        raise ValueError("Different retention model")
    model = nexttouch.read(pack, cfg["net"])
    return model, cfg["gain"], KeepClose


def equip(base, lesson, dest):
    from . import actor, keepclose

    parent = run.digest(base)
    if parent not in (recount.ANGLECUT, recount.EVADE):
        raise ValueError("Use Pursuit or Evade")
    with np.load(base, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    with np.load(lesson, allow_pickle=False) as f:
        cfg["retention"] = dict(
            base=parent,
            source=run.digest(lesson),
            method=VERSION,
            net=json.loads(f["keep"].tobytes()),
            gain=3.0,
        )
        data.update({PREFIX + k: f[k] for k in f})
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    buffer.seek(0)
    skill = actor.load(buffer)[32]
    if skill[2] is not keepclose.KeepClose:
        raise ValueError("Missing wrist")
    with dest.open("xb") as f:
        f.write(buffer.getvalue())
    print(run.digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "lesson", "dest"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    equip(a.base, a.lesson, a.dest)
