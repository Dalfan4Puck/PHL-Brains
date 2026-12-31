"""Track a learned human movement with the wrist, refreshing each frame."""

from pathlib import Path
import argparse
import io
import json
import numpy as np
import torch
from research.mentor import student
from . import battles, imitate, translate, run


def commands(o, one, three, prior, order, t, models, visible=True):
    """Predict a legal one-frame correction in physical pitch and yaw coordinates."""
    (style, mu, sd), (motor, mm, ss) = models
    view = torch.from_numpy(battles.inputs(o, one, three))
    z = ((view - mu) / sd).clamp(-6, 6)
    p = style(z if visible else imitate.blind(z))
    mean, peak = imitate.estimate(p)
    plan = 0.50 * (mean + peak)
    sense = translate.state(o, one, three, prior, order[:, :5], order[:, 5], t)
    key = ((torch.from_numpy(sense) - mm) / ss).clamp(-6, 6)
    delta = motor(key, plan).numpy() * student.LIMIT[1:]
    desired = prior[:, 1:] + delta * student.flip(o[:, 10])[:, 1:]
    return desired, plan.numpy()


def opportunity(o):
    body = o[:, 80:82]
    tip = o[:, 86:88] + 0.1 * o[:, 84:86]
    rival = np.linalg.norm(tip - o[:, 15:17], axis=-1)
    near = (rival < 1.5) | (o[:, 29] < 1.25)
    return (
        (o[:, 9] < 0.5)
        & (o[:, 17] < battles.LIMIT)
        & (o[:, 18] < 0.42)
        & (o[:, 29] < 2.7)
        & (np.linalg.norm(body, axis=1) < 6.5)
        & (rival < 2.7)
        & near
    )


def read(f, cfg):
    human = cfg["human"]
    motor = cfg["motor"]
    if (
        not all(human["passed"][v] for v in ("both", "carrier", "defender"))
        or human["future"] != list(battles.FUTURE)
        or motor["future"] != human["future"]
        or not motor["passed"]
        or human["delay"] != battles.DELAY
        or not 0.0 < cfg["amount"] <= 0.5
    ):
        raise ValueError("Unqualified movement or inconsistent clocks")
    return (imitate.read(f, human, "arc."), translate.read(f, motor, "inv.")), cfg


class Follow:
    def __init__(self, weights):
        self.models, self.cfg = weights
        self.reset()

    def reset(self):
        self.correction = np.zeros(2, "f")
        self.output = [0.0] * 4
        self.tick = 0

    @torch.inference_mode()
    def act(self, o, one, three, prior, order):
        self.output = [0.0] * 4
        t = self.tick
        self.tick += 1
        if t < 3 or not opportunity(o)[0]:
            self.correction[:] = 0
            return order
        desired, path = commands(
            o, one, three, prior[:, 5:8], order, np.array([t]), self.models, self.cfg["visible"]
        )
        # A bounded deviation from the ongoing movement. Smooth the
        # correction, not the original response to a sudden change of play.
        bias = (desired[0] - order[0, 6:8]).clip(-student.LIMIT[1:], student.LIMIT[1:])
        extra = bias * self.cfg["amount"]
        self.correction = 0.42 * self.correction + 0.58 * extra
        lo = np.maximum(student.LO[1:], prior[0, 6:8] - student.LIMIT[1:])
        hi = np.minimum(student.HI[1:], prior[0, 6:8] + student.LIMIT[1:])
        changed = order.copy()
        changed[0, 6:8] = np.clip(order[0, 6:8] + self.correction, lo, hi)
        effect = changed[0, 6:8] - order[0, 6:8]
        self.output = [
            float(path[0, 1, 0]),
            float(effect[0]),
            float(effect[1]),
            float(np.max(abs(effect)) > 1e-5),
        ]
        return changed


def equip(a):
    from . import actor

    with np.load(a.base, allow_pickle=False) as f:
        values = dict(f)
    settings = json.loads(values["settings"].tobytes())
    if any(k in settings for k in ("reply", "pitch", "motionGuide", "duet", "exit")):
        raise ValueError("A player already has a second wrist")
    cfg = dict(amount=a.amount, visible=not a.blind, base=run.digest(a.base))
    for file, prefix, meta, key in [
        (a.style, "arc.", "style", "human"),
        (a.inverse, "inv.", "inverse", "motor"),
    ]:
        with np.load(file, allow_pickle=False) as f:
            cfg[key] = json.loads(f[meta].tobytes())
            cfg[key + "File"] = run.digest(file)
            for k in f:
                if k != meta:
                    if prefix + k in values:
                        raise ValueError("Conflicting weights")
                    values[prefix + k] = f[k]
    settings["motionGuide"] = cfg
    values["settings"] = np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
    stream = io.BytesIO()
    np.savez_compressed(stream, **values)
    stream.seek(0)
    actor.load(stream)
    with a.out.open("xb") as f:
        f.write(stream.getvalue())
    print(run.digest(a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "style", "inverse", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--amount", type=float, default=0.36)
    p.add_argument("--blind", action="store_true")
    torch.set_num_threads(1)
    equip(p.parse_args())
