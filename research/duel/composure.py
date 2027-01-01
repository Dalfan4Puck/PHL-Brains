"""Skater for the paired trial of a neural forecast of wrist reversals."""

import argparse
import json
import io
from pathlib import Path

import numpy as np
import torch

from . import actor, calm, leadwrist as lead, recount, run


def load(f, config):
    cfg = config["forecast"]
    if (
        config["base"] != recount.BOTH_ENDS
        or cfg["version"] != lead.VERSION
        or cfg["window"] != config["reader"]
        or cfg["seed"] != lead.SEED
        or cfg["steps"] != lead.STEPS
        or cfg["level"] != lead.LEVEL
        or cfg["sources"] != config["window"]["sources"]
        or not cfg["passed"]
        or not lead.passes(cfg["held"])
    ):
        raise ValueError("Expected the verified Two-way wrist and reach estimates")
    net = lead.Net()
    params = {k: torch.from_numpy(f["coast." + k]) for k in net.state_dict()}
    net.load_state_dict(params)
    mu, sd = f["coast.mu"], f["coast.sd"]
    if (
        mu.shape != (lead.WIDTH,)
        or mu.shape != sd.shape
        or not (sd > 0).all()
        or not all(np.isfinite(v).all() for v in (mu, sd, *[v.numpy() for v in params.values()]))
    ):
        raise ValueError("Invalid forecast parameters")
    return (net.eval(), mu, sd), calm.read(f, config["window"])


class Composure:
    """Count from the executed wrist, never from a request we have suppressed."""

    def __init__(self, bundle):
        self.prediction, self.window = bundle
        self.reset()

    def reset(self):
        self.t = 0
        self.before = None
        self.output = [0.0] * 4

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        was = self.before
        previous = prior[:, 5:8]
        self.before = previous.copy()
        self.output = [0.0] * 4
        self.t += 1
        now = request[:, 5:8]
        if self.t < 3 or not (abs(now - previous) >= lead.ACTIVE).any():
            return request
        x = lead.sensors(o, one, three, was, previous, request)
        p = lead.predict(self.prediction, x)
        if p[:, :3].max() <= lead.LEVEL:
            return request
        risk = lead.predict(self.window, x[:, :129]).max(-1)
        response = lead.regulate(previous, now, p[:, :3], risk, p[:, 3])
        axes = response[0] != now[0]
        self.output = [
            float(axes.dot(np.array([1, 2, 4]))),
            float(risk[0]),
            float(p[0, 3]),
            float(axes.any()),
        ]
        if not axes.any():
            return request
        result = request.copy()
        result[:, 5:8] = response
        return result


def equip(base, window, forecast, output):
    if run.digest(base) != recount.BOTH_ENDS:
        raise ValueError("Wrong starting skater")
    with np.load(base, allow_pickle=False) as f:
        fields = dict(f)
    settings = json.loads(fields.pop("settings").tobytes())
    cfg = dict(base=run.digest(base), reader=run.digest(window))
    for path, name, key, prefix in [
        (window, "window", "calmconfig", "calm."),
        (forecast, "forecast", "manifest", "coast."),
    ]:
        with np.load(path, allow_pickle=False) as f:
            cfg[name] = json.loads(f[key].tobytes())
            for k in f.files:
                if k == key:
                    continue
                if not k.startswith(prefix) or k in fields:
                    raise ValueError("Unexpected weight")
                fields[k] = f[k]
    settings["composure"] = cfg
    fields["settings"] = np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **fields)
    buf.seek(0)
    if len(actor.load(buf)) != 45:
        raise ValueError("Wrist not attached")
    with output.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "window", "forecast", "output"):
        p.add_argument(k, type=Path)
    equip(**vars(p.parse_args()))
