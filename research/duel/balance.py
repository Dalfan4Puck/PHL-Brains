"""After a recovery, let the predicted grip decide whether to start an evasive turn."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from . import nexttouch, recount, run

VERSION = "guard-carry-1"
PREFIX = "balance."


def allow(history, own, risk):
    return bool(history >= 5 and own > 0.5 and risk < 0.5)


class Balance:
    """Only the last completed read informs this offer. Never interrupt a turn."""

    def __init__(self, model, carry):
        self.net, self.mu, self.sd = model
        self.carry = carry
        self.reset()

    def reset(self):
        self.before = self.state = None
        self.history = self.own = self.blocked = 0
        self.risk = 1.0
        self.output = [0.0] * 4

    def __call__(self, x):
        turn, value = self.carry(x)
        if turn and not allow(self.history, self.own, self.risk):
            self.blocked = int(turn)
            return 0, 0.0
        return turn, value

    @torch.inference_mode()
    def observe(self, o, one, prior, request):
        # Log the values used for the previous choice before advancing the clock.
        self.output = [-41.0, self.risk, self.own, float(self.blocked)] if self.blocked else [0.0] * 4
        self.blocked = 0
        before = prior if self.before is None else self.before
        x = nexttouch.sense(o, one, prior, before, request[:, :5])
        out, self.state = self.net(
            torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))[:, None], self.state
        )
        self.own, self.risk = out[0, 0, :2].sigmoid().tolist()
        self.before = prior.copy()
        self.history += 1


def read(f, cfg):
    if cfg["method"] != VERSION or cfg["parent"] != recount.LINE:
        raise ValueError("Expected Line and its retention forecast")
    weights = {k[len(PREFIX) :]: f[k] for k in f if k.startswith(PREFIX)}
    if json.loads(weights["keep"].tobytes()) != cfg["net"]:
        raise ValueError("Wrong forecast")
    return nexttouch.read(weights, cfg["net"])


def equip(base, model, dest):
    from . import actor

    if run.digest(base) != recount.LINE:
        raise ValueError("Use the original Line")
    with np.load(base, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    with np.load(model, allow_pickle=False) as f:
        cfg["balance"] = dict(
            method=VERSION,
            parent=run.digest(base),
            source=run.digest(model),
            net=json.loads(f["keep"].tobytes()),
        )
        data.update({PREFIX + k: f[k] for k in f})
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    if actor.load(buf)[43] is None:
        raise ValueError("Unloaded forecast")
    with dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "model", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    equip(a.base, a.model, a.dest)
