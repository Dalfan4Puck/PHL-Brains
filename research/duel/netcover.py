"""Give Two-way the trained safety choice in front of the defending goal."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import recount


def merge(two, safe):
    cfg = json.loads(two["settings"].tobytes())
    net = json.loads(safe["settings"].tobytes())
    skill = net.pop("exit")
    base = {k: v for k, v in cfg.items() if k not in {"balance", "combination", "release", "steering"}}
    if (
        base != net
        or "exit" in cfg
        or not skill["passed"]
        or skill["lesson"]["partial"]
        or skill["lesson"]["models"][2] != recount.SWITCH
        or cfg["steering"]["base"] != recount.SWITCH
        or cfg["release"]["parent"] != recount.SWITCH
    ):
        raise ValueError("Different parents or unfinished training")
    out = dict(two)
    new = 0
    for k in safe:
        if k.startswith("exit."):
            if k in two or not np.isfinite(safe[k]).all():
                raise ValueError("Duplicate or invalid weights")
            out[k] = safe[k]
            new += 1
        elif k != "settings" and (k not in two or not np.array_equal(two[k], safe[k])):
            raise ValueError("Different underlying skaters")
    if not new:
        raise ValueError("Empty clearance model")
    cfg["exit"] = skill
    out["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    return out


def equip(two, safe, dest):
    from . import actor, run

    if run.digest(two) != recount.BOTH_ENDS or run.digest(safe) != recount.SAFETY:
        raise ValueError("Expected the published Two-way and Safety models")
    with np.load(two, allow_pickle=False) as a, np.load(safe, allow_pickle=False) as b:
        player = merge(dict(a), dict(b))
    buf = io.BytesIO()
    np.savez_compressed(buf, **player)
    buf.seek(0)
    actor.load(buf)
    with dest.open("xb") as f:
        f.write(buf.getvalue())
    print("Cover", run.digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("two", "safe", "dest"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    equip(args.two, args.safe, args.dest)
