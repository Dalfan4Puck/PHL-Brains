"""Equip one Switch player with complementary neural decisions trained on the same parent."""

import argparse
import json
from pathlib import Path
import numpy as np
from . import run

PARTS = {"lane": "lane.", "exit": "exit.", "steering": "avoid."}


def combine(data, name, part, parent):
    if name not in PARTS:
        raise ValueError("Unknown attachment")
    cfg = json.loads(data["settings"].tobytes())
    other = json.loads(part["settings"].tobytes())
    if name in cfg or set(other).intersection(PARTS) != {name}:
        raise ValueError("Expected one new decision")
    spec = other.pop(name)
    if {k: v for k, v in cfg.items() if k not in PARTS} != other:
        raise ValueError("Base configuration changed")
    if name == "lane":
        base = spec["parent"]
    elif name == "steering":
        base = spec["base"]
    else:
        base = spec["lesson"]["models"][2]
    if base != parent:
        raise ValueError("Decision was trained on a different player")
    common = {k for k in data if k != "settings" and not k.startswith(tuple(PARTS.values()))}
    added = {k for k in part if k.startswith(PARTS[name])}
    if not added or added.intersection(data) or set(part) != common | added | {"settings"}:
        raise ValueError("Unexpected or missing weights")
    for key in common:
        if data[key].dtype != part[key].dtype or not np.array_equal(data[key], part[key]):
            raise ValueError("Base parameters changed")
    if not all(np.isfinite(part[key]).all() for key in added):
        raise ValueError("Invalid weights")
    cfg[name] = spec
    result = dict(data)
    result.update({k: part[k] for k in sorted(added)})
    result["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    return result


def assemble(base, pursuit, safety, out, carry=None):
    with np.load(base, allow_pickle=False) as f:
        data = dict(f)
    if set(json.loads(data["settings"].tobytes())).intersection(PARTS):
        raise ValueError("Need an unmodified base")
    parent = run.digest(base)
    for name, path in (("lane", pursuit), ("exit", safety), ("steering", carry)):
        if path is not None:
            with np.load(path, allow_pickle=False) as f:
                data = combine(data, name, dict(f), parent)
    with out.open("xb") as target:
        np.savez_compressed(target, **data)
    print(out.name, run.digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("base", "pursuit", "safety", "out", "--carry"):
        p.add_argument(item, type=Path)
    assemble(**vars(p.parse_args()))
