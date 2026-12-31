"""Give a 1v1 player a new possession reader and compatible learned skills.

Use frozen weights. This tool reads no match outcomes, coordinates or replay identifiers.
"""

import argparse
import io
import json
from pathlib import Path
import numpy as np

from . import actor, run


def read(path, name):
    with np.load(path, allow_pickle=False) as f:
        weights = dict(f)
    cfg = json.loads(weights.pop(name).tobytes())
    if name == "settings" and cfg.get("format") != "duel-press-1":
        raise ValueError("Expected a duel player")
    return cfg, weights


def keys(role, source):
    if role == "entry":
        return {k for k in source if k.startswith("entry.") or k in ("amu", "asd", "aqmu", "aqsd")}
    prefix = {"observer": "eye.", "outlet": "outlet.", "rescue": "save."}[role]
    return {k for k in source if k.startswith(prefix)}


def combine(base, dest, **modules):
    cfg, data = read(base, "settings")
    versions = {"base": run.digest(base)}
    for role, path in modules.items():
        if path is None:
            continue
        if role in cfg:
            raise ValueError("Overlapping skill")
        if role == "observer":
            module, source = read(path, "eyeinfo")
            if not 0.1 <= module["temperature"] <= 10:
                raise ValueError("Uncalibrated observer")
        else:
            other, source = read(path, "settings")
            module = other[role]
            if role == "rescue" and ("protection" in cfg or module["stage"] != "last"):
                raise ValueError("Conflicting wrist weights")
            if role in ("entry", "outlet") and bool(module.get("carrying")) != (role == "outlet"):
                raise ValueError("Wrong skating role")
            # The parent networks for one role may omit the opposite wrist.
            # Require all shared trunk and required limb weights to agree.
            limb = "native" if role == "outlet" else "ready"
            if any(other.get(k) != cfg.get(k) for k in ("reader", "motor", "paths", limb)):
                raise ValueError("Wrong parent architecture")
            selected = keys(role, source)
            for k, value in source.items():
                if k not in selected and (k not in data or not np.array_equal(data[k], value)):
                    raise ValueError("Wrong base weights")
        subset = keys(role, source)
        if not subset or subset.intersection(data):
            raise ValueError("Missing or conflicting weights")
        cfg[role] = module
        data.update({k: source[k] for k in sorted(subset)})
        versions[role] = run.digest(path)
    if len(versions) == 1:
        raise ValueError("No new skills supplied")
    cfg["assembled"] = versions
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    actor.load(buf)
    with dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    for k in ("observer", "entry", "outlet", "rescue"):
        p.add_argument("--" + k, type=Path)
    combine(**vars(p.parse_args()))
