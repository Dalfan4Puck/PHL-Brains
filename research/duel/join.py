"""Compose two frozen options. Both read only the skater's legal observations."""

import argparse
import json
from pathlib import Path
import numpy as np
from .actor import load


def join(pressure, protect, dest):
    with np.load(pressure, allow_pickle=False) as z:
        out = dict(z)
    with np.load(protect, allow_pickle=False) as z:
        other = dict(z)
    main, second = [json.loads(d["settings"].tobytes()) for d in (out, other)]
    if main["format"] != "duel-press-1" or main["format"] != second["format"]:
        raise ValueError("Wrong player type")
    if main["paths"]["attack"] or second["paths"]["chase"]:
        raise ValueError("Use separate options")
    if "risk" in main or "protection" in main or "late" in second:
        raise ValueError("Use uncombined players")
    for key in ("rmu", "rsd", *(k for k in out if k.startswith("reader."))):
        if not np.array_equal(out[key], other[key]):
            raise ValueError("Mismatched readers")
    main["risk"] = second["risk"]
    main["protection"] = second["paths"]
    if "poise" in second:
        main["poise"] = second["poise"]
    for k, v in other.items():
        if k.startswith("path.") or k in ("pmu", "psd"):
            out["save." + k] = v
        if k.startswith(("sense.", "poise.")) or k in ("smu", "ssd", "pomu", "posd"):
            out[k] = v
    out["settings"] = np.frombuffer(json.dumps(main, sort_keys=True).encode(), "u1")
    with dest.open("xb") as f:
        np.savez_compressed(f, **out)
    load(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pressure", "protect", "dest"):
        p.add_argument(k, type=Path)
    join(**vars(p.parse_args()))
