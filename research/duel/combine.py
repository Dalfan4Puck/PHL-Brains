"""Assemble frozen 1v1 policies with independent settings for backcheck and protection."""

from pathlib import Path
import json
import argparse
import numpy as np
from .actor import load


def combine(
    parent,
    dest,
    late=None,
    chase=1.0,
    hands=1.0,
    protect=False,
    min_conf=0.70,
    carry_only=False,
    wrist=None,
    reach=None,
    confidence=None,
    contain=False,
):
    with np.load(parent, allow_pickle=False) as f:
        out = dict(f)
    cfg = json.loads(out["settings"].tobytes())
    if cfg["format"] != "duel-press-1":
        raise ValueError("Bad parent")
    if late:
        with np.load(late, allow_pickle=False) as f:
            extra = json.loads(f["settings"].tobytes())
            if not extra["meta"].get("backcheck"):
                raise ValueError("Expected a backcheck model")
            if any(
                not np.array_equal(out[k], f[k])
                for k in f
                if k.startswith("reader.") or k in ("rmu", "rsd")
            ):
                raise ValueError("Different perception weights")
            cfg["late"] = dict(
                cfg=extra["motor"], info=extra["meta"], feet=chase, hands=hands, contain=contain
            )
            out.update({"late." + k: f[k] for k in f if k.startswith("motor.") or k in ("mu", "sd")})
    if wrist:
        with np.load(wrist, allow_pickle=False) as f:
            ext = json.loads(f["settings"].tobytes())
            if ext["format"] != "phl.link-student.v1" or not ext["notes"].get("pressure_fit"):
                raise ValueError("Expected a recovery wrist")
            cfg["recovery"] = ext
            out.update({"grip." + k: f[k] for k in f if k != "settings"})
    if reach is not None:
        cfg["meta"]["amount"] = reach
    if confidence is not None:
        cfg["paths"]["chase_min"] = confidence
    if protect:
        cfg["paths"].update(attack=1, min_conf=min_conf)
    if carry_only:
        cfg["meta"].update(threshold=1.01, amount=0.0, feet=False)
        cfg["paths"]["chase"] = 0.0
        if "late" in cfg:
            cfg["late"].update(feet=0.0, hands=0.0)
    out["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    with dest.open("xb") as f:
        np.savez_compressed(f, **out)
    load(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--late", type=Path)
    p.add_argument("--chase", type=float, default=1.0)
    p.add_argument("--hands", type=float, default=1.0)
    p.add_argument("--protect", action="store_true")
    p.add_argument("--min-conf", type=float, default=0.70)
    p.add_argument("--carry-only", action="store_true")
    p.add_argument("--wrist", type=Path)
    p.add_argument("--reach", type=float)
    p.add_argument("--confidence", type=float)
    p.add_argument("--contain", action="store_true")
    combine(**vars(p.parse_args()))
