"""Equip a qualifying two-player lesson. A skater decides from one view at a time."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import actor, duelnet, encounter, livehands, motion, observer, rating, recount, run, tipcast

# Canonical motion, rival blade and possession observer.
MODELS = [
    "0e2a6d1308343aa3afd01ee0b1cfbaa5862cf2d564c4fa125671b4e8c1cd6b93",
    "dc5112aa3e2f32112e8cffec586010bbcbf73fc75aadbd6e6422ab0f0f768b3e",
    "2a3b812204f5a0a873668e3046a550cda7edd1fe0f58f521a8dc67f6a45777d7",
]
DIMS = dict(inputs=175, options=42, outputs=len(duelnet.PLAY))
BASIC = ("straight", "protect", "check")
JOINT = ("hold", "challenge")
KINDS = BASIC + JOINT


def validate(cfg, selected):
    info = cfg["info"]
    expected = [run.NIGHT3, run.SIX, recount.SWITCH, recount.SWITCH, *MODELS]
    dimensions = DIMS
    if "human" in cfg:
        from . import playpath

        if cfg.get("joint"):
            raise ValueError("Human paths are fitted for individual roles")
        dimensions = playpath.DIMS
    if (
        cfg["version"] != duelnet.VERSION
        or cfg["config"] != dimensions
        or info["partial"]
        or info["models"][:7] != expected
        or info["models"][-1] != "defender"
        or info["attempts"] != livehands.TOTAL
        or not 0 < info["held"] < info["stable"] <= info["attempts"]
        or cfg["steps"] <= 0
        or cfg["count"] <= 0
    ):
        raise ValueError("Incomplete encounter lesson or wrong parent")
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(cfg["accepted"]) <= set(JOINT if cfg.get("joint") else BASIC)
        or {"protect", "straight"} <= set(selected)
    ):
        raise ValueError("Select only qualifying roles and one carrier")


def choose(f, cfg, selected):
    validate(cfg, selected)
    human = None
    if "human" in cfg:
        from . import matchpath, playpath

        human = matchpath.read(f, cfg["human"])
    shared = rating.unpack(f, "encounter.joint", cfg) if cfg.get("joint") else None
    decisions = {
        2 if k in ("check", "challenge") else 1: shared or rating.unpack(f, "encounter." + k, cfg)
        for k in selected
    }

    def decide(x, keys, role):
        if role not in (1, 2):
            raise ValueError("Need a view of the puck")
        if role not in decisions:
            return 0, 0.0
        moves = keys[None]
        if human is not None:
            moves = playpath.extend(human, x[None], moves, np.array([role]))
        key, merit = decisions[role](x[None], moves)
        return int(key.item()), float(merit.item())

    return decide


def read(f, cfg):
    decide = choose(f, cfg["trained"], cfg["roles"])
    if not cfg["vision"]["sticks"]:
        raise ValueError("Expected the blade observer")
    models = (
        motion.read(f, cfg["response"]),
        tipcast.read(f, cfg["other"]),
        observer.read(f, cfg["vision"]),
    )
    return models, decide, encounter.Duel


def equip(a):
    if (
        run.digest(a.base) != recount.SWITCH
        or [run.digest(p) for p in (a.response, a.other, a.eye)] != MODELS
    ):
        raise ValueError("A different physical model would change the options")
    with np.load(a.base, allow_pickle=False) as f:
        output = dict(f)
    settings = json.loads(output["settings"].tobytes())
    cfg = {"roles": list(a.roles)}

    def copy_group(f, prefix):
        for k in f:
            if k.startswith(prefix + "."):
                if k in output:
                    raise ValueError("Conflicting weights")
                v = f[k]
                if not np.isfinite(v).all():
                    raise ValueError("Non-finite weights")
                output[k] = v

    with np.load(a.weights, allow_pickle=False) as f:
        cfg["trained"] = json.loads(f["meta"].tobytes())
        validate(cfg["trained"], a.roles)
        if "human" in cfg["trained"]:
            copy_group(f, "track")
        for role in ["joint"] if cfg["trained"].get("joint") else a.roles:
            copy_group(f, "encounter." + role)
    for name, source, prefix, meta in [
        ("response", a.response, "motion", "motioncfg"),
        ("other", a.other, "other", "othercfg"),
        ("vision", a.eye, "eye", "eyeinfo"),
    ]:
        with np.load(source, allow_pickle=False) as f:
            cfg[name] = json.loads(f[meta].tobytes())
            copy_group(f, prefix)
    settings["encounter"] = cfg
    output["settings"] = np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **output)
    buf.seek(0)
    actor.load(buf)
    with a.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(a.dest), *a.roles)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "weights", "response", "other", "eye", "dest"):
        p.add_argument(field, type=Path)
    p.add_argument("roles", nargs="+", choices=KINDS)
    equip(p.parse_args())
