"""Measure which recorded wrist alternatives the skater could actually start."""

from collections import defaultdict
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from . import data, deflect, run, strikepath, trajectory


def age_at(trace, cuts, row, owner, t):
    """Elapsed ticks since the clean prior touch, for a scoring label only."""
    if owner not in (1, 2) or not 0 < t < data.N:
        raise ValueError("Need the previous owner and clock")
    i = int(row) ^ int(owner == 2)
    ends = cuts[[i, i ^ 1]] + int(data.CLOCK[t])
    if (ends > cuts[[i + 1, (i ^ 1) + 1]]).any() or not trace[ends[0] - 1, 0] or trace[ends[1] - 1, 0]:
        raise ValueError("Inconsistent previous owner")
    touches = np.flatnonzero(trace[cuts[i] : ends[0], 1])
    if not len(touches):
        raise ValueError("Missing prior touch")
    age = int(data.CLOCK[t] - touches[-1])
    if not 1 <= age <= 31 or trace[ends[1] - age : ends[1], 1].any():
        raise ValueError("Prior touch expired or contested")
    return age


def connect(q, files, *, ages=None):
    """Use source identifiers to recover *past* inputs offline. Never expose them to a player."""
    previous = np.zeros_like(q["prior"])
    past = np.zeros((len(previous), 2, len(data.SELECT)), "f")
    lookup = defaultdict(list)
    for i, route in enumerate(q["route"]):
        if not (1 <= route[0] <= 40 and route[0] % 8 and route[2] == q["seat"][i] * 5):
            raise ValueError("Unexpected practice seat or game")
        if q["tick"][i] < 1:
            raise ValueError("Need a preceding request")
        lookup[tuple(route)].append(i)
    found = np.zeros(len(previous), bool)
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            row = z["coord"]
            if not np.isin(row[:, 0], [k for k in range(1, 41) if k % 8]).all():
                raise ValueError("Unexpected practice pool")
            starts = z["cuts"]
            if len(starts) != len(row) + 1:
                raise ValueError("Inconsistent starts")
            obs = z["obs"]
            controls = z["ctrl"][:, 2]
            disks = z["disk"]
            if ages is not None:
                trace = z["trace"]
                tcuts = z["tcuts"]
                if ages.shape != (len(previous),) or ages.dtype.kind != "i" or len(tcuts) != len(starts):
                    raise ValueError("Need paired tick records")
            for j, r in enumerate(row):
                for ix in lookup.get(tuple(r), ()):
                    t = int(q["tick"][ix])
                    if starts[j] + t >= starts[j + 1]:
                        continue
                    a = starts[j] + t
                    if not np.array_equal(disks[starts[j - j % 2] // 2 + t], q["disk"][ix]):
                        continue
                    if not np.array_equal(obs[a, data.SELECT], q["raw"][ix, data.SELECT]):
                        continue
                    seat = int(q["seat"][ix])
                    if not np.array_equal(controls[a], q["keys"][ix, 0, seat]) or not np.array_equal(
                        controls[a - 1, 5:8], q["prior"][ix]
                    ):
                        continue
                    last = controls[max(starts[j], a - 2), 5:8]
                    seen = obs[[a - 1, max(starts[j], a - 3)]][:, data.SELECT]
                    if found[ix] and (
                        not np.array_equal(previous[ix], last) or not np.array_equal(past[ix], seen)
                    ):
                        raise ValueError("Ambiguous preceding request")
                    if ages is not None:
                        age = age_at(trace, tcuts, j, int(q["who"][ix]), t)
                        if found[ix] and ages[ix] != age:
                            raise ValueError("Different last touches")
                        ages[ix] = age
                    previous[ix] = last
                    past[ix] = seen
                    found[ix] = True
    if not found.all():
        raise ValueError(f"Unpaired history for {int((~found).sum())} requests")
    return previous, past


def prepare(source, base, reader, folders, out):
    with np.load(base, allow_pickle=False) as b, np.load(reader, allow_pickle=False) as f:
        names = {("r" if k in {"mu", "sd"} else "reader.") + k: k for k in f if k != "info"}
        if (
            not names
            or set(names) != {k for k in b if k in {"rmu", "rsd"} or k.startswith("reader.")}
            or any(not np.array_equal(f[k], b[name]) for name, k in names.items())
        ):
            raise ValueError("Expected same possession reader")
    with np.load(source, allow_pickle=False) as f:
        q = {k: f[k] for k in ("route", "seat", "keys", "prior", "raw", "tick", "disk")}
    files = sorted(p for d in folders for p in d.glob("ice-*/link-*.npz"))
    previous, past = connect(q, files)
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            previous=previous,
            past=past,
            contact=run.digest(source),
            base=run.digest(base),
            reader=run.digest(reader),
        )
    print("Wrist histories", int((q["tick"] >= 2).sum()), "paired from", len(files), "practices")


def available(raw, pred, tick, prior, previous, order):
    roles = np.asarray(
        [strikepath.role(o[None], p[None]) for o, p in zip(raw, pred, strict=True)], dtype=object
    )
    roles[tick < 3] = None
    paths = deflect.menu(prior, raw[:, 10], order[:, 5:8])
    # Use the same compatibility check as the actor. This is the first request
    # in a hypothetical intervention. An ordinary action is always admissible.
    valid = np.asarray(
        [
            [strikepath.compatible(last, old, plan) for plan in options]
            for last, old, options in zip(previous, prior, paths, strict=True)
        ]
    )
    valid[tick < 2] = False
    valid[:, 0] = True
    return roles, valid


def opportunity(scores):
    """Count upside over both repeats only after all recommendations are fixed."""

    def key(k):
        return scores[..., deflect.FIELDS.index(k)]

    time = key("last")
    margin = time * (key("own") - key("theirs"))
    risk = np.minimum(time, 10) * key("bad")
    result = key("ended")
    allowed = np.ones(margin.shape, bool)
    for col in (0, -1):
        allowed &= (
            (margin >= margin[:, col, None] + 10 - 1e-4)
            & (risk <= risk[:, col, None] + 1e-4)
            & (result >= result[:, col, None])
        )
    return allowed[:, : deflect.N]


def snap(q, prev, idx, plays):
    """Count immediate reversals of >3 degrees each way, including the return."""
    if len(idx) != len(prev) or (idx < 0).any() or (idx >= deflect.N).any():
        raise ValueError("Unknown option")
    rows = np.arange(len(idx))
    original = q["keys"][rows, :, q["seat"].astype(int), 5:8]
    old = q["prior"]
    before = np.where((q["tick"] < 2)[:, None], old, prev)
    chosen = original.copy()
    for i in np.flatnonzero(idx):
        chosen[i] = deflect.commands(q, i)[idx[i]]
    steps = np.asarray([1, 4, 8, 11, 14, 18, 21, 24, 28, 31, 34, 38])

    def changes(requests, last):
        speed = np.diff(np.concatenate([before[:, None], old[:, None], requests], axis=1), axis=1)
        a, b = speed[:, :-1], speed[:, 1:]
        flip = ((a * b < 0) & (np.minimum(abs(a), abs(b)) > 3)).any(-1)
        return flip & (steps[None] <= last[:, None])

    last = plays[..., deflect.FIELDS.index("last")]
    return np.stack([changes(original, last[:, 0]), changes(chosen, last[rows, idx])], axis=1)


def gate(selection, roles, run_roles, valid):
    rows = np.arange(len(selection))
    if (
        selection.shape != (len(roles),)
        or valid.shape != (len(roles), deflect.N)
        or (selection < 0).any()
        or (selection >= deflect.N).any()
    ):
        raise ValueError("Unknown decision")
    return np.where(np.isin(roles, run_roles) & valid[rows, selection], selection, 0)


def details(z, ids, mask):
    actual = gate(ids, z["roles"], z["enabled"], z["valid"])
    recommended = (ids > 0) & np.isin(z["roles"], z["enabled"])
    good = z["can"]
    same = z["roles"] == z["label"]
    possible = (good & z["valid"]).any(1)
    rows = np.arange(len(mask))
    m = z["snap"][mask]
    d = dict(
        n=int(mask.sum()),
        recognized=int((mask & same).sum()),
        tooEarly=int((mask & possible & (z["tick"] < 3)).sum()),
        uncertain=int((mask & possible & (z["tick"] >= 3) & (z["confidence"] < 0.48)).sum()),
        outOfReach=int(
            (
                mask
                & possible
                & (z["tick"] >= 3)
                & (z["confidence"] >= 0.48)
                & ~np.isin(z["roles"], strikepath.ROLES)
            ).sum()
        ),
        opposite=int((mask & possible & ~same & np.isin(z["roles"], strikepath.ROLES)).sum()),
        anyAlternative=int((mask & good.any(1)).sum()),
        feasible=int((mask & possible).sum()),
        eligible=int((mask & possible & same).sum()),
        raw=int((mask & (ids > 0)).sum()),
        requested=int((mask & recommended).sum()),
        used=int((mask & (actual > 0)).sum()),
        delivered=int((mask & good[rows, actual]).sum()),
        snaps=m.sum((0, 2)).tolist(),
        onReturn=m[:, :, 3:].sum((0, 2)).tolist(),
    )
    if z["enabled"]:
        d["result"] = trajectory.results(z["y"][mask], actual[mask])
    return d


@torch.inference_mode()
def report(a):
    q, y, source = trajectory.gather(a.source, a.folder, a.preview)
    with np.load(a.source, allow_pickle=False) as f, np.load(a.history, allow_pickle=False) as f2:
        if f2["contact"].item() != source["source"]:
            raise ValueError("History mismatch")
        previous = f2["previous"][q["indices"]]
        belief = f["pred"][q["indices"]]
        base = f2["base"].item()
    raw, old = q["raw"], q["prior"]
    req = q["keys"][np.arange(len(y)), 0, q["seat"].astype(int)]
    roles, valid = available(raw, belief, q["tick"], old, previous, req)
    ids = np.zeros(len(y), "i")
    enabled = []
    if a.player:
        with np.load(a.player, allow_pickle=False) as f:
            cfg = json.loads(f["settings"].tobytes())["travel"]
            if cfg["practice"]["source"] != source["source"]:
                raise ValueError("Training pool mismatch")
            if cfg["version"] != trajectory.VERSION:
                raise ValueError("The contested study already checks availability during training")
            enabled, propose, _ = strikepath.read(f, cfg)
        # Query the actual policy including its normalization and uncertainty.
        for i in range(len(y)):
            ids[i] = propose(raw[i : i + 1], old[i : i + 1], req[i : i + 1])[0]
    allowed = gate(ids, roles, enabled, valid)
    # Only now read who had the puck and the outcomes.
    label = np.asarray(["", "carrier", "defender"])[q["who"].astype(int)]
    z = dict(
        roles=roles,
        tick=q["tick"],
        confidence=belief[:, 1:3].max(-1),
        enabled=enabled,
        valid=valid,
        label=label,
        can=opportunity(y),
        y=y,
        snap=snap(q, previous, allowed, y),
    )
    result = dict(
        approaches=source,
        base=base,
        enabled=list(enabled),
        player=run.digest(a.player) if a.player else None,
        groups={},
    )
    groups = q["route"][:, 0] % 7 == 0
    for name, group in (("fit", ~groups), ("check", groups)):
        if not group.any():
            continue
        result["groups"][name] = {}
        for side in strikepath.ROLES:
            mask = group & (label == side)
            summary = details(z, ids, mask)
            result["groups"][name][side] = summary
            print(name, side, {k: v for k, v in summary.items() if k != "result"})
            if "result" in summary:
                d = summary["result"]
                print(
                    "differences",
                    *[
                        round(d["after"][k] - d["before"][k], 3)
                        for k in ("own", "margin", "speedOwn", "bad", "gf", "ga")
                    ],
                )
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="task", required=True)
    h = commands.add_parser("prepare")
    for name in ("source", "base", "reader", "out"):
        h.add_argument(name, type=Path)
    h.add_argument("folders", type=Path, nargs="+")
    r = commands.add_parser("report")
    for name in ("source", "folder", "history", "out"):
        r.add_argument(name, type=Path)
    r.add_argument("--player", type=Path)
    r.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.task == "prepare":
        prepare(a.source, a.base, a.reader, a.folders, a.out)
    else:
        report(a)
