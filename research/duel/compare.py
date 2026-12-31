"""Paired 1v1 differences. Resample whole source games including both colours and all plays."""

from collections import Counter
import argparse
from pathlib import Path
import json
import numpy as np


def pairs(a, b, full=False):
    if not a or set(a) != set(b):
        raise ValueError("Need identical, nonempty fixture sets")
    keys = sorted(a)
    for table in (a, b):
        if len({tuple(r["meta"]["players"]) for r in table.values()}) != 1:
            raise ValueError("A policy changed mid-series")
    for k in keys:
        left, right = a[k], b[k]
        if left["initial"] != right["initial"]:
            raise ValueError(f"Different initial state {k}")
        for f in ("opening", "kind", "carrier", "seconds", "index", "seed"):
            if left["meta"][f] != right["meta"][f]:
                raise ValueError(f"Unpaired {f}")
    games = [int(a[k]["meta"]["opening"].split("-")[1][1:]) for k in keys]
    if full:
        expected = set(range(59, 85)) | set(range(90, 105))
        if set(games) != expected or len(keys) != 246:
            raise ValueError("Not the full development draw")
        used = Counter((g, a[k]["meta"]["kind"]) for g, k in zip(games, keys))
        for g in expected:
            for kind in ("facing", "trailing", "close"):
                if used[g, kind] != 2:
                    raise ValueError("Wrong challenge mix")
        if len({(a[k]["meta"]["opening"], a[k]["meta"]["carrier"]) for k in keys}) != 246:
            raise ValueError("Bad orientation count")
        for key in {a[k]["meta"]["opening"] for k in keys}:
            if {a[k]["meta"]["carrier"] for k in keys if a[k]["meta"]["opening"] == key} != {0, 5}:
                raise ValueError("Missing colour")
    return keys, games


def compare(a, b, full=False):
    keys, games = pairs(a, b, full)
    n = len(keys)
    rng = np.random.default_rng(160408)
    unique = np.unique(games)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1.0 / len(unique)), size=10000)
    group = (np.array(games)[None, :] == unique[:, None]).astype(float)
    size = weights @ group.sum(1)
    report = dict(n=n, games=len(unique), interval="95% paired game bootstrap, per shift")
    for side in ("defender", "carrier"):
        fields = sorted(a[keys[0]][side])
        x, y = [np.array([[table[k][side][f] for f in fields] for k in keys]) for table in (a, b)]
        d = y - x
        lo, hi = np.percentile((weights @ (group @ d)) / size[:, None], [2.5, 97.5], axis=0)
        values = {}
        for i, field in enumerate(fields):
            values[field] = dict(
                before=int(x[:, i].sum()),
                after=int(y[:, i].sum()),
                more=int((d[:, i] > 0).sum()),
                less=int((d[:, i] < 0).sum()),
                difference=float(d[:, i].mean()),
                low=float(lo[i]),
                high=float(hi[i]),
            )
        report[side] = values
    return report


def report(left, right, full=False):
    out = {"all": compare(left, right, full)}
    for label in ("facing", "trailing", "close"):
        groups = [
            {k: v for k, v in table.items() if v["meta"]["kind"] == label} for table in (left, right)
        ]
        if groups[0]:
            out[label] = compare(*groups)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference", "candidate", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    a, b = [json.loads(q.read_bytes())["byStart"] for q in (args.reference, args.candidate)]
    summary = report(a, b, args.full)
    for side, fields in (
        ("defender", "hold direct strip urgent danger"),
        ("carrier", "skating pressureMoves escape moves pushing wall"),
    ):
        for name in fields.split():
            row = summary["all"][side][name]
            print(side, name, row["before"], row["after"], round(row["low"], 4), round(row["high"], 4))
    with args.output.open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
