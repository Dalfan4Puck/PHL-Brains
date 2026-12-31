"""Compare forced versions of the same six strokes on matched training approaches."""

import argparse
import json
from pathlib import Path

import numpy as np
from . import denial as d, rake, rating, relief


def load(path, options, preview):
    data, info = rating.practice(
        path,
        d.FIELDS,
        options,
        total=d.TOTAL,
        expected=(d.N + 1, len(d.FIELDS)),
        preview=preview,
        extra=("step", "side", "translated"),
        horizon=relief.HORIZON,
    )
    keep, _ = d.partitions(data["route"])
    groups = data["scores"][keep]
    valid = d.clean(groups, data["drift"][keep])
    info.update(fitting=len(valid), stable=int(valid.sum()))
    return {
        name: data[name][keep][valid] for name in ("scores", "route", "step", "side", "translated", "x")
    }, info


def match(a, b):
    _, i, j = np.intersect1d(a["route"][:, -1], b["route"][:, -1], return_indices=True)
    if not all(np.array_equal(a[key][i], b[key][j]) for key in ("route", "side", "translated")):
        raise ValueError("Different skaters or opening")
    same = (a["step"][i] == b["step"][j]) & (abs(a["x"][i] - b["x"][j]).max(1) <= 0.01)
    # Each comparison includes an ordinary play. Check agreement across both exercises too.
    both = a["scores"][i].copy()
    both[:, -1] = b["scores"][j, 0]
    repeat = d.clean(both, np.zeros(len(i)))
    return i, j, same & repeat


def totals(x):
    q = {name: x[..., k] for k, name in enumerate(d.FIELDS)}
    n = len(x)
    summary = dict(n=n)
    if n == 0:
        return summary
    for key in (
        "earlyHit",
        "direct",
        "clean",
        "deniedFull",
        "wonFull",
        "clearedFull",
        "delayedFull",
        "reversals",
        "crossed",
    ):
        summary[key] = int(q[key].sum())
    summary["sharpPerTry"] = summary["reversals"] / n
    for key in ("jerk", "bladeTravel"):
        summary[key] = float(q[key].mean(dtype=np.float64))
    for key in ("own", "them", "moving", "breakaway"):
        summary[key] = float((q["clock"] * q[key]).sum(dtype=np.float64)) * 0.01
    summary["margin"] = summary["own"] - summary["them"]
    summary["for"] = int((q["goal"] > 0).sum())
    summary["against"] = int((q["goal"] < 0).sum())
    return summary


def measures(x):
    all_hits = x[:, 1:-1, :].reshape(-1, len(d.FIELDS))
    result = {name: totals(x[:, i]) for i, name in enumerate(rake.ACTIONS)}
    result["attempted"] = totals(all_hits)
    result["repeat"] = totals(x[:, -1])
    return result


def compare(left, right, preview):
    a, x = load(left, d.ACTIONS, preview)
    b, y = load(right, rake.SMOOTH, preview)
    if x["models"] != y["models"] or x["seed"] != y["seed"]:
        raise ValueError("Different players or fixtures")
    i, j, strict = match(a, b)
    if not len(i):
        raise ValueError("No matched practice")
    natural = a["translated"][i] == 0
    output = {"follow": x, "smooth": y, "groups": {}}
    for name, mask in (
        ("common", np.ones(len(i), bool)),
        ("strict", strict),
        ("natural", strict & natural),
    ):
        result = dict(
            n=int(mask.sum()),
            follow=measures(a["scores"][i[mask]]),
            smooth=measures(b["scores"][j[mask]]),
        )
        output["groups"][name] = result
        for label in ("follow", "smooth"):
            r = result[label]["attempted"]
            if r["n"]:
                print(
                    name,
                    label,
                    r["n"],
                    *(
                        round(r[key], 4)
                        for key in (
                            "sharpPerTry",
                            "jerk",
                            "bladeTravel",
                            "deniedFull",
                            "wonFull",
                            "clearedFull",
                            "clean",
                            "margin",
                            "against",
                        )
                    ),
                    flush=True,
                )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("follow", "smooth", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    result = compare(a.follow, a.smooth, a.preview)
    with a.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
