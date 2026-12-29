"""Rebuild the release ranker and compare it with a distance check at equal flag counts."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from phl_brains.challenge.archive import DEFAULT
from .observations import extract
from .rank import ap, count, fit, logit, read, threshold, top


def train(d):
    g = d[:, 0]
    train = g < 85
    tune = (g >= 85) & (g < 90)
    model = fit(d[train, 4:], (d[train, 2] > 0).astype(float))
    cutoff = threshold(logit(d[tune, 4:], *model), int(d[tune, 1].sum()))
    return model, float(cutoff)


def table(d, model, cutoff):
    pulse = d[:, 1] > 0.5
    n = int(pulse.sum())
    half = d[:, 4:]
    motion = logit(half, *model)
    measures = {"gap": half[:, 0], "angle": -half[:, 2], "motion": motion}
    out = {"pulse": count(d, pulse), "wide": count(d, np.ones(len(d), bool)), "added": count(d, ~pulse)}
    for name, predictor in measures.items():
        row = count(d, top(predictor, n))
        row["average_precision"] = round(ap(predictor, d[:, 2] > 0), 6)
        row["top_tenth"] = count(d, top(predictor, len(d) // 10))
        out[name] = row
    out["fixed"] = count(d, motion > cutoff)
    return out


def report(d, model, cutoff):
    g = d[:, 0]
    return {
        name: table(d[select], model, cutoff)
        for name, select in (("fit", g < 85), ("threshold", (g >= 85) & (g < 90)), ("comparison", g >= 90))
    }


def verify(d):
    a, t = train(d)
    b, u = read()
    for old, new in zip(a, b):
        np.testing.assert_allclose(old, new, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(t, u, atol=1e-7, rtol=1e-7)
    result = report(d, a, t)
    if result != report(d, b, u) or result != json.loads(
        Path(__file__).with_name("results.json").read_bytes()
    ):
        raise ValueError("Scores differ from the published comparison")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    d = extract(args.folder)
    if args.check:
        verify(d)
        print(f"Reproduced the fitted model and all counts on {len(d):,} decisions.")
    else:
        print(json.dumps(report(d, *train(d)), indent=2))


if __name__ == "__main__":
    main()
