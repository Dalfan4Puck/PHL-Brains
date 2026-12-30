"""Does the shooting network see the situation, or does it only know a better swing?

Needs numpy and the files of examples/release. Takes a few seconds.
Run python -m research.swing_menu.run from the repository root.
"""
from math import comb
from pathlib import Path
import json

import numpy as np

from examples.release import choose, features, load, score, weights

HERE = Path(__file__).resolve().parent
ALIKE = 40                                      # swings to ask, as many as in research/line_pickup
RIDGE = 100
BANDS = (0, 12, 20, 60)                         # metres to the net


def hit(rows):
    return rows[..., 2] > 0


def worth(rows):
    """On target counts 1, and fast on target 2.5 more. The network's own value weighs them much the same."""
    return hit(rows) * (1 + 2.5 * (rows[..., 5] >= 32))


def squares(x):
    return np.concatenate([x, x ** 2, np.ones((len(x), 1))], 1)


def flat(x, dev):
    """The inputs of all training swings and of all swings to judge, on the scale of the training starts."""
    x = (x - x[~dev].mean((0, 1))) / (x[~dev].std((0, 1)) + 1e-6)
    return x[~dev].reshape(-1, x.shape[-1]), x[dev].reshape(-1, x.shape[-1])


def formula(known, asked, y):
    a = squares(known)
    return squares(asked) @ np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ y)


def choices(data, dev):
    """One swing per start from five ways to choose. Only the last four learn, and only from the training starts.

    Options 1 to 23 are drawn anew for every start, so the same number is not the same swing. The rival that knows good swings
    but cannot see the situation gets the 46 swing inputs minus those of option 0: puck, blade and net cancel out."""
    obs, arms, out = data["obs"], data["arms"], data["outcomes"]
    x, y = features(obs, arms).astype(float), worth(out[~dev]).ravel()
    shut = formula(*flat(x[..., 23:] - x[:, :1, 23:], dev), y)
    known, asked = flat(x, dev)
    line = formula(known, asked, y)
    near = np.empty(len(asked))
    for i, row in enumerate(asked):
        near[i] = y[np.argpartition(((known - row) ** 2).sum(1), ALIKE)[:ALIKE]].mean()
    menu = dev.sum(), arms.shape[1]
    return {"Standard swing": np.zeros(dev.sum(), int), "Simple formula, eyes shut": shut.reshape(menu).argmax(1),
            "Simple formula": line.reshape(menu).argmax(1),
            f"The {ALIKE} most similar swings": near.reshape(menu).argmax(1),
            "Network": choose(obs[dev], arms[dev], weights())}


def flips(better, worse):
    """Two-sided chance of a split at least this uneven if both ways were equally good."""
    n = better + worse
    return min(1, 2 * sum(comb(n, k) for k in range(min(better, worse) + 1)) / 2 ** n)


def main():
    data = load()
    dev = data["split"][:, 1] == 1
    out, far, i = data["outcomes"][dev], data["obs"][dev][:, 32], np.arange(dev.sum())
    picked = choices(data, dev)
    on = {name: hit(out)[i, arm] for name, arm in picked.items()}
    rows = []
    for name, arm in picked.items():
        better, worse = (int((on[a] & ~on[b]).sum()) for a, b in (("Network", name), (name, "Network")))
        rows.append(dict(name=name, **score(out, arm), network_better=better, network_worse=worse,
                         p=flips(better, worse)))
    drawn = dict(on=hit(out).mean(1).sum(), fast_on=(worth(out) > 1).mean(1).sum())
    report = dict(starts=int(dev.sum()), any_swing=drawn,
                  rows=rows, distance=[dict(metres=[a, b], starts=int(m.sum()), any_swing=hit(out)[m].mean(1).sum(),
                                            network=int(on["Network"][m].sum()))
                                       for a, b in zip(BANDS, BANDS[1:]) for m in [(far >= a) & (far < b)]])
    report = json.loads(json.dumps(report, default=float), parse_float=lambda v: float(f"{float(v):.4g}"))
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"{report['starts']} starts. A swing drawn at random: {report['any_swing']}")
    for row in rows:
        print("{name:<30} on target {on:>3}, fast {fast_on:>2}, placed {placed:>2}. Network better {network_better}, "
              "worse {network_worse}, p {p:.2g}".format(**row))
    for row in report["distance"]:
        print(row)


if __name__ == "__main__":
    main()
