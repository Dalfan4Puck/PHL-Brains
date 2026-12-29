"""How few of the 49 signals does the ranker need? A brain has 32 inputs, so a short list is worth having.

    python -m research.readiness.small            pick, fit, compare and print (about two minutes)
    python -m research.readiness.small --check    the same, compared with small.json

The list is picked one signal at a time on G059-84 only, with whole games held out.
The other games are read once, at the end.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from phl_brains.challenge.archive import DEFAULT
from .observations import extract
from .rank import ap, count, fit, logit, read, top

NAMES = {
    3: "blade angle against the puck",
    4: "distance to the puck",
    10: "stick on the side away from the net",
    18: "puck speed against the skater",
    21: "blade speed forward",
    24: "blade speed across",
    28: "speed toward the net",
    47: "loading angle in 160 ms, away from square",
}
MOST, FOLDS, DRAWS = 8, 5, 1000


def held_out(x, y, games, columns):
    """Average precision on the fitting games when no game is scored by a model that saw it."""
    score, part = np.zeros(len(x)), games.astype(int) % FOLDS
    for k in range(FOLDS):
        seen = part != k
        score[~seen] = logit(x[~seen][:, columns], *fit(x[seen][:, columns], y[seen]))
    return ap(score, y > 0)


def pick(x, y, games):
    chosen, steps = [], []
    while len(chosen) < MOST:
        value, column = max((held_out(x, y, games, chosen + [j]), j) for j in range(x.shape[1]) if j not in chosen)
        chosen.append(column)
        steps.append(round(value, 4))
    return chosen, steps


def summary(score, d):
    """The first tenth of the wide window, and as many decisions as Pulse makes."""
    return dict(average_precision=round(ap(score, d[:, 2] > 0), 4), top_tenth=count(d, top(score, len(d) // 10)),
                as_many_as_pulse=count(d, top(score, int(d[:, 1].sum()))))


def gains(scores, d, against="gap"):
    """Releases found in the first tenth, difference to one ranking. Whole games are drawn again."""
    games = np.unique(d[:, 0])
    rows, rng = [np.flatnonzero(d[:, 0] == g) for g in games], np.random.default_rng(3)
    found = {name: [] for name in scores}
    for _ in range(DRAWS):
        drawn = [rows[j] for j in rng.integers(len(games), size=len(games))]
        index, copy = np.concatenate(drawn), np.repeat(np.arange(len(drawn)), [len(r) for r in drawn])
        for name, score in scores.items():
            best = np.argsort(-score[index], kind="stable")[: len(index) // 10]
            release = d[index[best], 2]
            found[name].append(len(np.unique(np.column_stack([copy[best], release])[release > 0], axis=0)))
    base = np.array(found.pop(against))
    return {name: np.percentile(np.array(v) - base, (2.5, 97.5)).round(0).tolist() for name, v in found.items()}


def report(d):
    games, x, y = d[:, 0], d[:, 4:], (d[:, 2] > 0).astype(float)
    learn, out = games < 85, {}
    chosen, steps = pick(x[learn], y[learn], games[learn])
    out["picked"] = [dict(column=c, signal=NAMES.get(c, ""), held_out_precision=s) for c, s in zip(chosen, steps)]
    published = read()[0]
    for name, part in (("G085-89", (games >= 85) & (games < 90)), ("G090-120", games >= 90)):
        scores = {"gap": x[part, 0], "all 49": logit(x[part], *published)}
        for k in (3, 5, 8):
            scores[f"first {k}"] = logit(x[part][:, chosen[:k]], *fit(x[learn][:, chosen[:k]], y[learn]))
        out[name] = {key: summary(score, d[part]) for key, score in scores.items()}
    out["more releases than gap, first tenth of G090-120, 95%"] = gains(scores, d[part])
    mean, scale, beta = fit(x[learn][:, chosen], y[learn])
    weights = {name: values.round(5).tolist() for name, values in zip(("mean", "scale", "beta"), (mean, scale, beta))}
    out["model"] = dict(columns=chosen, **weights)
    return out


def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = report(extract(args.folder))
    if not args.check:
        print(json.dumps(out, indent=1))
    elif out != json.loads(Path(__file__).with_name("small.json").read_bytes()):
        raise SystemExit("The numbers differ from small.json")
    else:
        print("Same signals and same counts as small.json.")


if __name__ == "__main__":
    main()
