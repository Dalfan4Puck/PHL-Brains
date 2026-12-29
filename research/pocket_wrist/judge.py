"""What does Touch's own contact model think of the pocket wrist, on moments that Codex recorded in the game? NumPy only.

    python -m research.pocket_wrist.judge

Every fourth decision of G089 in examples/craft/pairs.npz, a game that the pocket wrist did not learn from. For each one we ask
the contact model what happens if the stick stays where it is, goes where the old hands, Reach, Touch or the pocket wrist want
it. The model was trained on the real game, and Touch picks its moves with it. So it leans toward Touch, and it sees only the
next 30 or 40 milliseconds. "Points" are what Touch gives a move before it picks the best one.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from examples.craft import contact, pairs
from research.approach import make_feet
from research.pocket_wrist import make_pocket, rink
from research.pocket_wrist.touch import MODE, Touch, limited


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--weights", type=Path, help="Another network, such as local/pocket/weights.json")
    ask.add_argument("--out", type=Path, default=Path("local/pocket/judge.json"))
    args = ask.parse_args()
    network = json.loads(args.weights.read_text(encoding="utf-8")) if args.weights else None
    d, touch, reach = pairs.data(), Touch(), Touch()
    pick = np.flatnonzero(d["game"] == 89)
    n = len(pick) * 32
    seen, move = d["obs"][pick].reshape(n, 24, 41), d["move"][pick].reshape(n, 24, 8).astype(float)
    last, before, start = d["arm"][pick].reshape(n, 3).astype(float), np.repeat(d["pre"][pick], 32, 0).astype(float), np.repeat(pick, 32)
    brains = {"old hands": rink.Brains(make_feet.named("none", "alone"), n), "pocket": rink.Brains(make_pocket.build("alone", "none", network), n)}
    memory, plain, was, rows = touch.fresh(n), touch.fresh(n), np.zeros(n, bool), []
    for b in brains.values():
        b.memory[0], b.memory[2] = np.arctan2(*before.T), 72
    for k in range(24):
        v = {f: seen[:, k, i].astype(float) for i, f in enumerate(rink.SEEN)}
        on = (v["stick.gap"] < make_pocket.CLOSE) & (v["puck.height"] < make_pocket.LOW)
        base = np.zeros((n, 8))
        base[:, 5:] = last
        brains["pocket"].memory[[3, 4, 6]] = last.T
        want = {"stays": last.copy(), **{name: b.step(v, base)[:, 5:] for name, b in brains.items()}}
        memory[on & ~was] = plain[on & ~was] = 0
        was, i = on, np.flatnonzero(on)
        plain[:, 2] = 1                                         # never looks for a contact: that is Reach
        for name, wrist, m in ("Reach", reach, plain), ("Touch", touch, memory):
            want[name] = last.copy()
            want[name][i], m[i] = wrist.step(seen[i, k], before[i], last[i], move[i, k, :5], m[i])
        if k % 4 == 1:
            says = {}
            for name, w in want.items():
                w = limited(last, w)
                x = contact.inputs(seen[i, k], before[i], last[i], np.concatenate([move[i, k, :5], w[i]], 1).astype("f4"))
                p = contact.model(touch.contact, x)
                points = [contact.choose(p[:, [j]], w[q], last[q], w[[q]], 0, 0, MODE)[2][0] for j, q in enumerate(i)]
                says[name] = np.column_stack([points, 100 * p[:, :, [0, 4]].mean(0)])
            rows.append((start[i], says))
        last, before = move[:, k, 5:], seen[:, k, 13:15].astype(float)
    who = np.concatenate([r[0] for r in rows])
    names, rng = np.unique(who), np.random.default_rng(2)
    parts = [np.flatnonzero(who == s) for s in names]
    draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(1000)]
    out = dict(decisions=len(who), starts=len(names))
    for j, label in enumerate(("points that Touch gives", "touches the puck, %", "puck near the blade, %")):
        value = {name: np.concatenate([r[1][name][:, j] for r in rows]) for name in rows[0][1]}
        out[label] = {"stays": round(float(value["stays"].mean()), 3)}
        for name in ("old hands", "Reach", "Touch", "pocket"):
            v = value[name] - value["stays"]
            out[label][name + " - stays"] = [round(float(q), 3) for q in (v.mean(), *np.percentile([v[d].mean() for d in draws], (2.5, 97.5)))]
        part = (value["pocket"] - value["Reach"]).mean() / (value["Touch"] - value["Reach"]).mean()
        out[label]["share of the way from Reach to Touch"] = round(float(part), 2)
    print(json.dumps(out, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
