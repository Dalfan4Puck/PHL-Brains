"""Which of the 24 swings really score, and what a small correction makes of it. Needs numpy.

    python -m research.swing_menu.goals --fetch

Codex played all swings of the 105 check starts again and followed the puck into the net. This downloads that table (0.2 MB)
to local/swing-banks and writes goals.json. The choosers are those of run.py. None of them has seen a goal.
"""
from argparse import ArgumentParser
from pathlib import Path
import io
import json

import numpy as np

from examples.drive.duels import verified
from examples.release import load, predict, weights
from research.swing_menu import run

URL = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-swing-banks-v1/"
NAME = "fixed24-check.npz"
ASSETS = {NAME: (222463, "fe64ebca5a5a0fd5eb921e3541b0db480bb9f400cb155e84b357e3cdfbb19df3")}
HARD, RIDGE = 32, 100
TOUCH = (0, 2, 4, 6, 9, 99)                    # hundredths of a second from the strongest push to the last touch


def table(folder, fetch=False):
    with np.load(io.BytesIO(verified(folder, NAME, fetch, assets=ASSETS, base=URL)), allow_pickle=False) as f:
        return dict(f)


def signals(data, dev):
    """What the network says about each swing: 15 numbers, their squares and products, and a one."""
    nets = weights()
    seen, new = (predict(data["obs"][k], data["arms"][k], nets).mean(0) for k in (~dev, dev))
    z = (new - seen.mean((0, 1))) / (seen.std((0, 1)) + 1e-6)
    a, b = np.triu_indices(z.shape[-1])
    return np.concatenate([z, z[..., a] * z[..., b], np.ones(z.shape[:2] + (1,))], -1)


def fit(x, y):
    x, y = x.reshape(-1, x.shape[-1]), y.ravel()
    return np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y)


def unseen(x, y, starts=None, seed=0):
    """The best swing of each start, by a correction that learned from other starts only."""
    rng, n = np.random.default_rng(seed), len(x)
    out = np.zeros(n, int)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        if starts:
            others = rng.choice(others, starts, replace=False)
        out[i] = (x[i] @ fit(x[others], y[others])).argmax()
    return out


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--folder", type=Path, default=Path("local/swing-banks"))
    ask.add_argument("--fetch", action="store_true")
    args = ask.parse_args()
    data, real = load(), table(args.folder, args.fetch)
    dev = data["split"][:, 1] == 1
    if not np.array_equal(real["row"], np.flatnonzero(dev)) or not np.array_equal(real["early"][..., :5], data["outcomes"][dev][..., :5]):
        raise ValueError("The table belongs to other swings")
    goal, early = real["goal"][..., 0] > 0, run.hit(data["outcomes"][dev])
    speed, stay, i = real["release"][..., 5], real["extra"], np.arange(dev.sum())
    x = signals(data, dev)
    picked = run.choices(data, dev)
    plain = predict(data["obs"][dev], data["arms"][dev], weights()).mean(0)[..., 2].argmax(1)     # output 2: chance on target
    picked["Network, asked only for its chance on target"] = plain
    picked["Network and correction"] = unseen(x, goal.astype(float))
    net = goal[i, picked["Network"]]
    rows = []
    for name, arm in picked.items():
        got = goal[i, arm]
        better, worse = int((net & ~got).sum()), int((got & ~net).sum())
        rows.append(dict(name=name, early=int(early[i, arm].sum()), goals=int(got.sum()), hard=int((got & (speed[i, arm] >= HARD)).sum()),
                         network_better=better, network_worse=worse, p=run.flips(better, worse)))
    shot, arm, touch = real["release"][..., 1] > 0, picked["Network"], []
    for a, b in zip(TOUCH, TOUCH[1:]):
        k = shot & (stay >= a) & (stay < b)
        mine = k[i, arm]
        touch.append(dict(ticks=[a, b], swings=int(k.sum()), early=float(early[k].mean()), goals=float(goal[k].mean()),
                          hard=float((goal & (speed >= HARD))[k].mean()), network=int(mine.sum()),
                          network_early=int(early[i, arm][mine].sum()), network_goals=int(net[mine].sum())))
    def ahead(a, b):
        gain = goal[i, a].astype(int) - goal[i, b]
        drawn = gain[np.random.default_rng(0).integers(0, len(i), (10000, len(i)))].sum(1)
        return dict(gain=int(gain.sum()), interval=np.percentile(drawn, (2.5, 97.5)).tolist())
    best = picked["Network and correction"]
    few = {n: [int(goal[i, unseen(x, goal.astype(float), n, s)].sum()) for s in range(5)] for n in (10, 20, 40, 80)}
    mixed = [int(goal[i, unseen(x, goal[np.random.default_rng(s).permutation(len(i))].astype(float))].sum()) for s in range(5)]
    report = dict(starts=len(i), swings=int(goal.size), any_swing=float(goal.mean(1).sum()), possible=int(goal.any(1).sum()),
                  early=int(early.sum()), goals=int(goal.sum()), both=int((goal & early).sum()), rows=rows, touch=touch,
                  correction=dict(**ahead(best, picked["Network"]), over_chance_on_target=ahead(best, plain),
                                  chance_on_target=ahead(plain, picked["Network"]), few_starts=few,
                                  taught_with_the_early_look=int(goal[i, unseen(x, early.astype(float))].sum()), mixed_up=mixed))
    report = json.loads(json.dumps(report), parse_float=lambda v: float(f"{float(v):.4g}"))
    Path(__file__).with_name("goals.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
