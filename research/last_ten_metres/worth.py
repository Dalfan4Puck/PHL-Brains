"""What tells a goal from a save? A small rule foresees the shots of games that it never saw, first from the distance alone, then
with the goalie's distance from the line between the puck and the net, the speed of the shot and where it goes."""
import numpy as np

PARTS, PULL = 10, 1.                    # games in ten parts, a light pull of the weights to zero


def fit(x, y):
    a = np.c_[np.ones(len(x)), x]
    w, pull = np.zeros(a.shape[1]), np.diag(np.r_[0, np.full(x.shape[1], PULL)])
    for _ in range(25):
        p = 1 / (1 + np.exp(-a @ w))
        w = w - np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a + pull + 1e-9 * np.eye(len(w)), a.T @ (p - y) + pull @ w)
    return w


def foreseen(x, y, unit):
    """The chance of every shot, from a rule that never saw its game."""
    names, game = np.unique(unit, return_inverse=True)
    part = np.random.default_rng(0).permutation(len(names))[game] % min(PARTS, len(names))
    x, p = (x - x.mean(0)) / x.std(0), np.zeros(len(y))
    for k in range(part.max() + 1):
        w = fit(x[part != k], y[part != k])
        p[part == k] = 1 / (1 + np.exp(-(w[0] + x[part == k] @ w[1:])))
    return p


def pairs(p, y):
    """How often a goal gets a higher chance than a save. Half of the time is guessing."""
    goal, save = p[y > 0], p[y == 0]
    return float(((goal[:, None] > save).mean() + (goal[:, None] >= save).mean()) / 2)


def worth(s):
    """Shots on target from inside ten metres with the goalie in front of his line."""
    ok = (s["on"] > 0) & (s["goalie_out"] > 0) & (s["goalie_out"] < 5)
    s = {k: v[ok] for k, v in s.items()}
    off, gap, high = np.abs(s["goalie_line"]), s["gap"], np.clip(s["height"], -1, 2)
    steps = {"distance and angle": [s["metres"], s["angle"]], "and the goalie off his line": [off, np.minimum(off, 1.5) ** 2],
             "and the speed of the shot": [s["shot_speed"]], "and where it goes": [gap, np.minimum(gap, 1.5) ** 2, high, gap * high]}
    columns, out = [], dict(shots=len(off), goals=int(s["goal"].sum()), pairs={}, thirds={})
    for name, more in steps.items():
        columns += more
        p = foreseen(np.stack(columns, 1), s["goal"], s["unit"])
        third = np.digitize(p, np.quantile(p, (1 / 3, 2 / 3)))
        out["pairs"][name] = round(pairs(p, s["goal"]), 3)
        out["thirds"][name] = [[round(float(p[third == i].mean()), 3), round(float(s["goal"][third == i].mean()), 3)] for i in range(3)]
    return out
