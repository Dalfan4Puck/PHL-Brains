"""How many shifts does it take to see a change? Needs numpy and packs 1-12.

Takes a few minutes on four cores. Run python -m research.sample_size.run
from the repository root. phl_brains/evidence.py uses these numbers and
tests/test_evidence.py checks that they agree.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, product
from pathlib import Path
import json

import numpy as np

from phl_brains.challenge.archive import DEFAULT, blocks
from phl_brains.ctu import hockey, reference
from phl_brains.ctu.tracking import track
from phl_brains.evidence import goal_chance

HERE = Path(__file__).resolve().parent
ROLES = [1, 1, 2, 2, 3] * 2
SHIFT = 900
MEASURES = {"On-frame paths": "targets", "Hard shot attempts": "attempts", "Completed passes": "passes",
            "Retained handles": "kept", "Control time (frames)": "possession"}


def scored(puck):
    """Which end the puck was entering when the shift stopped. The replays have no goal event."""
    x, y, z, vx, _, vz = (v / 1000 for v in puck)
    way = 1 if z > 0 else -1
    pace, deep = vz * way, abs(z)
    left = max(0, min(1 / 30, (40.26 - deep) / max(pace, .01)))
    inside = abs(x + vx * left) < 1.85 and y < 1.75
    return way if inside and 39 < deep < 42 and deep + max(0, pace) / 15 >= 39.9 else 0


def study(pack):
    """Shift endings, plus separate 30-second windows of full-strength play."""
    out = []
    for name, stream in groupby(blocks(pack, DEFAULT), key=lambda b: b.game):
        ends, ticks = {}, 0

        def watch(stream=stream, ends=ends):
            nonlocal ticks
            for b in stream:
                ends[b.shift] = b.packed[-1][0]
                ticks += len(b.packed)
                yield b

        windows = []
        for part in reference.intervals(watch()):
            for a in range(0, len(part) - SHIFT + 1, SHIFT):
                puck = np.asarray([f[0] for f in part[a:a + SHIFT]], "f") / 1000
                body = np.asarray([f[1:] for f in part[a:a + SHIFT]], "f") / 1000
                seen = track(puck, body, ROLES)
                windows.append([dict(hockey.totals(seen, side)) for side in (0, 1)])
        out.append(dict(id=name, ticks=ticks, goals=[scored(p) for p in ends.values()], windows=windows))
    return out


def link(a, b, rng):
    """Correlation across games with a 95% interval from resampling games."""
    draws = rng.integers(0, len(a), (4000, len(a)))
    span = np.quantile([np.corrcoef(a[i], b[i])[0, 1] for i in draws], [.025, .975])
    return [round(float(v), 2) for v in (np.corrcoef(a, b)[0, 1], *span)]


def false_alarms(windows, rng, starts, limit, trials=4000):
    """How often does at least one of six measures look better when nothing changed?"""
    rows = np.array([[a["targets"] - b["targets"], a["kept"] - b["kept"], a["passes"] - b["passes"],
                      a["unresolved"], a["possession"], b["possession"]] for a, b in windows], float)

    def entry():
        pick = rows[rng.integers(0, len(rows), (trials, starts, 2))]
        flip = rng.random((trials, starts, 2)) < .5
        pick[flip] = np.column_stack([-pick[flip][:, :3], pick[flip][:, 3], pick[flip][:, 5], pick[flip][:, 4]])
        total = pick.sum(2)
        goals = np.where(rng.random((trials, starts, 2)) < goal_chance(),
                         np.where(rng.random((trials, starts, 2)) < .5, 1, -1), 0).sum(2)
        held = total[..., 4] + total[..., 5]
        share = np.round(1000 * np.where(held > 0, total[..., 4] / np.maximum(held, 1), .5))
        return np.stack([goals, *np.moveaxis(total[..., :3], -1, 0), share, -np.round(total[..., 3] / 1.8)], -1)

    change = entry() - entry()
    signs = np.array(list(product((1, -1), repeat=starts))) if starts <= 6 else rng.choice((-1, 1), (1999, starts))
    seen = change.sum(1)
    chance = np.mean([np.abs(np.einsum("s,tsk->tk", s, change)) >= np.abs(seen) - 1e-9 for s in signs], axis=0)
    return round(float(((chance <= limit) & (seen > 0)).any(1).mean()), 3)


def main():
    with ProcessPoolExecutor() as pool:
        games = [g for part in pool.map(study, range(1, 13)) for g in part]
    rng = np.random.default_rng(1)
    windows = [w for g in games for w in g["windows"]]
    goals = sum(bool(v) for g in games for v in g["goals"])
    minutes = sum(g["ticks"] for g in games) / 1800
    margin = np.array([sum(g["goals"]) for g in games], float)
    full = {g["id"]: g["teams"] for g in reference.saved()["games"]}
    report = dict(games=len(games), windows=len(windows), goals=goals, minutes=round(minutes, 1),
                  goals_per_minute=round(goals / minutes, 4), measures={})
    for title, key in MEASURES.items():
        gap = np.array([w[0][key] - w[1][key] for w in windows], float)
        per_game = np.array([sum(w[0][key] - w[1][key] for w in g["windows"]) for g in games], float)
        whole = np.array([full[g["id"]][0][key] - full[g["id"]][1][key] for g in games], float)
        length = np.array([full[g["id"]][0]["frames"] / SHIFT for g in games])
        report["measures"][title] = dict(
            team_mean=round(float(np.mean([w[s][key] for w in windows for s in (0, 1)])), 4),
            window_variance=round(float(gap.var(ddof=1)), 3),
            game_variance_per_window=round(float((whole ** 2 / length).mean()), 3),
            link_to_goals_whole_game=link(margin, whole, rng),
            link_to_goals_without_the_last_seconds=link(margin, per_game, rng))
    loose = [np.array([w[0]["unresolved"] / SHIFT for w in g["windows"]]) for g in games]
    every = np.concatenate(loose)
    report["loose_time"] = [round(float(v), 6) for v in (
        every.mean(), every.var(ddof=1),
        np.mean([(v.sum() - len(v) * every.mean()) ** 2 / len(v) for v in loose]))]
    report["best_of_six_false_alarms"] = dict(
        promising_12_shifts=false_alarms(windows, rng, 6, .2),
        supported_36_shifts=false_alarms(windows, rng, 18, .05, 1000))
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
