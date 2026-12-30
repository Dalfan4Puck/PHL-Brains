"""Do our teams pass across, and where is our forward when a mate has the puck near the net? From the films and events in progress/runs.

    python -m research.pass_across.teams                             needs NumPy
"""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT, NET, HZ = Path(__file__).resolve().parents[2] / "progress" / "runs", 40.25924, 30
SERIES = {"five a side": ("lines-test", "lines-full", "cradle-full", "s5-test", "s5-dev"),
          "two and three a side": ("team-2v1-g", "team-2v2-g", "lines-rush", "cradle-lines", "team-3v2-g", "team-3v3-g", "team-4v4")}


def shifts(name):
    legs = json.loads((ROOT / f"{name}.json").read_text())["legs"]
    with gzip.open(ROOT / f"{name}.json.gz", "rt") as f:
        yield from zip(legs, (np.array(x, float) / 100 for x in json.load(f)), strict=True)


def seen(film, side):
    """The puck and all ten men as the attacker of this side sees them: x, and metres out from the goal line."""
    men = film[:, 3:].reshape(len(film), 10, 4)
    return np.stack([film[:, 0] * side, NET - film[:, 2] * side], 1), np.stack([men[..., 0] * side, NET - men[..., 1] * side, men[..., 2] * side, NET - men[..., 3] * side], -1)


def count(names):
    minutes = goals = passes = near = across = quick = shots = mates = 0
    forward = []
    for name in names:
        for leg, film in shifts(name):
            minutes += len(film) / HZ / 60
            goals += leg["goal"] != 0
            skater = np.array([r in (1, 2) for r in leg["roles"]])
            for side, ours in ((1, 0), (-1, 5)):
                team = range(ours, ours + 4)
                puck, men = seen(film, side)
                gap = np.linalg.norm(men[:, :, 2:] - puck[:, None], axis=2)
                gap[:, ~skater] = 99
                sent = [e for e in leg["events"] if e["event"] == "transfer" and e["actor"] in team]
                for e in sent:
                    t = min(round(e["tick"] * .3), len(film) - 1)
                    had = np.flatnonzero(gap[max(0, t - 70):t + 1, e["actor"]] < .75)
                    s = max(0, t - 70) + int(had[-1]) if len(had) else t
                    a, b = puck[s], puck[t]
                    angle = abs(np.degrees(np.arctan2(a[0], max(a[1], .1)) - np.arctan2(b[0], max(b[1], .1))))
                    passes, near = passes + 1, near + (a[1] < 20)
                    across += a[1] < 20 and b[1] < 20 and np.sign(a[0]) != np.sign(b[0]) and angle > 25
                for e in leg["events"]:
                    if e["event"] == "shot" and e["actor"] in team:
                        t = min(round(e["tick"] * .3), len(film) - 1)
                        shots += np.hypot(*puck[t]) < 15
                        quick += any(q["receiver"] == e["actor"] and -20 <= e["tick"] - q["tick"] < 100 for q in sent)
                if skater[ours]:
                    who = gap.argmin(1)
                    has = (gap.min(1) < .8) & (film[:, 1] < .8) & (np.hypot(*puck.T) < 15) & (who // 5 == ours // 5) & (who != ours)
                    mates += int(has.sum())
                    forward += np.hypot(*men[has][:, ours, :2].T).tolist()
    forward = np.array(forward)
    return dict(shifts=sum(1 for name in names for _ in shifts(name)), minutes=minutes, goals=int(goals), passes=passes, from_inside_20_m=int(near), across=int(across), shots_inside_15_m=int(shots),
                shots_within_a_second_of_a_pass=int(quick), mate_has_it_inside_15_m_seconds=mates / HZ, forward_then=dict(within_10_m=float((forward < 10).mean()), farther_than_20_m=float((forward >= 20).mean())))


def main():
    file = Path(__file__).with_name("results.json")
    out = {k: count(v) for k, v in SERIES.items()}
    file.write_text(json.dumps({**json.loads(file.read_text() if file.exists() else "{}"), "our_teams": out}, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
