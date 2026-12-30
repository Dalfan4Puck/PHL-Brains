"""Our brain with a planner at the puck: CODEX's Read (research/response) plays the one man of ours who has the puck or nearly gets it, our brain plays all the others.

In DUET-2, 50 new starts in the real game, this team had 28 shots to 15 and the puck for 18.5 to 4.1 s a minute. The same brain with the shooter beside it had 9 to 13 and
9.3 to 6.2. In the loop (apprentice.py --hands read) he plays in the practice shifts and in the exam. What he really did with the stick in our seats is the word to learn there.
For the feet it is the teacher's, because he begins at what our brain would have done and mostly keeps its keys. So a better brain gives him better proposals. Nobody else takes a seat of ours then, not the teacher (helper.py) and not the shooter in the file.

    weights    his nine files from three releases, 11 MB, each one checked by its SHA-256. CODEX has them in local/response already
    factory    for play(): a fresh team for each shift, with any brain file, by CODEX's training_factory (research/response/PRACTICE.md)
    marks      his orders in gave (T, 2, 4), as READ and AIMS of swing.py. There learned() makes the stick a word
    told       for the tables: how often he had one of our men, what came of it, and how near our brain alone would have been to his orders

python -m research.brain.planner fetches and checks the weights. With a brain file behind it, it also measures a decision on this computer.
"""

import sys
import time
from copy import copy
from pathlib import Path

import numpy as np

from .swing import AIMS, READ, sent

BASE, FOLDER = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/", Path("local/response")
FILES = {
    "response-2": {"movement1.npz": (493796, "42019f19f186661ffba91be54c18a226928cd67b14b196a4a9cf8f2fd5a329df"),
                   "grip1.npz": (1055940, "7136036f1d4fbedb9141e0b5babd7304dff13764f3eaea4793b010326ac61f78"),
                   "desired1.npz": (311694, "c4d7903cb4f64b7cca2032eb9e48dc7a6eb4af30591cfc49801f7f8b92b41207"),
                   "pupil-b-brain.npz": (3397922, "74ba4275d2f20f182eef5a447e64297e83aabb84bdcfe8ccca6bc20d01d16cb0"),
                   "grip2.npz": (1549524, "1c2f171b9138097ff42cc81a5658504c3383f3c5a0fa1895b59e3cc30636b8fe")},
    "joint-1": {"turn0.npz": (861468, "388e7b2c13f53992b485036672e567e5f2c6b5a20087d1bef46534e539dbc4d7")},
    "read-1": {"unwind1.npz": (2278244, "533f48cd312091621296d78c0f13198c47453c68f534f89fce4a7ce9d1a9bff6"),
               "point1.npz": (1370804, "44c2100f2140903e0a866e28f78c1da4c618f8bc8374eace3806ef8cdefd2405"),
               "template1.npz": (42082, "46cd0829cadb9d60c7ffcb94429dc87fd68e6945acbac16e40143b29e926b190")}}


def weights(folder=FOLDER, fetch=True):
    """The folder with his nine files. What is missing is fetched, a file with another SHA-256 is an error."""
    from examples.drive.duels import verified
    from research.response import verify
    for tag, files in FILES.items():
        for name in files:
            verified(folder, name, fetch, assets=files, base=f"{BASE}{tag}/")
    return verify(folder, release=True)


def factory(path=None, folder=FOLDER, seed=0, **options):
    """options: those of player.Player, the style and how it draws its orders. CODEX's factory has the ones of the night."""
    from research.response.team import training_factory
    from .player import Player
    brain = copy(Player(path).brain)
    brain.shooter = None                        # at the puck the planner has the stick
    make = training_factory(weights(folder), brain)

    def team():
        line = make(seed)
        for name, value in options.items():
            getattr(line.actor, name)           # an unknown name is an error
            setattr(line.actor, name, value)
        return line
    return team


def marks(agents, gave):
    """gave (T, 2, 4) with his orders in it. agents: who played red and blue."""
    gave = gave.copy()
    for side, agent in enumerate(agents):
        seat = np.asarray(getattr(agent, "sent", ()), int)[:len(gave)]
        t = np.flatnonzero(seat >= 0)
        gave[t, side, seat[t]] = np.where(np.asarray(agent.swings[:len(gave)])[t], AIMS, READ) if len(t) else READ
    return gave


def told(agents, s):
    """One row of numbers for the sides that he played. s: the sheet of the shift with its gave. base is what our brain alone would have ordered."""
    n, events = dict(decisions=0, his=0, began=0, shots=0, targets=0, passes=0, keys=0, stick=[], said=0, feet=0), sent(s)
    for side, agent in enumerate(agents):
        if not hasattr(agent, "sent"):
            continue
        t, j = np.nonzero(s["gave"][:, side] >= READ)
        alone, his = np.asarray(agent.base)[t, j], s["played"][t, side, j]
        n["decisions"], n["his"], n["began"] = n["decisions"] + len(s["gave"]), n["his"] + len(t), n["began"] + len(agent.begins)
        n["keys"] += int((alone[:, :5] == his[:, :5]).all(1).sum())
        n["stick"] += np.abs(alone[:, 5:] - his[:, 5:]).max(1).tolist() if len(t) else []
        word = np.asarray(s["mask"])[t, side, j] > 0        # the teacher's word for the feet, which is the lesson in these rows
        n["said"], n["feet"] = n["said"] + int(word.sum()), n["feet"] + int((alone[:, :5] == s["controls"][t, side, j, :5]).all(1)[word].sum())
        for e in events:
            if e["slot"] // 5 == side and e["slot"] % 5 < 4 and s["gave"][max(0, e["left"] - 1), side, e["slot"] % 5] >= READ:
                n["shots"], n["passes"] = n["shots"] + (e["kind"] == "shot"), n["passes"] + (e["kind"] == "pass")
                n["targets"] += e["kind"] == "shot" and bool(e.get("target"))
    return {**n, "stick": round(float(np.sum(n["stick"])), 1)}


def near(rows):
    """How near our brain alone would have been to his orders."""
    his, keys, stick = (sum(r[k] for r in rows) for k in ("his", "keys", "stick"))
    return f"{keys / max(1, his):.0%} and {stick / max(1, his):.0f} degrees"


def feet(rows):
    """How often our brain's keys were the teacher's there."""
    return f"{sum(r.get('feet', 0) for r in rows) / max(1, sum(r.get('said', 0) for r in rows)):.0%}"


def line(rows):
    """What told() gave for many shifts, as one sentence."""
    n = {k: sum(r[k] for r in rows) for k in ("decisions", "his", "began", "shots", "targets", "passes")}
    return (f"Read had one of our men in {n['his'] / max(1, n['decisions']):.0%} of {n['decisions']:,} decisions and began {n['began']} shots. From his stick came {n['shots']} shots, {n['targets']} on target, "
            f"and {n['passes']} passes. Where he played, our brain alone would have held the same keys, with its stick so far away from his: {near(rows)}. "
            f"The keys of the teacher, from whom it learns the feet there: {feet(rows)}")


def main():
    folder = weights()
    print(f"Read's nine files are in {folder} and right")
    if len(sys.argv) > 1:
        import torch
        torch.set_num_threads(1)
        begin = time.time()
        team, r = factory(sys.argv[1])(), np.random.default_rng(0)
        made, ms = time.time() - begin, []
        obs, roles = r.normal(size=(4, 152)).astype("f4"), np.array([1, 2, 1, 2])
        obs[:, 9], obs[:, 15:18], obs[:, 18] = 0, [0, 1, 1], .1
        for _ in range(120):
            begin = time.perf_counter()
            team.step(obs, roles)
            ms.append(1000 * (time.perf_counter() - begin))
        print(f"A team is made in {made:.1f} s. A decision takes {np.median(ms):.1f} ms, the slowest of 120 {max(ms):.0f} ms, on one thread")


if __name__ == "__main__":
    main()
