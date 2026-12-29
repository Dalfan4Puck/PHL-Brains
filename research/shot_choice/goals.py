"""Which swings really go in? Counts the goals of every chooser of run.py on the check games. Only NumPy.

    python -m research.shot_choice.goals --fetch

Codex played all 16 swings of the 327 check moments again and followed the puck to the goal line. This downloads that
table (0.5 MB) to local/swing-banks and writes goals.json in half a minute. The choosers are those of run.py, all fixed
before anybody saw a goal. What we tried afterwards stands under tried_after_the_look.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from examples import follow, strikes
from research.flight import bank
from research.shot_choice import run

TOUCH = 0, 2, 4, 6, 9, 99               # hundredths of a second from the strongest push to the last touch
NINE = 2.306                            # Student's t for nine games. It makes an interval from so few games honest
LATER = dict(LAST=True, TICKS=25)       # read the simulated puck after its last push. COUNT has no more than 25 steps
TAUGHT = "Simulation corrected on other games", "Ridge of the example, other games", "The same formula, retuned"


def compare(new, old, game):
    """Two swings on the same moments: the change with two intervals, and how many games got better, equal and worse."""
    diff = new.astype(int) - old
    each = np.array([diff[game == g].sum() for g in np.unique(game)])
    wide = NINE*each.std(ddof=1)*len(each)**.5
    return dict(count=int(new.sum()), gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                against_original=run.interval(diff, game), wide_interval=[each.sum() - wide, each.sum() + wide],
                games=[int((each > 0).sum()), int((each == 0).sum()), int((each < 0).sum())])


def fixed_before(d, rows):
    """What run.py picks at the check moments. Those that learn know only the early look at the 36 fit games."""
    check = np.isin(np.arange(len(d["obs"])), rows)
    value = run.choose(run.simulate(d["obs"], d["actions"]))[1]
    picks = {k: v[check] for k, v in run.choosers(d["obs"], d["events"], d["actions"], value, check).items()}
    return picks | {"Always 5 degrees more": np.full(len(rows), 14)}, value[check]


def recorded(d, rows, steps):
    """The aims as they were really played (starts, arms, steps). That is the future, so no player can use it."""
    labels, last = follow.load(), [strikes.INPUT.index(k) for k in ("prev_pitch", "prev_yaw", "base.roll")]
    out = []
    for row, arm in ((int(r), k) for r in rows for k in range(16)):
        now = d["obs"][row, last].astype(float)
        aims = [now]*run.LATE
        for n, command, held in follow.path(row, arm, d, labels):
            slide = now + (command[[6, 7, 5]] - now)*np.arange(1, n + 1)[:, None]/n
            aims += list(slide if held is None else held[:, [1, 2, 0]])
            now = aims[-1]
        out.append((aims + [now]*steps)[:steps])
    return np.array(out).reshape(len(rows), 16, steps, 3)


def tried_after(d, rows, value, goal):
    """Three ideas from after the look: read the puck later, learn from real goals, know the rest of the swing."""
    obs, actions, game = d["obs"][rows], d["actions"], d["groups"][rows, 0]
    taught = np.zeros_like(d["events"][rows])
    taught[..., 2] = goal                       # a goal counts 1, however fast
    learned = run.choosers(obs, taught, actions, value, game)
    known = recorded(d, rows, LATER["TICKS"])
    given = dict(aims=lambda s, arm, *_: known[:, arm, :run.TICKS], FUTURES=[None])
    return {"reads the puck after the last push": run.varied(LATER, obs, actions)[0],
            **{f"{k}, taught with goals": learned[k] for k in TAUGHT},
            "knows the rest of the swing": run.varied(given, obs, actions)[0],
            "knows the rest of the swing, reads after the last push": run.varied(given | LATER, obs, actions)[0]}


def on_the_blade(d, real, early, goal):
    """The early look and the goals, by how long the puck stays on the blade. Minus is the side the swing comes from."""
    obs, seen = d["obs"][real["row"]], d["events"][real["row"]]
    way = np.sign(obs[:, strikes.INPUT.index("base.yaw")] - obs[:, strikes.INPUT.index("prev_yaw")])[:, None]
    shot, stay, rows = real["release"][..., 1] > 0, real["extra"], []
    for a, b in zip(TOUCH, TOUCH[1:]):
        k = shot & (stay >= a) & (stay < b)
        both = k & (seen[..., 1] > 0)           # the early look has a place for the puck too
        rows.append(dict(ticks=[a, b], swings=int(k.sum()), early=early[k].mean(), goals=goal[k].mean(),
                         early_place=np.median((seen[..., 8]*way)[both]), place=np.median((real["line"][..., 0]*way)[both])))
    return rows


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--folder", type=Path, default=bank.DEFAULT)
    ask.add_argument("--fetch", action="store_true")
    args = ask.parse_args()
    d, real = bank.outcomes(16, "check", args.folder, fetch=args.fetch)
    rows = real["row"]
    game, seen, i = d["groups"][rows, 0], d["events"][rows], np.arange(len(rows))
    swings = [bank.selection(real, i*0 + k) for k in range(16)]
    goal, hard, placed, known = (np.stack([s[k] for s in swings], 1) for k in ("goal", "hard", "placed", "complete"))
    early = seen[..., 2] > 0

    def judge(arm):
        return dict(changed=int((arm > 0).sum()), **{name: compare(what[i, arm], what[:, 0], game) for name, what in (
            ("early", early), ("goals", goal), ("hard", hard), ("placed", placed))})

    picks, value = fixed_before(d, rows)
    arm = picks["Simulated swing"]
    versions = {k: run.varied(change, d["obs"][rows], d["actions"])[0] for k, change in run.OTHERS.items()}
    looked = early[i, arm].astype(int) - early[:, 0]
    report = dict(
        starts=len(rows), games=len(np.unique(game)), swings=goal.size, without_an_end=int((~known).sum()),
        some_swing_scores=int(goal.any(1).sum()), every_swing_scores=int(goal.all(1).sum()), any_change=goal[:, 1:].mean(1).sum(),
        early=int(early.sum()), goals=int(goal.sum()), both=int((early & goal).sum()), agree=(early == goal).mean(),
        early_look_differs_in_the_replay=int((early != (real["early"][..., 2] > 0)).sum()),
        choosers={k: judge(v) for k, v in picks.items()},
        best_of_16_by_the_early_look=judge(run.outcomes(seen)["value"].argmax(1)),
        shots_it_seemed_to={k: dict(starts=int(m.sum()), original=int(goal[m, 0].sum()), pick=int(goal[i, arm][m].sum()))
                            for k, m in (("gain", looked > 0), ("lose", looked < 0))},
        rank_agreement=dict(early=run.rank(value, early*1.), goals=run.rank(value, goal*1.)),
        by_promise=run.by_estimate(arm, value, dict(on=goal*1.)), touch=on_the_blade(d, real, early, goal),
        other_versions={k: judge(v) for k, v in versions.items()},
        tried_after_the_look={k: judge(v) for k, v in tried_after(d, rows, value, goal).items()})
    report = json.loads(json.dumps(report, default=float), parse_float=lambda v: float(f"{float(v):.4g}"))
    Path(__file__).with_name("goals.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    print("{starts} moments, {games} games. Some swing scores in {some_swing_scores}, every swing in {every_swing_scores}".format(**report))
    print("The early look calls {early} of {swings} swings on target, {goals} go in, {both} are the same".format(**report))
    for part in ("choosers", "other_versions", "tried_after_the_look"):
        print(f"\n{part.replace('_', ' '):56} changed goals gained lost   goals against the original   hard goals")
        for name, r in report[part].items():
            print(f"{name:56} {r['changed']:7} {r['goals']['count']:5} {r['goals']['gained']:6} {r['goals']['lost']:4}   " + "   ".join(
                "{:+4.0f} [{:+.0f}, {:+.0f}] games {}".format(*r[k]["against_original"], r[k]["games"]) for k in ("goals", "hard")))
    print("\n" + "\n".join(str(r) for r in report["touch"]))


if __name__ == "__main__":
    main()
