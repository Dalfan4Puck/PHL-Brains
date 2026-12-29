"""Alone on the ice with the puck for 1.5 seconds: who still has it at the end? Old hands, Touch and the pocket wrist. NumPy only.

    python -m phl_brains data --pack 1 2 3 4 5 6 7 8
    python -m research.pocket_wrist.drill                     16 games of packs 1 to 8 that train.py keeps for checks
    python -m research.pocket_wrist.drill --packs 9-12        the starts of our one final check

A shift begins where a person had the puck for 0.2 seconds, 22 to 45 metres out, with the net 25 to 100 degrees off the nose.
All hands move the stick by the same limits. The feet are those of research/approach/make_feet.py, the same for all three.
Control is the share of the last 150 ms with the puck within 0.88 m of the blade, low and at his pace. "slides": the aim moves
evenly to the new request, as in the match runner. "jumps": it is there at once, as in the drill that Codex plays in the game.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.approach import make_feet
from research.pocket_wrist import make_pocket, rink
from research.pocket_wrist.touch import LIMIT, Touch, limited

PACKS = {"1-8": (slice(0, 80, 5), 15, 0), "9-12": (slice(80, 120), 12, 6)}  # games, starts from each, and how many of them were used before
DECISIONS, REPEATS, REDRAWS = 45, 8, 2000                                   # every start is played 8 times, since the puck has some luck
HANDS = "old", "touch", "pocket"


def play(starts, brain, touch=None, jump=False, filled=True, seeds=None, decisions=DECISIONS):
    """One shift per start. touch replaces the brain's hands with the puck at the stick. filled: the memory cells of the pocket wrist
    start with the last arm. Without that he learns it after one decision."""
    r = rink.Rinks(starts, range(len(starts)) if seeds is None else seeds)
    b, last, seen, n, most = rink.Brains(brain, r.n), r.arm(), r.view(), r.n, 0
    off = lambda v: np.degrees(np.arctan2(v["goal.right"] * v["hand"], v["goal.ahead"]))
    before, start = np.column_stack([seen["attack_right"], seen["attack_ahead"]]), off(seen)
    if touch:
        memory, was = touch.fresh(n), np.zeros(n, bool)
    if filled:
        b.memory[0] = np.arctan2(*before.T)
        if "Pocket" in b.d["name"]:
            b.memory[2], b.memory[[3, 4, 6]] = 72, last.T
    for t in range(decisions):
        seen, base = r.view(), np.zeros((n, 8))
        base[:, 5:] = last
        out = b.step(seen, base)
        want = out[:, 5:].copy()
        if touch:
            on = (seen["stick.gap"] < make_pocket.CLOSE) & (seen["puck.height"] < make_pocket.LOW) & (seen["fallen"] < .5)
            memory[on & ~was], was, i = 0, on, np.flatnonzero(on)
            if len(i):
                want[i], memory[i] = touch.step(np.stack([seen[k][i] for k in rink.SEEN], 1), before[i], last[i], out[i, :5], memory[i])
        elif t:
            most = max(most, float(np.max(np.abs(want - last) / LIMIT)))
        before, last = np.column_stack([seen["attack_right"], seen["attack_ahead"]]), limited(last, want)
        r.step(out[:, :5], last, at_once=jump)
    near = np.concatenate(r.near, 1)
    return dict(start=start, end=np.abs(off(r.view())), control=near[:, -15:].mean(1), whole=near.mean(1), step=most)


SHARE = "share of Touch's gain"
MEASURES = (("control in the last 150 ms, %", "control", 100), ("control over 1.5 s, %", "whole", 100),
            ("degrees to the net at the end", "end", 1))


def table(rows, games, side):
    """Means, and differences with 95% intervals from drawing whole games."""
    out, names = {}, np.unique(games)
    parts, rng = [np.flatnonzero(games == g) for g in names], np.random.default_rng(2)
    draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(REDRAWS)]
    for label, on in ("both sides", side != 0), ("net on the stick side", side > 0), ("net on the other side", side < 0):
        kept, t = [d[on[d]] for d in draws], {}
        for name, key, unit in MEASURES:
            line = {hands: round(unit * float(r[key][on].mean()), 1) for hands, r in rows.items()}
            for a, b in ("touch", "old"), ("pocket", "old"), ("pocket", "touch"):
                d = unit * (rows[a][key] - rows[b][key])
                line[f"{a} - {b}"] = [round(float(v), 1) for v in (d[on].mean(), *np.percentile([d[k].mean() for k in kept], (2.5, 97.5)))]
            t[name] = line
        gain = {h: float((rows[h]["control"] - rows["old"]["control"])[on].mean()) for h in ("touch", "pocket")}
        out[label] = dict(starts=int(on.sum()), **t, **{SHARE: round(gain["pocket"] / gain["touch"], 2) if gain["touch"] > 0 else None})
    return out


def main():
    from research.pocket_wrist import train
    from research.replays import games
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--packs", choices=PACKS, default="1-8")
    ask.add_argument("--feet", nargs="+", default=["none", "inside"])
    ask.add_argument("--weights", type=Path, help="Another network, such as local/pocket/weights.json")
    ask.add_argument("--out", type=Path, default=Path("local/pocket/drill.json"))
    args = ask.parse_args()
    which, per, used = PACKS[args.packs]
    names, network = games("train")[which], json.loads(args.weights.read_text(encoding="utf-8")) if args.weights else None
    found = train.cut(names, "turn", per)
    if used:                                                                # the first ones of each game had chosen the feet
        old = {s.id for s in train.cut(names, "turn", used)}
        found = [s for s in found if s.id not in old]
    results = {}
    for feet in args.feet:
        for jump in (False, True):
            rows = {}
            for hands in HANDS:
                brain = make_pocket.build("alone", feet, network) if hands == "pocket" else make_feet.named(feet, "alone")
                one = play(found * REPEATS, brain, Touch() if hands == "touch" else None, jump)
                rows[hands] = {k: v if k == "step" else v.reshape(REPEATS, -1).mean(0) for k, v in one.items()}
            key = f"feet {feet}, aim {'jumps' if jump else 'slides'}"
            results[key] = table(rows, np.array([s.game for s in found]), np.sign(rows["old"]["start"]))
            results[key]["largest step of the pocket wrist, in limits"] = round(rows["pocket"]["step"], 3)
            print("\n" + key)
            for label in ("both sides", "net on the stick side", "net on the other side"):
                part = results[key][label]
                print(f"  {label}, {part['starts']} starts, share of Touch's gain {part[SHARE]}")
                for name, _, _ in MEASURES:
                    words = (f"{k} {v}" if isinstance(v, float) else "{}: {:+} [{}, {}]".format(k, *v) for k, v in part[name].items())
                    print(f"    {name:32}" + "   ".join(words))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    args.out.write_text(json.dumps({**old, "packs " + args.packs: results}, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
