"""Do other feet before the line bring more chances and lose fewer pucks? Played in the pond, a model of the game.

    python -m research.approach.practice --players 2v2-g --against rush --seeds 0 1 2 3 --processes 2
    python -m research.approach.practice --players 1v1-g --against gather --seeds 0 1 2 3
    python -m research.approach.practice --packs 9-12 --feet none onesided --by-side      the later test

Needs numpy, the training packs, PyTorch and the weights of the house players (python -m phl_brains match verify). One
file with four seeds is 480 shifts of 6 seconds, about 12 minutes with three processes. For a quick look add
--seeds 0 --feet none sprint.

Each shift begins where a person brought the puck within 32 m of the net. Only the first entry of our forward counts.
All files play the same starts with the same seeds. The first file is what the others are compared with. The numbers go
to local/approach/practice.json. Ours are in practice.json next to this file. Packs 13 to 15 are not read.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np

from benchmarks.pond import pond
from phl_brains.ctu import openings
from phl_brains.ctu.geometry import rot
from research.approach.make_feet import FILES, named
from research.approach.run import CLOSE, NEAR, NET, SKATERS, VIEW, c, entries, from_tape, gate, longest, pose, view
from research.more_starts import rebuild
from research.replays import ARRAYS, games, load

PACKS = {"1-8": (slice(0, 80), 2), "9-12": (slice(80, 120), 1)}     # which games, and every how many starts we play
PER_GAME, SHUFFLE = 3, 7                # starts from each game, seed of the choice
FAR, HISTORY, SECONDS = 32, 34, 6       # metres from the net, ticks that a start remembers, length of a shift
TOGETHER, REDRAWS = 12, 1000            # shifts that one process plays side by side, draws of whole games
# Shares of his entries, then metres a second and degrees at the line. The guard is lost, loose or goalie and must not
# rise. The main measure and the chance with a rival near must last three decisions, the chance with net in view one.
MEASURES = ("guard", "lost to a rival", "loose", "goalie", "main measure", "chance with a rival near",
            "chance with net in view", "on target", "speed toward the net", "path off the net", "body off the net",
            # The last three count every shift, also those in which he never brought the puck over the line
            "puck lost, all shifts", "chance with net in view, all shifts", "on target, all shifts")


# The starts

def holder(puck, body, on=np.ones(10, bool)):
    """Who has the puck on every tick, -1 for nobody."""
    gap = np.linalg.norm(body[..., 7:10] - puck[:, None, :3], axis=2)
    gap[:, ~on] = 99
    return np.where(gap.min(1) < CLOSE, gap.argmin(1), -1)


def moments(game):
    """Every tick on which a skater carries the puck over the 32 m mark. Nothing after that tick has a say."""
    for part in game.stretches():
        puck, body, flag = game.puck[part].astype(float), game.body[part].astype(float), game.flag[part]
        own = holder(puck, body)
        for side in (1, -1):
            far = np.hypot(puck[:, 0], NET - side * puck[:, 2])
            for t in np.flatnonzero((far[1:] < FAR) & (far[:-1] >= FAR)) + 1:
                me = own[t]
                if t < HISTORY or t + 3 >= len(puck) or me < 0 or not SKATERS[me] or (me < 5) != (side > 0):
                    continue
                steady, nearer = (own[t - 9:t + 1] == me).sum() >= 8, far[t - 5] - far[t] >= .3
                if steady and nearer and puck[t, 1] <= .3 and not flag[t, me, 3]:
                    yield part.start + t, int(me)


def seats(ahead, me):
    """The ten places of the match runner: he comes first in his team, then the skaters who are farther up the ice."""
    first, second = (sorted(range(a, a + 4), key=lambda j: (j != me, -way * ahead[j])) for a, way in ((0, 1), (5, -1)))
    return [*first, 4, *second, 9]


def starts(players, packs="1-8"):
    """120 starts, each with its number and its game. Bodies are rebuilt as in research/more_starts."""
    rules, out = rebuild.learn(sum(rebuild.six(), [])), []
    roles, still = np.array([1, 1, 2, 2, 3] * 2, "i1"), np.array([0, 0, 0, 1, 0, 0, 0], "f4")
    which, step = PACKS[packs]
    for name in games("train")[which]:
        game = load(name)
        with np.load(ARRAYS / f"{name}.npz", allow_pickle=False) as z:
            rows = np.cumsum(z["skaters"], -1).transpose(2, 0, 1).astype(float)
        rows[..., :16] /= 1000
        found = list(moments(game))
        for k in np.random.default_rng([SHUFFLE, int(name[1:])]).permutation(len(found))[:PER_GAME]:
            t, me = found[k]
            ticks, seat = slice(t - HISTORY + 1, t + 1), seats(rows[t - 3, :, 1], me)
            hand = game.hand[np.searchsorted(game.start, t, "right") - 1][seat].astype(float)
            body = rebuild.rebuild(rows[ticks][:, seat], np.tile(hand, (HISTORY, 1)), rules).astype("f4")
            puck = np.zeros((HISTORY, 12), "f4")
            puck[:, 0], puck[:, 4:10] = np.arange(1 - HISTORY, 1), game.puck[ticks]
            out.append((name, openings.Opening(f"{name}-{t}", "loose", 0 if me < 5 else 5, puck, body, roles, still)))
    return [(k, name, openings.adapt(start, players)) for k, (name, start) in enumerate(out) if k % step == 0]


def on_stick_side(start):
    """Is the net to the stick side of his nose?"""
    me = start.b[-1, start.focus]
    ahead, net = rot(me[7:11], np.array([0, 0, 1.])), np.array([0, me[0] * NET]) - me[[4, 6]]
    return me[1] * (net[0] * ahead[2] - net[1] * ahead[0]) > 0


# The shifts

class Recorded(pond.Shift):
    """A shift that also keeps everybody's keys, so that it can be read like a recording of the game."""

    def __init__(self, *args):
        super().__init__(*args)
        self.keys, apply = [], self.pair.apply

        def kept(*args):
            move, wrist = apply(*args)
            self.keys.append([move[i][:8] if i in self.men else np.zeros(8) for i in range(10)])
            return move, wrist

        self.pair.apply = kept

    def result(self):
        """How his first entry ended, None if he never brought the puck over the line, and the numbers of the shift."""
        tape = {k: np.stack([getattr(frame, k) for frame in self.frames]).astype(float) for k in ("b", "f")}
        shift = from_tape(dict(tape, commands=np.array(self.keys, float)), self.play.roles)
        shift.flag[:, :, 1] = np.arange(10)         # entries() does not name the skater. No measure needs the pivot key
        found = (e for e in entries(shift, self.play.roles > 0) if c(e.rows[0], "pivot") == self.play.focus)
        first = next(found, None)
        return dict(end=first and first.end,
                    values=measured(first, holder(shift.puck, shift.body, self.play.roles > 0), self.play.focus))


def lost(own, me):
    """No entry: is the puck gone at the end, and no teammate took it next?"""
    last = np.flatnonzero(own == me).max(initial=-1)
    after = own[last + 1:][own[last + 1:] >= 0]
    return (after[0] < 5) != (me < 5) if len(after) else len(own) - 1 - last > 15


def measured(e, own, me):
    """The numbers of one shift, in the order of MEASURES. Without an entry only the last three count."""
    if e is None:
        return [np.nan] * 11 + [float(lost(own, me)), 0., 0.]
    q, line = e.rows[e.at:e.stop + 1], e.rows[e.at]
    ready, near = np.logical_and.reduce(list(gate(q)[0].values())), c(q, "rival_gap") < NEAR
    net = view(*(c(q, k) for k in ("x", "depth", "sideways", "inward")))
    guard, chance, hit = e.end in (2, 3, 6), (ready & (net >= VIEW)).any(), e.end == 0
    return [float(v) for v in (guard, e.end == 2, e.end == 6, e.end == 3, longest(pose(q) & near) >= 3,
                               longest(ready & near) >= 3, chance, hit,
                               c(line, "speed") * np.cos(np.radians(c(line, "travel"))),
                               abs(c(line, "travel")), abs(c(line, "face")), guard, chance, hit)]


def together(jobs, players):
    """The pond wants the name of a published start. Hand it ours, and let it use the shift from above."""
    with patch.object(openings, "schedule", lambda start, players: start), patch.object(pond, "Shift", Recorded):
        return pond.run(jobs, SECONDS, players)


def play(brain, rival, ours, seeds, players, pool):
    """All starts with all seeds. Returns every shift with its game and the side of the net at the start."""
    jobs = [(start, *((brain, rival) if start.focus < 5 else (rival, brain)), 100 * seed + k)
            for seed in seeds for k, _, start in ours]
    todo = [jobs[i:i + TOGETHER] for i in range(0, len(jobs), TOGETHER)]
    done = sum(pool.map(together, todo, [players] * len(todo)), [])
    return [dict(shift, game=name, stick=bool(on_stick_side(start)))
            for shift, (_, name, start) in zip(done, ours * len(seeds))]


# The numbers

def compare(shifts):
    """Every file against the first one. A change is the difference and its 95% interval from drawing whole games."""
    first, *_ = shifts
    game, rng = np.array([s["game"] for s in shifts[first]]), np.random.default_rng(5)
    parts = [np.flatnonzero(game == g) for g in np.unique(game)]
    draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(REDRAWS)]
    values = {name: np.array([s["values"] for s in rows]) for name, rows in shifts.items()}

    def mean(name, rows=slice(None)):
        return np.nanmean(values[name][rows], axis=0)

    out, base = {}, mean(first)
    for name, rows in shifts.items():
        value = {k: dict(value=round(float(v), 3)) for k, v in zip(MEASURES, mean(name))}
        if name != first:
            drawn = [mean(name, i) - mean(first, i) for i in draws]
            for k, v in zip(MEASURES, zip(mean(name) - base, *np.nanquantile(drawn, (.025, .975), axis=0))):
                value[k]["change"] = [round(float(x), 3) for x in v]
        out[name] = dict(runs=len(rows), entries=sum(s["end"] is not None for s in rows), **value)
    return out


def show(files):
    for name, r in files.items():
        print(f"\n{name}: {r['runs']} shifts, {r['entries']} entries")
        for k in MEASURES:
            low_high = "   change {:+.3f} [{:+.3f}, {:+.3f}]".format(*r[k]["change"]) if "change" in r[k] else ""
            print(f"  {k:<36}{r[k]['value']:8.3f}{low_high}")


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--players", choices=("1v1-g", "2v2-g"), default="2v2-g")
    ask.add_argument("--against", default="rush", help="Name or file of the other forward")
    ask.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ask.add_argument("--feet", nargs="+", default=FILES, help="The first is the base. Each is none, or joined "
                     "by + some of sprint, net, free, early, onesided, short and inside")
    ask.add_argument("--packs", choices=PACKS, default="1-8", help="Where the starts come from")
    ask.add_argument("--by-side", action="store_true", help="Also split by the side of the net at the start")
    ask.add_argument("--processes", type=int, default=2)
    args = ask.parse_args()
    ours, rival, shifts = starts(args.players, args.packs), pond.source(args.against), {}
    with ProcessPoolExecutor(args.processes) as pool:
        for name in args.feet:
            brain = pond.source(named(name, "alone" if args.players == "1v1-g" else "teams"))
            shifts[name] = play(brain, rival, ours, args.seeds, args.players, pool)
            print(name, "played", flush=True)
    parts = {"files": compare(shifts)}
    for stick, label in ((True, "net on the stick side"), (False, "net on the other side")) if args.by_side else ():
        parts[label] = compare({name: [s for s in rows if s["stick"] == stick] for name, rows in shifts.items()})
    out = Path("local/approach/practice.json")
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    block = args.players if args.packs == "1-8" else f"{args.players}, packs {args.packs}"
    results[block] = dict(against=args.against, seeds=args.seeds, starts=len(ours), **parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    for label, files in parts.items():
        print(f"\n{label}")
        show(files)


if __name__ == "__main__":
    main()
