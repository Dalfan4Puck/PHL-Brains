"""One skater, one puck, nobody else: does he turn to the net and keep the puck? Played in the pond, a model of the game.

    python -m research.approach.drill --feet none short inside --hands touch
    python -m research.approach.drill --packs 9-12 --feet none inside --hands touch old

Needs numpy, the training packs and PyTorch. One file takes about 40 seconds. A shift begins where a person had the puck
under control for 0.2 seconds, 22 to 45 metres out, with the net 25 to 100 degrees off the nose. It lasts 1.5 seconds.
Codex plays the same drill in the game (research/entries). The feet come from make_feet.py. The hands are Touch
(examples/craft) or the old hands of Cradle, with the same limits per decision. The numbers go to local/approach/drill.json.
Ours are in drill.json next to this file. Packs 13 to 15 are not read.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np

from benchmarks.pond import pond
from examples.craft.forward import bound, carrying
from examples.craft.wrist import Wrist, start as fresh
from phl_brains.ctu import openings, skater
from phl_brains.ctu.geometry import blade, rot
from research.approach.make_feet import FAR, named
from research.approach.practice import HISTORY, holder, seats
from research.approach.run import CLOSE, NET, SKATERS
from research.more_starts import rebuild
from research.replays import ARRAYS, games, load

PACKS = {"1-8": (slice(0, 80), 3), "9-12": (slice(80, 120), 6)}     # which games, and how many starts from each
SECONDS, LINE, OFF, SETTLED = 1.5, 22, (25, 100), 7
SHUFFLE, TOGETHER, REDRAWS, FACING = 11, 24, 500, 30                # FACING: degrees that count as "the net in front of him"
SOLO = skater.Pair


# The starts

def moments(game):
    """The first tick of every stretch on which one skater holds the puck out there with the net to one side."""
    for part in game.stretches():
        puck, body, flag = game.puck[part].astype(float), game.body[part].astype(float), game.flag[part]
        own = holder(puck, body)
        for me in np.flatnonzero(SKATERS):
            to = np.stack([-body[:, me, 0], (1 if me < 5 else -1) * NET - body[:, me, 1]], 1)
            far, nose = np.linalg.norm(to, axis=1), body[:, me, 4:6]
            straight = (to * nose).sum(1) / far / np.maximum(np.linalg.norm(nose, axis=1), 1e-6)
            off = np.degrees(np.arccos(np.clip(straight, -1, 1)))
            good = (np.convolve(own == me, np.ones(SETTLED))[:len(puck)] > SETTLED - .5) & (puck[:, 1] < .3)
            good &= (far > LINE) & (far < FAR) & (off > OFF[0]) & (off < OFF[1]) & (flag[:, me, 3] == 0)
            for t in np.flatnonzero(good & ~np.r_[False, good[:-1]]):
                if t >= HISTORY and t + 3 < len(puck):
                    yield part.start + t, int(me)


def starts(packs):
    """240 starts as (game, start). Bodies are rebuilt as in research/more_starts."""
    rules, out = rebuild.learn(sum(rebuild.six(), [])), []
    roles, still = np.array([1, 1, 2, 2, 3] * 2, "i1"), np.array([0, 0, 0, 1, 0, 0, 0], "f4")
    which, per_game = PACKS[packs]
    for name in games("train")[which]:
        game = load(name)
        with np.load(ARRAYS / f"{name}.npz", allow_pickle=False) as z:
            rows = np.cumsum(z["skaters"], -1).transpose(2, 0, 1).astype(float)
        rows[..., :16] /= 1000
        found = list(moments(game))
        for k in np.random.default_rng([SHUFFLE, int(name[1:])]).permutation(len(found))[:per_game]:
            t, me = found[k]
            ticks, seat = slice(t - HISTORY + 1, t + 1), seats(rows[t - 3, :, 1], me)
            hand = game.hand[np.searchsorted(game.start, t, "right") - 1][seat].astype(float)
            body = rebuild.rebuild(rows[ticks][:, seat], np.tile(hand, (HISTORY, 1)), rules).astype("f4")
            puck = np.zeros((HISTORY, 12), "f4")
            puck[:, 0], puck[:, 4:10] = np.arange(1 - HISTORY, 1), game.puck[ticks]
            begin = openings.Opening(f"{name}-{t}", "loose", 0 if me < 5 else 5, puck, body, roles, still)
            out.append((name, openings.adapt(begin, "1v0")))
    return out


# The shift

class Nobody:
    """The house player stays at home: no keys, and the stick stays where it was."""

    def __init__(self):
        self.skating = SimpleNamespace(assign=lambda n: None, wrists=lambda frame, t, command: {})
        self.arm = np.zeros((10, 3))

    def begin(self, start):
        pass

    def step(self, frame):
        command = np.zeros((10, 12), "f4")
        command[:, 5:8] = self.arm
        return command


class Alone(pond.Shift):
    """The feet of a brain with Touch, or with its own hands. Both may move the stick only so far per decision."""

    def __init__(self, touch, *args):
        super().__init__(*args)
        self.me, self.touch, self.memory, self.nose = self.play.focus, touch, None, None
        man = self.men[self.me]
        self.arm = self.team.arm[self.me] = np.array([float(man.roll), *man.aim])
        self.brain, self.pair.apply = self.pair.apply, self.apply

    def apply(self, frame, commands, wrists, t, record=None):
        seen = {}
        move, _ = self.brain(frame, commands, wrists, t, lambda k, x, done: seen.update(x=x))
        x, me = seen["x"], self.me
        want, nose = np.array(move[me, 5:8], float), (x["attack_right"], x["attack_ahead"])
        if self.touch and carrying(x):
            self.memory = self.memory or fresh(self.nose or nose, tuple(self.arm))
            keys = tuple(float(np.clip(round(float(v)), -1, 1)) for v in move[me, :5])
            want, self.memory = self.touch.step(x, keys, self.memory)
        else:
            self.memory = None
        self.nose, move = nose, move.copy()
        self.arm = self.team.arm[me] = move[me, 5:8] = bound(self.arm, want)
        return move, {}

    def result(self):
        """Degrees from the nose to the net, + toward the stick side, at the start and the end. Then control in the end."""
        raw, me = np.concatenate(self.raw), self.me
        body = raw[:, 19:619].reshape(-1, 10, 60)[:, me, :48]
        gap = np.linalg.norm(blade(body)[0] - raw[:, 4:7], axis=1)
        slip = np.linalg.norm(body[:, [11, 13]] - raw[:, [7, 9]], axis=1)
        near = (gap < CLOSE) & (slip < 8) & (body[:, 3] < .5) & (raw[:, 5] < .5)
        return dict(start=off_net(self.frames[0].b[me]), end=off_net(self.frames[-1].b[me]), control=float(near[-15:].mean()))


def off_net(row):
    nose, net = rot(row[7:11], np.array([0, 0, 1.])), np.array([0, row[0] * NET]) - row[[4, 6]]
    return float(np.degrees(np.arctan2(row[1] * (net[0] * nose[2] - net[1] * nose[0]), net[0] * nose[0] + net[1] * nose[2])))


TOUCH = []


def together(jobs, touch):
    if touch and not TOUCH:
        TOUCH.append(Wrist("touch"))
    with (patch.object(openings, "schedule", lambda start, players: start),
          patch.object(pond, "Shift", lambda *args: Alone(touch and TOUCH[0], *args)),
          patch.object(pond, "teams", lambda n: [Nobody() for _ in range(n)]),
          patch.object(skater, "Pair", lambda start, brains, ticks: SOLO(start, brains[:1], ticks))):
        return pond.run(jobs, SECONDS, "1v0")


# The numbers

def compare(files):
    """By the side of the net at the start. A change is against the first file, its 95% interval from drawing whole games."""
    first, out = next(iter(files.values())), {}
    for label, side in ("net on the stick side", 1), ("net on the other side", -1):
        rows = [i for i, r in enumerate(first) if np.sign(r["start"]) == side]
        game, rng = np.array([first[i]["game"] for i in rows]), np.random.default_rng(2)
        parts = [np.flatnonzero(game == g) for g in np.unique(game)]
        draws = [np.concatenate([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(REDRAWS)]
        table = {k: np.array([(abs(r[i]["end"]), r[i]["control"], r[i]["control"] * (abs(r[i]["end"]) < FACING))
                              for i in rows]) for k, r in files.items()}
        base = next(iter(table.values()))
        out[label] = dict(starts=len(rows), off_at_the_start=round(float(np.mean([abs(first[i]["start"]) for i in rows])), 1))
        for k, v in table.items():
            low, high = np.percentile([(v - base)[d].mean(0) for d in draws], (2.5, 97.5), axis=0)
            out[label][k] = {m: [round(float(q), 3) for q in (v.mean(0)[j], low[j], high[j])]
                             for j, m in enumerate(("net off the nose", "control", "control with the net in front"))}
    return out


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--feet", nargs="+", default=["none", "short", "inside"], help="Pieces of make_feet.py, joined by +")
    ask.add_argument("--hands", nargs="+", choices=("touch", "old"), default=["touch"])
    ask.add_argument("--packs", choices=PACKS, default="1-8", help="Where the starts come from")
    ask.add_argument("--processes", type=int, default=2)
    args = ask.parse_args()
    ours, files = starts(args.packs), {}
    with ProcessPoolExecutor(args.processes) as pool:
        for hands in args.hands:
            for feet in args.feet:
                brain = pond.source(named(feet, "alone"))
                jobs = [(start, brain, brain, k) for k, (_, start) in enumerate(ours)]
                todo = [jobs[i:i + TOGETHER] for i in range(0, len(jobs), TOGETHER)]
                done = sum(pool.map(together, todo, [hands == "touch"] * len(todo)), [])
                files[f"{feet}, {hands}"] = [dict(r, game=name) for r, (name, _) in zip(done, ours)]
                print(feet, hands, "played", flush=True)
    results = compare(files)
    out = Path("local/approach/drill.json")
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**old, "packs " + args.packs: results}, indent=1) + "\n", encoding="utf-8")
    for label, table in results.items():
        print(f"\n{label}: {table.pop('starts')} starts, {table.pop('off_at_the_start')} degrees off the nose")
        for name, r in table.items():
            print(f"  {name:16}" + "   ".join("{} {:.3f} [{:+.3f}, {:+.3f}]".format(k, *v) for k, v in r.items()))


if __name__ == "__main__":
    main()
