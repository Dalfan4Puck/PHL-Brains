"""What will a brain do in the real game? Its exam, played in the slow rink before anybody has seen the game.

    python -m research.brain.foretell stick --brain brain.npz --out local/stick        200 starts before a loose puck: one learned brain against another. Ten minutes on two processors
    python -m research.brain.foretell shifts --brain brain.npz --out local/shifts      40 whole shifts, no exam: also against the house player. A quarter of an hour on two processors
    python -m research.brain.foretell exam --brain brain.npz --out local/foretell      the 56 shifts of exam.py, one brain on every place of its side
    python -m research.brain.foretell stock --out local/foretell                       the 120 recorded shifts of house teams, for the yardstick
    python -m research.brain.foretell table --out local/foretell --known run1 local/run1    the forecast for the game, when all 56 places are there
    python -m research.brain.foretell book --name run2 --tapes local/night/exam        the exam in the game, for the yardstick: run2-game.json
    python -m research.brain.foretell compare --name run2                              the frozen forecast beside the game

--part 1/4 plays a quarter of the shifts, so four calls can share the work. Finished shifts are kept, so give every brain and every way a folder
of its own. Needs NumPy and PyTorch, no game and no card.

Two corrections stand in this file before the first brain was played, because we know where the rink is wrong:
* Yardstick. The same house teams have played 120 shifts in the game and in this rink, and since run 2 the exams of our brains before (--known)
  count too. Every number is multiplied by game / rink. The house player's by what he did himself. The brain's by both sides of the house teams
  and our brains together, because nobody knows whom it resembles. Goals by everybody's, because they are so few. The time with the puck in 4v1
  and 3v1 by the same side of such shifts. The time stuck by our brains alone, when there are some. This is one factor for all our brains, and
  they differ a lot from each other, so the range is too narrow for a new brain.
* Near the net the rink is too kind. In 468 attacks of 29 December, a skater nearer than 9 m lost the puck twice as fast in the game. So
  a shot or a goal after t seconds with the puck in there counts only exp(-KIND * t), and so does the time with the puck. The yardstick is
  counted in the same way, or this mistake would be corrected twice.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from phl_brains.ctu import openings
from phl_brains.ctu.geometry import NET
from phl_brains.ctu.protocol import Frame, angles, timing

from . import slow

HERE = Path(__file__).parent
FEW = 42 / 455                                  # goals for each counted shot in the game
KIND, NEARER = .28, 9.                          # more losses per second than in the rink, for a skater nearer than so many metres
SECONDS = 30
STOCK = "1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"


def mode(name):
    return name if name == "5v5" else name + "-g"


class Shift:
    """One shift with the rules of the exam: the house player moves everybody, and our brain or an entry takes its places."""

    def __init__(self, code, name, team, hook, rink, k):
        play = openings.schedule([code], mode(name))[0] if isinstance(code, str) else code
        team.skating.assign(1)
        team.begin(play)
        self.play, self.team, self.hook, self.k = play, team, hook(play), k
        b, f = play.b[-1].copy(), play.f[-1].copy()
        f[:4] = f[10:12] = 0
        extra = np.zeros((10, 12), "f4")
        extra[:, :2] = angles(b)
        rink.begin(k, b, f, play.spin, extra[:, :2], play.roles)
        self.frames, self.raw, self.commands, self.yaw = [Frame(f, play.spin.copy(), b, extra)], [], [], 0.

    def ask(self, t):
        frame = self.frames[-1]
        u = self.team.step(frame)
        return self.hook(frame, u, self.team.skating.wrists(frame, t, u), t)

    def write(self, rink, u, t):
        """The new moment in the layout of a recording. The same as benchmarks/pond, with this rink's men."""
        k, n, old, men = self.k, timing(t), self.frames[-1], rink.men[self.k]
        b, extra, goal = np.zeros((10, 48), "f4"), np.zeros((10, 12), "f4"), int(rink.goal[self.k])
        film = {q: v[k] for q, v in rink.film.items()}
        m = len(film["path"])
        for i, man in men.items():
            b[i], extra[i, :2], extra[i, 11] = man.row, man.aim, man.lateral
        self.yaw += rink.disk.w[k] * n / 100
        spin = np.zeros_like(old.spin)
        spin[1], spin[3], spin[5] = np.sin(self.yaw / 2), np.cos(self.yaw / 2), rink.disk.w[k]
        f = np.zeros(12, "f4")
        f[0] = f[2] = t + 1
        f[4:7], f[7:10], f[11] = rink.disk.x[k], rink.disk.v[k], goal
        s = (np.arange(1, m + 1) / m)[:, None, None]
        people = np.zeros((m, 10, 60), "f4")
        people[:, :, :48] = (1 - s) * old.b + s * b
        for q in (slice(7, 11), slice(25, 29)):
            sign = np.where((old.b[:, q] * b[:, q]).sum(-1, keepdims=True) < 0, -1, 1)
            z = (1 - s) * old.b[:, q] * sign + s * b[:, q]
            people[:, :, q] = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
        flags = [0, 1, 2, 3, 19, 20, 21, 35, 36, 37, 42, 43, 44, 45, 46, 47]
        people[:, :, flags], people[-1, :, :48] = b[:, flags], b
        people[:, :, 48:50] = extra[:, :2]
        people[:, :, 50], people[:, :, 51] = np.cumsum(film["impulse"] > .001, 0), np.cumsum(film["impulse"], 0)
        for i, man in men.items():
            people[:, i, 52], people[:, i, 53] = np.arange(1, m + 1) * man.wall, np.arange(1, m + 1) * man.cage
        for side, i in enumerate((4, 9)):
            people[:, i, 56] = people[:, i, 57] = np.cumsum(film["body"][:, side])
        extra[:, 2:10] = people[-1, :, 50:58]
        raw = np.zeros((m, 623), "f4")
        raw[:, 0] = raw[:, 2] = t + 1
        scored = np.maximum.accumulate(film["path"][:, 8] != 0)         # a goal in the first 10 ms still counts at the end of the decision
        raw[:, 4:10], raw[:, 11], raw[:, 12:19] = film["path"][:, :6], goal * scored, spin
        raw[:, 19:619], raw[:, 619] = people.reshape(m, 600), film["iron"]
        self.frames.append(Frame(f, spin, b, extra))
        self.raw.append(raw)
        self.commands.append(np.array(u, "f4"))

    def result(self, side):
        """The counts of the real exam, at 100 Hz, and the time that the puck was carried near the net before every shot."""
        from phl_brains.ctu import score
        from research.teamplay.play import totals
        raw = np.concatenate(self.raw)
        metrics, events = score.measure(self.frames, raw)
        item = dict(roles=self.play.roles.tolist(), metrics=metrics, events=events, goal=int(self.frames[-1].f[11]))
        teams, (b, h) = [totals(item, s) for s in (0, 1)], score.samples(self.frames, raw)
        near, soft = carried(score.custody(raw[:, 4:10], b, h), raw[:, 4:7], b)
        for s in (0, 1):
            took = shots(events, s)
            teams[s] |= dict(soft_shots=sum(near[t, s] for t, _ in took), soft_targets=sum(near[t, s] for t, on in took if on), soft_chances=sum(near[int(e["tick"]), s] * float(chance(e["depth"])) for e in events if "onTarget" in e and e["actor"] // 5 == s), soft_control=soft[s])
        owner = score.custody(raw[:, 4:10], b, h)
        for s in (0, 1):
            had = np.flatnonzero(owner // 5 == s)
            teams[s] |= dict(first=int(had[0]) if len(had) else None)
        jam = stuck(np.stack(self.commands), np.stack([v.b for v in self.frames]), self.play.roles)
        for s in (0, 1):
            teams[s] |= dict(jam=jam[s], chances=sum(float(chance(e["depth"])) for e in events if "onTarget" in e and e["actor"] // 5 == s))
        return dict(start=self.play.id, roles=item["roles"], goal=item["goal"], frames=len(self.commands), side=side, teams=teams, races=self.races(raw, side),
                    events=[{k: v for k, v in e.items() if isinstance(v, (int, float, str, bool))} for e in events])


    def races(self, raw, side):
        """Every way to a loose puck, by the rules of research/loose_puck (CODEX, pull request 35): did he get control of it within half a
        second, and did his blade really hit it? The 100 steps a second of this rink have the layout of the game's tape, so his code counts here too."""
        from research.loose_puck import arrivals, contacts
        f, b, on = np.stack([v.f for v in self.frames]), np.stack([v.b for v in self.frames]), self.play.roles > 0
        body, flag, hand = slow.compact(b)
        rows = list(arrivals.approaches(arrivals.Play(self.play.id, self.play.id, f[1:, 4:10], body[1:] * on[:, None], flag[1:] * on[:, None], hand[0], self.play.roles, side, int(f[-1, 11]))))
        if rows:
            contacts.add(rows, dict(ticks=raw, f=f, b=b))
        return [r | dict(us=r["slot"] // 5 == side) for r in rows]


def chance(metres):
    """How often a counted shot from so far goes in against the house goalie: exam.py, 42 goals in 455 shots of the game."""
    return 1 / (1 + np.exp(-(2.051 - 1.742 * np.log(np.maximum(metres, .5)))))


def stuck(commands, b, roles):
    """Seconds in which the skaters of each side hold a direction for a second or longer and get nowhere. The rule of exam.py."""
    n, out = len(commands), [0., 0.]
    for i in np.flatnonzero(np.isin(roles, (1, 2))):
        held = (commands[:, i, :2] != 0).any(-1) & (np.hypot(b[:n, i, 11], b[:n, i, 13]) < 1)
        edge = np.flatnonzero(np.diff(held.astype(int), prepend=0, append=0))
        out[i // 5] += sum(z - a for a, z in zip(edge[::2], edge[1::2]) if z - a >= 30) / 30
    return out


def shots(events, side):
    """The 10 ms steps in which this side took a counted shot, and whether it was on target."""
    return [(int(e["tick"]), bool(e["onTarget"])) for e in events if "onTarget" in e and int(e["actor"]) // 5 == side]


def carried(owner, puck, people):
    """For both sides: how likely the puck would still be there in the game after its time near the net, every 10 ms, and the custody counted so."""
    left, out, soft = [1., 1.], np.ones((len(owner), 2)), [0., 0.]
    for t, i in enumerate(owner):
        if i >= 0:
            side = i // 5
            left[1 - side] = 1.                                         # the others have had it: a new attack
            if np.hypot(people[t, i, 4], (NET, -NET)[side] - people[t, i, 6]) < NEARER:
                left[side] *= np.exp(-KIND * .01)
            soft[side] += left[side]
        out[t] = left
    return out, soft


def exam_shifts(brain, seeds, seconds=SECONDS, way="odd", options=None, read=None):
    """The 56 shifts of exam.py, in one of its ways to play. Red has the extra men. read: the folder with the parts of CODEX's Read hands. They
    play with the brain then (research/response/team.py), in the way that is written there."""
    from .exam import GAMES
    from .player import factory
    from research.teamplay import Shift as Hook
    if read:
        from research.response.team import training_factory
        team = training_factory(read, brain)
    else:
        make = {h: factory(brain, **({"hide": h} | chosen(way, options))) for h in (False, True)}
    out = []
    for seed in seeds:
        for name, n in GAMES:
            for j in range(1, n + 1):
                for side in (0, 1):
                    def hook(play, side=side, hide=j % 2 == 1, seed=seed):
                        line = team(seed) if read else make[hide]()
                        if not read:
                            line.seed = seed
                        h = Hook(play, 30 * seconds, *((None, line) if side else (line, None)))
                        return lambda frame, u, w, t: h.step(frame, u, w)
                    out.append((f"exam-{name}-D{j:02d}-{side}-{seed}", name, f"D{j:02d}", side, seed, hook))
    return out


def chosen(way, options=None):
    """The options of player.Player: a way of exam.py, and what --player changes. A style can be a word of apprentice.py."""
    from .exam import WAYS
    out = WAYS[way] | (options or {})
    if isinstance(out.get("style"), str):
        from .apprentice import style
        out["style"] = style(out["style"])
    return out


def whole_starts():
    """40 whole shifts for `shifts`: the ten line-ups of the exam, two openings of openings.py each, from both sides. No exam starts there."""
    from .openings import openings as deck
    decks = {name: deck(name, 2, seed=1) for name in STOCK}
    return [(name, decks[name][j], side) for j in (0, 1) for name in STOCK for side in (0, 1)]


def way_shifts(brain, seeds, seconds=5, way="calm", options=None, kind="way"):
    """The 200 starts of ways.py, for `stick`: our side has a man on his way to a loose puck. Or the 40 whole shifts, for `shifts`.
    brain None: the house player keeps all places."""
    from .player import factory
    from .ways import ways
    from research.teamplay import Shift as Hook
    make, out = brain and factory(brain, **chosen(way, options)), []
    for seed in seeds:
        for j, (name, play, side) in enumerate(ways() if kind == "way" else whole_starts()):
            def hook(play, side=side, seed=seed + 1000 * j):
                if brain is None:
                    return lambda frame, u, w, t: (u, w)
                line = make()
                line.seed = seed
                h = Hook(play, 30 * seconds, *((None, line) if side else (line, None)))
                return lambda frame, u, w, t: h.step(frame, u, w)
            out.append((f"{kind}-{j:03d}-{seed}", name, play, side, seed, hook))
    return out


def trial_shifts(brain, rows, seeds, seconds=16, options=None):
    """Any openings of openings.py, one row for each, as CODEX writes them: opening:seconds:colour:style:seed, like 1v1-G064-7571:16:red:teacher:0."""
    from .apprentice import style
    from .openings import openings as deck
    from .player import factory
    from research.teamplay import Shift as Hook
    book, make, out = {}, factory(brain, **(options or {})), []
    for again in seeds:
        for row in rows:
            code, _, colour, word, seed = row.strip().split(":")
            name, side = code.split("-")[0], int(colour == "blue")
            if name not in book:
                book[name] = {p.id: p for p in deck(name)}
            def hook(play, side=side, word=word, seed=int(seed)):
                line = make()
                line.seed, line.style = seed, style(word)
                h = Hook(play, 30 * seconds, *((None, line) if side else (line, None)))
                return lambda frame, u, w, t: h.step(frame, u, w)
            out.append((f"trial-{code}-{side}-{seed}-{again}", name, book[name][code], side, again, hook))
    return out


def stock_shifts(seeds, seconds=SECONDS):
    """The recorded shifts of research/teamplay/STOCK.md: the house team against the same team with one featured forward."""
    from benchmarks.pond.pond import compile_brain, source
    from phl_brains.ctu import skater
    from research.teamplay import stock
    out = []
    for seed in seeds:
        for name in STOCK:
            other = compile_brain(source("gather" if name == "1v1" else "cradle-lines"))
            for j in range(1, 7):
                for side in (0, 1):
                    def hook(play, side=side, other=other):
                        pair = (compile_brain(source("outlet")), other)
                        p = skater.Pair(play, pair[::-1] if side else pair, 30 * seconds)
                        return lambda frame, u, w, t: p.apply(frame, u, w, t, None)
                    out.append((f"stock-{name}-D{j:02d}-{side}-{seed}", name, f"D{j:02d}", side, seed, hook))
    return out


def who_played(rows, folder, says=print):
    """Which brain (SHA-256), way, player options, seconds and laws stand in these shifts. It stops when they are not the same in all of them."""
    out = {}
    for r in rows:
        for k in ("brain", "way", "player", "hands", "seconds", "laws"):
            if k in r and out.setdefault(k, r[k]) != r[k]:
                raise SystemExit(f"Two kinds of shifts meet in {folder}. {k}: {out[k]} and {r[k]}. Give every brain and every way a folder of its own")
    if old := sum("brain" not in r for r in rows):
        says(f"{old} older shifts in {folder} do not say which brain played them. They are taken as they are")
    return out


def run(jobs, out, laws="new", batch=8, seconds=SECONDS, says=print, who=None):
    """Several shifts side by side. Each one is written down when it is over. who: the brain, the way and the player options, for the results."""
    import torch
    from benchmarks.pond.pond import quick_cross, teams
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    who = (who or {}) | dict(seconds=seconds, laws=laws)
    kept = [json.loads(p.read_text(encoding="utf-8")) for p in (out / (j[0] + ".json") for j in jobs) if p.exists()]
    if kept:
        who_played(kept + [who] * ("brain" in who), out, says)
    for a in range(0, len(jobs), batch):
        some = jobs[a:a + batch]
        if all((out / (j[0] + ".json")).exists() for j in some):        # a batch that was broken off is played again as a whole, with the same dice
            continue
        dice = int(hashlib.sha256(some[0][0].encode()).hexdigest()[:7], 16)     # by the name of its first shift, so a batch does not depend on the others
        rink = slow.Rink(len(some), seed=dice, laws=laws)
        random.seed(dice), np.random.seed(dice)                         # the house player throws these
        with torch.inference_mode(), quick_cross():
            shifts = [Shift(code, name, team, hook, rink, k) for k, ((_, name, code, _, _, hook), team) in enumerate(zip(some, teams(len(some))))]
            open_, u, paths = np.ones(len(some), bool), np.zeros((len(some), 10, 12)), [{} for _ in some]
            for t in range(30 * seconds):
                for k in np.flatnonzero(open_):
                    u[k], paths[k] = shifts[k].ask(t)
                rink.step(u[:, slow.SEATS, :8].reshape(len(some), 2, 4, 8), goalies=u[:, slow.GOALIES], paths=paths)
                for k in np.flatnonzero(open_):
                    shifts[k].write(rink, u[k], t)
                open_ &= rink.goal == 0
                if not open_.any():
                    break
        for (label, name, _, side, seed, _), s in zip(some, shifts):
            np.savez_compressed(out / (label + ".npz"), f=np.stack([v.f for v in s.frames]), b=np.stack([v.b for v in s.frames]).astype("f2"), commands=np.stack(s.commands).astype("f4"))
            r = s.result(side) | dict(name=name, seed=seed) | who
            (out / (label + ".json")).write_text(json.dumps(r, default=float), encoding="utf-8")
            says(f"{label:24s} goal {r['goal']:+d}  shots {r['teams'][side]['shots']}-{r['teams'][1 - side]['shots']}  puck {r['teams'][side]['controlTicks'] / 100:.1f}-{r['teams'][1 - side]['controlTicks'] / 100:.1f} s", flush=True)


HIGH = "blade above 15 cm for the whole half second"


def stick(rows):
    """The counts of issue 18 from the rows of races(). open: no rival within 5 m of the puck when he came within 3 m of it."""
    from research.loose_puck.measure import easy
    yes = lambda some, *keys: sum(all(r[k] is not None for k in keys) for r in some)
    o = [r for r in rows if r["open"]]
    e = [r for r in o if easy(r) and r["frame"] >= 30]                  # the puck low, slow and in front of him, and not in the first second
    out = dict(ways=len(o), both=yes(o, "control", "hit"), hit=yes(o, "hit"), control=yes(o, "control"), kept=sum(r["native_ticks"] >= 10 for r in o), easy=len(e), high=sum(bool(r["high_all"]) for r in e))
    return out | {k: round(float(np.median([r[k] for r in o])), 2) if o else None for k in ("blade_gap", "best_gap", "blade_y", "speed", "puck_speed")}


def share(k, n):
    return f"{k} of {n} ({k / max(1, n):.0%})"


def stick_table(folder, kind="way", others=None, says=print):
    """What the 200 starts or the 40 whole shifts say about a brain, next to run 1's brain and the house player in the same place (stick-reference.json)."""
    name_of = lambda r: f"{r['start']}-{r['side']}"
    if others is None:
        at = HERE / "stick-reference.json"
        others = json.loads(at.read_text(encoding="utf-8")).get(kind, {}) if at.exists() else {}
    some = load(folder, kind)
    by = who_played(some, folder, says)
    if len({r.get("seed") for r in some}) > 1:
        raise SystemExit(f"The shifts in {folder} are of more than one seed. This table takes one, so give every seed a folder of its own")
    rows = {name_of(r): small(r) for r in some}
    known = {"This one": rows} | others
    same = sorted(set.intersection(*(set(v) for v in known.values())))
    if not same:
        raise SystemExit(f"No finished shifts in {folder}")
    minutes = sum(rows[k]["seconds"] for k in same) / 60
    says(f"{len(same)} starts, {minutes:.0f} minutes of play. Ours : theirs where two numbers stand\n\n| | " + " | ".join(known) + " |\n|---|" + "--:|" * len(known))
    lines, out = {}, {}
    for name, v in known.items():
        some = [v[k] for k in same]
        c = stick([q for r in some for q in r["ways"]])
        both = lambda k, digits=0: " : ".join(f"{sum(r[k][s] for r in some):.{digits}f}" for s in (0, 1))
        out[name] = c | {k: [round(float(sum(r[k][s] for r in some)), 2) for s in (0, 1)] for k in ("puck", "shots", "targets", "goals", "passes", "chances")} | dict(starts=len(same), first=[sum(r["first"] == s for r in some) for s in (0, 1)])
        lines[name] = [share(out[name]["first"][0], len(same)), share(out[name]["first"][1], len(same)), str(c["ways"]), share(c["both"], c["ways"]), share(c["hit"], c["ways"]), share(c["control"], c["ways"]), share(c["high"], c["easy"]),
                       f"{c['best_gap']} m", both("puck"), both("shots"), both("targets"), both("goals"), both("passes")]
    for word, *cells in zip(("Our side has the puck first, after a real hit", "The other side has it first", "Open approaches to a loose puck", "**control and a real hit within half a second**", "any hit", "control",
                             "blade above 15 cm for the whole half second", "nearest that the blade came, in the middle", "Puck, s", "Shots", "On target", "Goals", "Passes"), *lines.values()):
        says(f"| {word} | " + " | ".join(cells) + " |")
    out["This one"]["played"] = by
    rng = np.random.default_rng(0)
    pulls = {"puck of our side, s a minute": lambda r: r["puck"][0] * 60 / r["seconds"], "puck of the other side, s a minute": lambda r: r["puck"][1] * 60 / r["seconds"],
             "confirmed pickups a minute": lambda r: sum(q["control"] is not None and q["hit"] is not None for q in r["ways"]) * 60 / r["seconds"]}
    says("\nStart by start, so that the luck of the starts falls out, with the range of 8 in 10:")
    for name, v in others.items():
        for word, pull in pulls.items():
            gap = np.array([pull(rows[k]) - pull(v[k]) for k in same])
            draws = gap[rng.integers(len(gap), size=(4000, len(gap)))].mean(1)
            says(f"* {word}: {gap.mean():+.2f} against {name} ({np.quantile(draws, .1):+.2f} to {np.quantile(draws, .9):+.2f})")
            out[name][word] = [round(float(x), 3) for x in (gap.mean(), np.quantile(draws, .1), np.quantile(draws, .9))]
    return out


def small(r):
    """One short shift, only what the table needs. Ours first."""
    a, b = r["teams"][r["side"]], r["teams"][1 - r["side"]]
    first = [a["first"], b["first"]]
    who = None if first == [None, None] else 0 if first[1] is None or first[0] is not None and first[0] <= first[1] else 1
    keep = "open", "nearest", "ahead", "height", "puck_speed", "frame", "control", "hit", "high_all", "native_ticks", "blade_gap", "best_gap", "blade_y", "speed"
    tidy = lambda v: round(v, 3) if isinstance(v, float) else v
    return dict(first=who, seconds=r["frames"] / 30, ways=[{k: tidy(q[k]) for k in keep} for q in r["races"] if q["us"] and q["open"]], puck=[round(t["controlTicks"] / 100, 2) for t in (a, b)],
                shots=[t["shots"] for t in (a, b)], targets=[t["targets"] for t in (a, b)], goals=[t["gf"] for t in (a, b)], passes=[t["transfers"] for t in (a, b)], chances=[round(t["chances"], 3) for t in (a, b)])


def load(folder, kind):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob(f"{kind}-*.json"))]


# what is counted in the game, and the same in the rink after the correction near the net
SAME = dict(controlTicks="soft_control", shots="soft_shots", targets="soft_targets", transfers="transfers", gf="soft_chances", jam="jam")


class Yardstick:
    """Shifts that were played in the game and in this rink, pair by pair: the 120 recorded ones of house teams (zero.json) and the exams of our brains
    (run1-game.json and so on, made by `book`). known: for every brain its name and the folders with its exam in the rink."""

    def __init__(self, stock, known=()):
        self.game, self.played, self.brains = {}, {}, [str(name) for name, *_ in known]
        for who, file, kind, folders in [("stock", "zero.json", "stock", [stock]), *((str(name), f"{name}-game.json", "exam", folders) for name, *folders in known)]:
            self.game |= {(who, r["lineup"], r["start"], r["side"]): r for r in json.loads((HERE / file).read_text(encoding="utf-8"))}
            for r in (r for folder in folders for r in load(Path(folder), kind)):
                self.played.setdefault((who, r["name"], r["start"], r["side"]), []).append(r)
        self.keys, game = sorted(self.played), self.game
        # pair, side (0 the house team or our brain, 1 the others), number, game or rink
        self.x = np.array([[[(game[k][("mine", "theirs")[s]][q], np.mean([r["teams"][k[3] if s == 0 else 1 - k[3]].get(v, 0) for r in self.played[k]])) for q, v in SAME.items()] for s in (0, 1)] for k in self.keys], float)
        stock = np.array([[k[0] == "stock"] * 2 for k in self.keys])
        ours, house = ~stock & [True, False], np.where(stock, [True, False], [False, True])
        few = np.array([[k[1] in ("4v1", "3v1") and (k[3] if s == 0 else 1 - k[3]) == 1 for s in (0, 1)] for k in self.keys])
        some = np.array([[k[1] in ("4v1", "3v1")] * 2 for k in self.keys])
        self.seats = dict(house=house, hands=~ours & ~house, all=house | ~house, ours=ours | stock, brains=ours, one=few, many=some & ~few) | {
            name: np.array([[k[0] == name, False] for k in self.keys]) for name in self.brains}

    def ratio(self, what, seats, pick=None):
        """Game / rink. seats: whose numbers, a name in self.seats. pick: which pairs, for a draw by whole shifts."""
        x, on = self.x[:, :, list(SAME).index(what)], self.seats[seats]
        x, on = (x, on) if pick is None else (x[pick], on[pick])
        return x[..., 0][on].sum() / max(1e-9, x[..., 1][on].sum())

    def show(self, says, rng):
        words = dict(house="House player", hands="Gather or Cradle Lines") | {b: "Brain of " + b.replace("run", "run ") for b in self.brains} | dict(all="All together", one="The one against 3 or 4")
        says(f"\n{len(self.x)} shifts played in both. Game / rink, the ratio, and its range of 8 in 10 by whole shifts\n\n| | " + " | ".join(words.values()) + " |\n|---|" + "--:|" * len(words))
        picks = rng.integers(len(self.x), size=(1000, len(self.x)))
        for k, word in zip(SAME, ("Puck, s", "Shots", "On target", "Passes", "Goals (rink: from chances)", "Stuck, s")):
            cells, j, unit = [], list(SAME).index(k), 100 if k == "controlTicks" else 1
            for seats in words:
                g, r = (self.x[:, :, j, c][self.seats[seats]].sum() / unit for c in (0, 1))
                q = [self.ratio(k, seats, p) for p in picks]
                cells.append(f"{g:.0f} / {r:.{0 if r > 20 else 1}f} = {g / max(r, 1e-9):.2f} ({np.quantile(q, .1):.2f} to {np.quantile(q, .9):.2f})")
            says(f"| {word} | " + " | ".join(cells) + " |")


BELIEVE = .5                                    # how much of the difference between game and rink in the approaches of the brains before goes into a forecast. The same
#                                                 commands give the same hits in both (703 approaches, 97%), so half of it is taken for luck
WAYS = ("ways", "both", "hit", "control", "easy", "high")
PARTS = {"of them control and a real hit": (1, 0), "of them any hit": (2, 0), "of them control": (3, 0), "blade high for the whole half second, of the easy ones": (5, 4)}
OPEN = "open ways to a loose puck, D01 and D02"


def line(draws, rink, shifts):
    """One line of a forecast. inside: the share of the draws in the range. It is more than 8 in 10 where many draws are the same, above all at zero."""
    low, high = (round(float(np.quantile(draws, q)), 2) for q in (.1, .9))
    inside = np.mean([low <= round(float(d), 2) <= high for d in draws])
    return dict(mean=round(float(np.mean(draws)), 2), middle=round(float(np.median(draws)), 2), low=low, high=high, rink=round(float(rink), 2), shifts=shifts,
                inside=round(float(inside), 3))


def approaches_ahead(rows, yard, rng, n=4000):
    """D01 and D02: how his ways to loose pucks will end in the game. Rink for the new brain, corrected with half of what the brains before him showed, each with the same weight."""
    by, count = {}, lambda r: [stick([q for q in r["races"] if q["us"]])[k] for k in WAYS]
    for r in rows:
        if r["start"] <= "D02" and "races" in r:
            by.setdefault((r["name"], r["start"], r["side"]), []).append(count(r))
    old = {b: {k: [count(r) for r in yard.played.get((b, *k), []) if "races" in r] for k in by} for b in yard.brains}
    keys, before = sorted(by), [b for b in yard.brains if sum(map(bool, old[b].values())) > len(by) / 2]
    if not keys:
        return {}
    odds, back, draws = lambda a, b: np.log((a + .5) / (b - a + .5)), lambda x: 1 / (1 + np.exp(-x)), {k: [] for k in (OPEN, *PARTS)}
    for _ in range(n):
        some, gaps = [keys[i] for i in rng.integers(len(keys), size=len(keys))], []
        new = np.sum([by[k][rng.integers(len(by[k]))] for k in some], 0)
        for b in before:
            there = [k for k in some if old[b][k]]
            was, game = np.sum([old[b][k][rng.integers(len(old[b][k]))] for k in there], 0), np.sum([yard.game[b, *k]["ways"][0] for k in there], 0)
            gaps.append([np.log((game[0] + .5) / (was[0] + .5))] + [odds(game[a], game[b]) - odds(was[a], was[b]) for a, b in PARTS.values()])
        gap = BELIEVE * np.mean(gaps, 0) if gaps else np.zeros(1 + len(PARTS))
        ways = rng.poisson(max(1, new[0] * np.exp(gap[0])))
        draws[OPEN].append(ways)
        for (label, (part, whole)), g in zip(PARTS.items(), gap[1:]):
            of = max(1, ways if whole == 0 else rng.binomial(ways, min(1, new[4] / max(1, new[0]))))
            draws[label].append(rng.binomial(of, back(odds(new[part], new[whole]) + g)) / of)
    total = np.sum([np.mean(by[k], 0) for k in keys], 0)
    rink = {OPEN: total[0]} | {label: total[a] / max(1, total[b]) for label, (a, b) in PARTS.items()}
    return {label: line(d, rink[label], len(keys)) for label, d in draws.items()}


SHIFTS = dict(many=lambda name, start, side: name in ("4v1", "3v1") and side == 0, one=lambda name, start, side: name in ("4v1", "3v1") and side == 1,
              full=lambda name, start, side: name == "5v5", every=lambda name, start, side: True, exam=lambda name, start, side: start <= "D02")
ASKED = [("goals with four or three against one", "many", "gf", {}), ("shots there", "many", "shots", {}),       # what, in which shifts, which number, and how
         ("puck there, s a minute", "many", "controlTicks", dict(per="team", seats="many")),
         ("puck as the one against three or four, s a minute", "one", "controlTicks", dict(per="team", seats="one")),
         ("puck in 5v5, s a minute", "full", "controlTicks", dict(per="team")), ("stuck, s a minute for each skater", "every", "jam", dict(per="man", seats="brains")),
         ("goals for, all shifts", "every", "gf", {}), ("goals against, all shifts", "every", "gf", dict(who=1)),
         ("goals for, D01 and D02", "exam", "gf", {}), ("goals against, D01 and D02", "exam", "gf", dict(who=1)),
         ("shots for, all shifts", "every", "shots", {}), ("shots against, all shifts", "every", "shots", dict(who=1)),
         ("passes for, all shifts", "every", "transfers", {}), ("passes against, all shifts", "every", "transfers", dict(who=1)),
         ("puck for, all shifts, s a minute", "every", "controlTicks", dict(per="team")), ("puck against, all shifts, s a minute", "every", "controlTicks", dict(who=1, per="team"))]


def forecast(folder, stock=None, known=(), n=4000, says=print):
    """What the exam in the game will show: the mean and the range of 8 in 10, after the corrections."""
    from .exam import plan
    yard, rows, rng = Yardstick(stock or folder, known), load(folder, "exam"), np.random.default_rng(0)
    if says:
        yard.show(says, rng)
    by, out = {}, {}
    for r in rows:
        by.setdefault((r["name"], r["start"], r["side"]), []).append(r)
    if missing := [k for k in plan() if k not in by]:
        raise SystemExit(f"No forecast: {len(missing)} of the {len(plan())} places of the exam are missing in {folder}, the first is {missing[0]}")

    def ask(label, some, what, who=0, per=None, seats=None):
        """some: which shifts. who: 0 our brain, 1 the house player against it. per: None counts, "team" or "man" for seconds a minute."""
        keys = [k for k in sorted(by) if some(*k)]
        if not keys:
            return
        side = lambda r: r["side"] if who == 0 else 1 - r["side"]
        men = lambda r: sum(x > 0 for x in r["roles"][5 * side(r):][:4]) if per == "man" else 1
        pull = lambda r, f: float(r["teams"][side(r)].get(f, 0)) / (100 if what == "controlTicks" else 1)
        clock = lambda r: r["frames"] / 1800 * men(r) if per else 0.
        seats = seats or ("all" if what == "gf" else "house" if who else "ours")       # goals are so few that everybody's count
        seats = seats if yard.seats[seats].any() else "ours"                        # the house player gets stuck in another way than a brain that carries the puck, see run 2
        sums = []
        for _ in range(n):
            a = [by[k][rng.integers(len(by[k]))] for k in (keys[i] for i in rng.integers(len(keys), size=len(keys)))]
            wide = yard.ratio(what, seats, rng.integers(len(yard.x), size=len(yard.x))) * np.exp(rng.normal(0, .2))    # a new brain is not a house player
            v = sum(pull(r, SAME[what]) for r in a)
            if not per:                                                 # that no shot fell in the rink does not mean that none can fall
                v += rng.gamma(.5) * (FEW if what == "gf" else 1)
            v *= wide
            sums.append(v / sum(map(clock, a)) if per else rng.poisson(v))
        plain = {"gf": "chances", "controlTicks": "controlTicks", "shots": "shots"}.get(what, what)
        raw = sum(np.mean([pull(r, plain) for r in by[k]]) for k in keys) / (sum(np.mean([clock(r) for r in by[k]]) for k in keys) if per else 1)
        out[label] = line(sums, raw, len(keys))

    for label, which, what, more in ASKED:
        ask(label, SHIFTS[which], what, **more)
    out |= approaches_ahead(rows, yard, rng, n)
    if says:
        says(f"\n{len(rows)} shifts of the brain in the rink\n\n| | Rink alone | Forecast for the game | 8 of 10 |\n|---|--:|--:|--:|")
        for k, v in out.items():
            says(f"| {k} | {v['rink']} | {v['mean']} | {v['low']} to {v['high']} |")
    return dict(lines=out, shifts=len(rows), pairs=len(yard.x), ratio={k: {w: round(float(yard.ratio(k, w)), 3) for w in ("house", "ours", *yard.brains, "brains", "all", "one", "many")} for k in SAME})


def small_tape(ticks):
    """What a pack keeps of the 100 steps a second (tonight.py): the puck, and the last 12 of each skater's 60 numbers."""
    return dict(puck100=ticks[:, :19], touch100=ticks[:, 19:619].reshape(-1, 10, 60)[:, :, 48:])


def raw_ticks(z):
    """The 100 steps a second of a tape. Those of a small tape again in their places: the skaters only as the decisions saw them, zeros between.
    That is enough for the hits. It is not enough for custody at 100 steps a second, which nobody here asks for."""
    if "ticks" in z:
        return z["ticks"]
    n, men = len(z["puck100"]), np.zeros((len(z["puck100"]), 10, 60), "f4")
    men[:, :, 48:] = z["touch100"]
    men[np.cumsum([timing(t) for t in range(len(z["b"]) - 1)]) - 1, :, :48] = z["b"][1:]
    return np.concatenate([z["puck100"], men.reshape(n, 600), np.zeros((n, 4), "f4")], 1)


def book(exam):
    """The exam of a brain in the game, shift by shift, for the yardstick: the numbers of its marks, and its approaches to loose pucks counted like CODEX (research/loose_puck).
    exam: the folder with the marks and the tapes. Each row of `ways` has the numbers of WAYS, first ours, then theirs."""
    from research.loose_puck import arrivals, contacts
    out, marks = [], {p: json.loads(p.read_bytes()) for p in sorted(Path(exam).glob("*-D*-*.json"))}
    if not marks:
        raise SystemExit(f"No marks of an exam in {exam}")
    if len({(m.get("brain"), json.dumps(m.get("way", dict(name="odd")), sort_keys=True)) for m in marks.values()}) > 1:
        raise SystemExit(f"The marks in {exam} are of more than one brain or more than one way, so they are not one exam")
    for p, mark in marks.items():
        with np.load(p.parent / mark["folder"] / "tape.npz", allow_pickle=False) as z:
            f, b, ticks = z["f"], z["b"], raw_ticks(z)
        roles = np.asarray(mark["roles"])
        on, (body, flags, hand) = (roles > 0)[:, None], slow.compact(b)
        rows = list(arrivals.approaches(arrivals.Play("", mark["start"], f[1:, 4:10], body[1:] * on, flags[1:] * on, hand[0], roles, mark["side"], int(mark["goal"]))))
        if rows:
            contacts.add(rows, dict(ticks=ticks, f=f, b=b))
        ways = [stick([q for q in rows if (q["slot"] // 5 == mark["side"]) == us]) for us in (True, False)]
        out.append({k: mark[k] for k in ("lineup", "start", "side", "frames", "mine", "theirs")} | dict(ways=[[c[k] for k in WAYS] for c in ways]))
    return out


def compare(name, says=print):
    """The frozen forecast of a run beside its exam in the game: every number that is still counted, its range, and whether it lay in it."""
    lines, rows = (json.loads((HERE / f).read_text(encoding="utf-8")) for f in (f"forecast-{name}.json", f"{name}-game.json"))
    lines, game, places = lines["lines"], {}, {}
    for label, which, what, more in ASKED:
        some = [r for r in rows if SHIFTS[which](r["lineup"], r["start"], r["side"])]
        places[label] = len(some)
        men = lambda r: min(4, int(r["lineup"].split("v")[r["side"]])) if more["per"] == "man" else 1
        clock = sum(r["frames"] / 1800 * men(r) for r in some) if "per" in more else 1
        game[label] = sum(r[("mine", "theirs")[more.get("who", 0)]][what] for r in some) / (100 if what == "controlTicks" else 1) / max(clock, 1e-9)
    ways = np.sum([r["ways"][0] for r in rows if r["start"] <= "D02"], 0)
    game |= {OPEN: ways[0]} | {label: ways[a] / max(1, ways[b]) for label, (a, b) in PARTS.items()}
    places |= dict.fromkeys((OPEN, *PARTS), sum(r["start"] <= "D02" for r in rows))
    both = [k for k in lines if k in game]
    fits = {k: bool(lines[k]["low"] <= round(float(game[k]), 2) <= lines[k]["high"]) for k in both}
    hope = f", {sum(lines[k]['inside'] for k in both):.1f} were to be expected" if all("inside" in lines[k] for k in both) else ""
    says(f"{len(rows)} shifts in the game. {sum(fits.values())} of {len(both)} numbers in their range of 8 in 10{hope}\n\n"
         "| | Rink alone | Forecast | 8 of 10 | Game | |\n|---|--:|--:|--:|--:|---|")
    for k in both:
        says(f"| {k} | {lines[k]['rink']} | {lines[k]['mean']} | {lines[k]['low']} to {lines[k]['high']} | {round(float(game[k]), 2)} | {'' if fits[k] else '**missed**'} |")
    if gone := [k for k in lines if k not in game]:
        says("\nLeft out, because this file does not count them any more: " + "; ".join(gone))
    if other := [f"{k} ({lines[k]['shifts']} and {places[k]})" for k in both if lines[k]["shifts"] != places[k]]:
        says("\nNot the same number of places in the forecast and in the game, so these lines do not fit together: " + "; ".join(other))
    return {k: round(float(game[k]), 3) for k in both}, fits


def main():
    from .exam import sha
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=("stick", "shifts", "sticktable", "trial", "exam", "stock", "table", "book", "compare"))
    ask.add_argument("--print", action="store_true", dest="show", help="stick and shifts: only the table of what is there")
    ask.add_argument("--brain", type=Path)
    ask.add_argument("--out", type=Path, default=Path("local/foretell"))
    ask.add_argument("--seeds", type=int, nargs="+", default=[1], help="Every seed plays all shifts once. stick and shifts take only one")
    ask.add_argument("--part", help="like 1/4: only this quarter of the shifts")
    ask.add_argument("--jobs", type=int, default=2, help="stick: so many processes at once")
    ask.add_argument("--batch", type=int, default=8)
    ask.add_argument("--laws", default="new", choices=("new",))
    ask.add_argument("--way", default="calm", help="How the brain plays, a name in exam.WAYS. Run 1 played odd, everything after it plays calm")
    ask.add_argument("--only", nargs="*", help="Only these line-ups")
    ask.add_argument("--rows", type=Path, help="trial: a file with one opening:seconds:colour:style:seed in every line")
    ask.add_argument("--player", type=json.loads, help="More options of player.Player as JSON, for example '{\"numb\": true}'")
    ask.add_argument("--read", type=Path, help="exam: CODEX's Read hands play with the brain. The folder with their parts, see research/response/READ.md")
    ask.add_argument("--starts", nargs="*", help="Only these starts, like D01 D02")
    ask.add_argument("--seconds", type=int, help="Length of a shift: 30, and 5 for stick")
    ask.add_argument("--stock", type=Path, help="Folder with the stock shifts, for the table")
    ask.add_argument("--known", nargs="+", action="append", default=[], help="table: a brain that has played its exam in the game, and the folders with that exam in the rink, "
                     "like --known run1 local/run1. Several times, the last run last")
    ask.add_argument("--name", help="book and compare: the run, like run2")
    ask.add_argument("--tapes", type=Path, help="book: the folder with the marks and tapes of the exam")
    a = ask.parse_args()
    if a.what == "sticktable":
        a.what, a.show = "stick", True
    if a.what in ("book", "compare") and not a.name:
        raise SystemExit(f"{a.what} needs --name, like --name run2")
    if a.what == "book" and not a.tapes:
        raise SystemExit("book needs --tapes, the folder with the marks and tapes of the exam")
    if a.what in ("stick", "shifts") and len(a.seeds) > 1:
        raise SystemExit(f"{a.what} takes one seed, because its table compares start by start. Give every seed a call and a folder of its own")
    if a.what == "book":
        rows = book(a.tapes)
        (HERE / f"{a.name}-game.json").write_text("[" + ",\n ".join(json.dumps(r) for r in rows) + "]\n", encoding="utf-8")
        return print(len(rows), "shifts, D01 and D02, ours and theirs:", np.sum([r["ways"] for r in rows if r["start"] <= "D02"], 0).tolist(), WAYS)
    if a.what == "compare":
        return compare(a.name) and None
    if a.what == "table":
        there = who_played(load(a.out, "exam"), a.out).get("brain")
        if there and a.brain and sha(a.brain) != there:
            raise SystemExit(f"{a.brain} is not the brain that played the shifts in {a.out}")
        said = forecast(a.out, a.stock, a.known)
        sums = {p.name: sha(p) for p in (a.brain, Path(slow.__file__), Path(__file__)) if p} | ({"brain": there} if there and not a.brain else {})
        played = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(a.out.glob("exam-*.json")))).hexdigest()
        (a.out / "forecast.json").write_text(json.dumps(said | dict(sha256=sums | {"the shifts in the rink": played}), indent=1) + "\n", encoding="utf-8")
        return
    seconds, kind = a.seconds or (5 if a.what == "stick" else SECONDS), dict(stick="way", shifts="whole").get(a.what)
    if kind and not a.part:
        if not a.show:
            calls = [[sys.executable, "-m", "research.brain.foretell", *sys.argv[1:], "--part", f"{k + 1}/{a.jobs}"] for k in range(a.jobs)]
            if any([p.wait() for p in [subprocess.Popen(c) for c in calls]]):
                raise SystemExit("A part broke off. If it gave no reason above, the same call goes on where it stopped")
        (a.out / f"{a.what}.json").write_text(json.dumps(stick_table(a.out, kind), indent=1) + "\n", encoding="utf-8")
        return
    house = a.what == "stock" or bool(kind) and str(a.brain) in ("None", "house")
    who = dict(brain="house" if house else sha(a.brain), way=None if house or a.what == "trial" else a.way, player={} if house else a.player or {})
    if a.read:
        who["hands"] = "Read"
    if a.what == "trial":
        jobs = trial_shifts(a.brain, a.rows.read_text(encoding="utf-8").split(), a.seeds, a.seconds or 16, a.player)
        return run(jobs, a.out, a.laws, a.batch, a.seconds or 16, who=who)
    jobs = way_shifts(None if house else a.brain, a.seeds, seconds, a.way, a.player, kind) if kind else exam_shifts(a.brain, a.seeds, seconds, a.way, a.player, a.read) if a.what == "exam" else stock_shifts(a.seeds, seconds)
    if a.only:
        jobs = [j for j in jobs if j[1] in a.only]
    if a.starts:
        jobs = [j for j in jobs if j[2] in a.starts]
    i, n = map(int, (a.part or "1/1").split("/"))
    run(jobs[i - 1::n], a.out, a.laws, a.batch, seconds, who=who)


if __name__ == "__main__":
    main()
