"""What will a brain do in the real game? Its exam, played in the slow rink before anybody has seen the game.

    python -m research.brain.foretell exam --brain brain.npz --out local/foretell      the 56 shifts of exam.py, one brain on every place of its side
    python -m research.brain.foretell stock --out local/foretell                       the 120 recorded shifts of house teams, for the yardstick
    python -m research.brain.foretell table --out local/foretell                       what is there so far, with the forecast for the game

--part 1/4 plays a quarter of the shifts, so four calls can share the work. Finished shifts are kept. Needs NumPy and PyTorch, no game and no card.

Two corrections stand in this file before the first brain was played, because we know where the rink is wrong:
* Yardstick. The same house teams have played 120 shifts in the game and in this rink. Every number of the brain is multiplied by game / rink.
* Near the net the rink is too kind. In 468 attacks of 29 December, a skater nearer than 9 m lost the puck twice as fast in the game. So
  a shot or a goal after t seconds with the puck in there counts only exp(-KIND * t), and so does the time with the puck.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from phl_brains.ctu import openings
from phl_brains.ctu.geometry import NET
from phl_brains.ctu.protocol import Frame, angles, timing

from . import slow

KIND, NEARER = .28, 9.                          # more losses per second than in the rink, for a skater nearer than so many metres
SECONDS = 30
STOCK = "1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5"


def mode(name):
    return name if name == "5v5" else name + "-g"


class Shift:
    """One shift with the rules of the exam: the house player moves everybody, and our brain or an entry takes its places."""

    def __init__(self, code, name, team, hook, rink, k):
        play = openings.schedule([code], mode(name))[0]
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
        raw[:, 4:10], raw[:, 11], raw[:, 12:19] = film["path"][:, :6], film["path"][:, 8], spin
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
        jam = stuck(np.stack(self.commands), np.stack([v.b for v in self.frames]), self.play.roles)
        for s in (0, 1):
            teams[s] |= dict(jam=jam[s], chances=sum(float(chance(e["depth"])) for e in events if "onTarget" in e and e["actor"] // 5 == s))
        return dict(start=self.play.id, roles=item["roles"], goal=item["goal"], frames=len(self.commands), side=side, teams=teams,
                    events=[{k: v for k, v in e.items() if isinstance(v, (int, float, str, bool))} for e in events])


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


def exam_shifts(brain, seeds, seconds=SECONDS):
    """The 56 shifts of exam.py. Red has the extra men."""
    from .exam import GAMES
    from .player import factory
    from research.teamplay import Shift as Hook
    make = {h: factory(brain, hide=h) for h in (False, True)}
    out = []
    for seed in seeds:
        for name, n in GAMES:
            for j in range(1, n + 1):
                for side in (0, 1):
                    def hook(play, side=side, hide=j % 2 == 1, seed=seed):
                        line = make[hide]()
                        line.seed = seed
                        h = Hook(play, 30 * seconds, *((None, line) if side else (line, None)))
                        return lambda frame, u, w, t: h.step(frame, u, w)
                    out.append((f"exam-{name}-D{j:02d}-{side}-{seed}", name, f"D{j:02d}", side, seed, hook))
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


def run(jobs, out, laws="new", batch=8, seconds=SECONDS, says=print):
    """Several shifts side by side. Each one is written down when it is over."""
    import torch
    from benchmarks.pond.pond import quick_cross, teams
    torch.set_num_threads(1)
    jobs = [j for j in jobs if not (out / (j[0] + ".json")).exists()]
    out.mkdir(parents=True, exist_ok=True)
    for a in range(0, len(jobs), batch):
        some = jobs[a:a + batch]
        rink = slow.Rink(len(some), seed=some[0][4] * 1000 + a, laws=laws)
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
            r = s.result(side) | dict(name=name, seed=seed, laws=laws)
            (out / (label + ".json")).write_text(json.dumps(r, default=float), encoding="utf-8")
            np.savez_compressed(out / (label + ".npz"), f=np.stack([v.f for v in s.frames]), b=np.stack([v.b for v in s.frames]).astype("f2"), commands=np.stack(s.commands).astype("f4"))
            says(f"{label:24s} goal {r['goal']:+d}  shots {r['teams'][side]['shots']}-{r['teams'][1 - side]['shots']}  puck {r['teams'][side]['controlTicks'] / 100:.1f}-{r['teams'][1 - side]['controlTicks'] / 100:.1f} s", flush=True)


# the same shifts in the game, both teams together: research/teamplay/STOCK.md. Custody in seconds
GAME = {"1v1": (0, 76.62, 0, 10, 4), "2v1": (0, 98.95, 2, 10, 6), "2v2": (1, 93.84, 7, 7, 3), "3v1": (0, 106.83, 4, 8, 5), "3v2": (2, 57.71, 13, 9, 5), "3v3": (1, 97.33, 14, 11, 5),
        "4v1": (0, 109.67, 9, 6, 3), "4v2": (0, 80.65, 25, 8, 4), "4v3": (1, 99.11, 21, 12, 5), "5v5": (1, 87.71, 25, 13, 4)}
COLUMNS = "goals", "controlTicks", "transfers", "shots", "targets"


def load(folder, kind):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob(f"{kind}-*.json"))]


def yardstick(folder, says=print, draws=0, rng=None):
    """Game / rink for custody, passes and shots of the same house teams. draws: that many samples by whole starts, for the ranges."""
    rows, out = load(folder, "stock"), {}
    if says:
        says(f"\n{len(rows)} of 120 stock shifts in the rink. Both teams together, game / rink\n\n| Line-up | Goals | Puck, s | Passes | Shots | On target |\n|---|--:|--:|--:|--:|--:|")
    total = Counter()
    for name in STOCK:
        some = [r for r in rows if r["name"] == name]
        share = len(some) / 12
        c = Counter()
        for r in some:
            for s in (0, 1):
                c.update({k: r["teams"][s].get(k, 0) for k in COLUMNS[1:]})
            c["goals"] += r["goal"] != 0
        g = dict(zip(COLUMNS, (v * share for v in GAME[name])))
        g["controlTicks"] *= 100
        total.update({("game", k): g[k] for k in COLUMNS} | {("rink", k): c[k] for k in COLUMNS})
        if says and some:
            says(f"| {name} | " + " | ".join(f"{g[k] / (100 if k == 'controlTicks' else 1):.0f} / {c[k] / (100 if k == 'controlTicks' else 1):.0f}" for k in COLUMNS) + " |")
    ratio = {k: total["game", k] / max(1, total["rink", k]) for k in COLUMNS}
    if says:
        says("| **all** | " + " | ".join(f"{total['game', k] / (100 if k == 'controlTicks' else 1):.0f} / {total['rink', k] / (100 if k == 'controlTicks' else 1):.0f}" for k in COLUMNS) + " |")
    return ratio, total


def forecast(folder, stock=None, n=4000, says=print):
    """What the exam in the game will show: the mean and the range of 8 in 10, after the two corrections."""
    ratio, total = yardstick(stock or folder, says)
    rows, rng = load(folder, "exam"), np.random.default_rng(0)
    by = {}
    for r in rows:
        by.setdefault((r["name"], r["start"], r["side"]), []).append(r)
    keys = sorted(by)
    out = {}

    def ask(label, some, who, field, per=None, soft=None, poisson=True, scale=None):
        """who: 0 our brain, 1 the others. per: seconds a minute of play for each skater of that side, or None for counts."""
        k = [q for q in keys if q[0] in some[0] and (some[1] is None or q[2] == some[1])]
        if not k:
            return
        pull = lambda r, f: float(r["teams"][r["side"] if who == 0 else 1 - r["side"]].get(f, 0))
        scale = scale or 1
        sums = []
        for _ in range(n):
            a = [by[q][rng.integers(len(by[q]))] for q in k]
            wide = np.exp(rng.normal(0, .2)) * scale                    # the yardstick itself is known to about a fifth
            v = sum(pull(r, soft or field) for r in a) * wide
            minutes = sum(r["frames"] for r in a) / 1800
            men = np.mean([sum(x > 0 for x in r["roles"][5 * (r["side"] if who == 0 else 1 - r["side"]):][:4]) for r in a])
            sums.append(v / minutes / (men if per == "man" else 1) if per else rng.poisson(v) if poisson else v)
        raw = sum(np.mean([pull(r, field) for r in by[q]]) for q in k)
        raw /= (sum(np.mean([r["frames"] for r in by[q]]) for q in k) / 1800 * (men if per == "man" else 1)) if per else 1
        raw /= 100 if field == "controlTicks" else 1
        out[label] = dict(mean=round(float(np.mean(sums)), 2), low=round(float(np.quantile(sums, .1)), 2), high=round(float(np.quantile(sums, .9)), 2), rink=round(float(raw), 2), shifts=len(k))

    many, one, every = (("4v1", "3v1"), 0), (("4v1", "3v1"), 1), (STOCK, None)
    hold = ratio["controlTicks"] / 100
    ask("goals with four or three against one", many, 0, "soft_chances", scale=ratio["shots"])
    ask("shots there", many, 0, "shots", soft="soft_shots", scale=ratio["shots"])
    ask("puck there, s a minute", many, 0, "controlTicks", per="team", soft="soft_control", scale=hold)
    ask("puck as the one against three or four, s a minute", one, 0, "controlTicks", per="team", soft="soft_control", scale=hold)
    ask("puck in 5v5, s a minute", (("5v5",), None), 0, "controlTicks", per="team", soft="soft_control", scale=hold)
    ask("stuck, s a minute for each skater", every, 0, "jam", per="man", scale=1)
    ask("goals for, all shifts", every, 0, "soft_chances", scale=ratio["shots"])
    ask("goals against, all shifts", every, 1, "soft_chances", scale=ratio["shots"])
    ask("shots for, all shifts", every, 0, "shots", soft="soft_shots", scale=ratio["shots"])
    ask("shots against, all shifts", every, 1, "shots", soft="soft_shots", scale=ratio["shots"])
    if says:
        says(f"\n{len(rows)} shifts of the brain in the rink\n\n| | Rink alone | Forecast for the game | 8 of 10 |\n|---|--:|--:|--:|")
        for k, v in out.items():
            says(f"| {k} | {v['rink']} | {v['mean']} | {v['low']} to {v['high']} |")
    return dict(ratio=ratio, lines=out, shifts=len(rows))


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=("exam", "stock", "table"))
    ask.add_argument("--brain", type=Path)
    ask.add_argument("--out", type=Path, default=Path("local/foretell"))
    ask.add_argument("--seeds", type=int, nargs="+", default=[1])
    ask.add_argument("--part", default="1/1")
    ask.add_argument("--batch", type=int, default=8)
    ask.add_argument("--laws", default="new", choices=("new", "old"))
    ask.add_argument("--only", nargs="*", help="Only these line-ups")
    ask.add_argument("--seconds", type=int, default=SECONDS)
    ask.add_argument("--stock", type=Path, help="Folder with the stock shifts, for the table")
    a = ask.parse_args()
    if a.what == "table":
        (a.out / "forecast.json").write_text(json.dumps(forecast(a.out, a.stock), indent=1) + "\n", encoding="utf-8")
        return
    jobs = exam_shifts(a.brain, a.seeds, a.seconds) if a.what == "exam" else stock_shifts(a.seeds, a.seconds)
    if a.only:
        jobs = [j for j in jobs if j[1] in a.only]
    i, n = map(int, a.part.split("/"))
    run(jobs[i - 1::n], a.out, a.laws, a.batch, a.seconds)


if __name__ == "__main__":
    main()
