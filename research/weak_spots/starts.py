"""Nasty starts: moments from real shifts in every line-up, each with one question. Does he get out of it?

    from research.weak_spots import starts
    s = starts.load("go")                                      # a dict for rink.reset, like research/brain/starts.py: puck body flag hand roles, puck3 body3 flag3
    starts.answer("go", shift, side, 0)                        # play on, put the new arrays into an exam.Shift, ask

"We" is the side that is asked. A question looks at a situation by a rule and never at how it ended, so the recorded answers are a fair line to beat.
"""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from phl_brains.ctu.geometry import NET
from research.brain import exam
from research.weak_spots.habits import HZ, joined, off_line, runs

HERE = Path(__file__).resolve().parent
QUESTIONS = {   # name: (seconds to answer, the situation, the question)
    "go": (2, "We have the puck in their half, 12 m or more from the net, and for half a second no rival within 2 m of the straight way to it.",
           "Two seconds later: is the puck 6 m closer, and did they not get it?"),
    "keep": (4, "Our only skater has had the puck for half a second against two, three or four.", "Four seconds later: did none of them get it?"),
    "hunt": (3, "Two, three or four of us, and their only skater has had the puck for half a second.", "Do we get it within three seconds?"),
    "home": (2.5, "We lost the puck in their half and nobody of ours is nearer to our net than the puck.",
             "Within 2.5 seconds: do we have it back, or is one of us within 2 m of its way to our net?"),
    "cover": (1.5, "The puck is in our zone, theirs, and for a third of a second a man of theirs without it stands free within 10 m of our net.",
              "Within 1.5 seconds: do we have the puck, or is one of us within 2 m of that man?"),
    "feed": (2, "We have the puck in their zone, and for a third of a second a mate stands free within 10 m of their net.",
             "Within two seconds: does he get the puck, or do we shoot from under 12 m?"),
    "loose": (2, "Nobody has had the puck for half a second, it is slower than 8 m/s, and one of us is nearer to it than all of them, by a metre or more.",
              "Do we get it within two seconds?"),
    "stuck": (2, "One of us holds a direction key and has moved slower than 1 m/s for a second.", "Two seconds later: is he 3 m away from there?"),
    "behind": (4, "We have the puck behind their goal line.", "Within four seconds: is it on a stick of ours in front of the net, under 15 m away?"),
}
KEEP = 3                                        # starts for each question and line-up in starts.json
FIELDS = "puck", "body", "flag", "hand", "roles", "puck3", "body3", "flag3"


class View:
    """One shift seen by one side, turned so that this side attacks +z"""

    def __init__(self, s, side):
        way, self.roles, self.n = 1 - 2 * side, np.asarray(s.roles), len(s.puck)
        self.ours = [i for i in range(side * 5, side * 5 + 4) if self.roles[i]]
        self.theirs = [i for i in range(5 - side * 5, 9 - side * 5) if self.roles[i]]
        self.p, self.speed = np.asarray(s.puck, float)[:, [0, 2]] * way, np.linalg.norm(np.asarray(s.puck, float)[:, [3, 5]], axis=-1)
        body = np.asarray(s.body, float)
        self.x, self.v, self.keys = body[..., :2] * way, np.linalg.norm(body[..., 2:4], axis=-1), np.asarray(s.flag)[..., 4:6]
        self.own = np.full(self.n, -1)
        for i, a, b in joined(s.puck, s.body, s.flag, s.roles):
            self.own[a:b] = i
        self.we, self.they = np.isin(self.own, self.ours), np.isin(self.own, self.theirs)
        self.net, self.home = np.array([0., NET]), np.array([0., -NET])
        self.far = np.linalg.norm(self.p - self.net, axis=-1)
        self.gap = np.linalg.norm(self.x - self.p[:, None], axis=-1)

    def free(self, man, others):
        return np.linalg.norm(self.x[:, others] - self.x[:, [man]], axis=-1).min(1) > 3

    def at_net(self, man, net):
        inside = self.x[:, man, 1] < NET if net[1] > 0 else self.x[:, man, 1] > -NET
        return (np.linalg.norm(self.x[:, man] - net, axis=-1) < 10) & inside


def situations(v):
    """[(question, sample at which it is asked, slot of the man it is about)]. Only what can be seen up to that sample."""
    out = []

    def ask(name, mask, hold, slot=None):
        for a, b in runs(mask):
            if b - a >= hold:
                k = int(a) + hold - 1
                out.append((name, k, int(v.own[k]) if slot is None else slot))
    if not v.ours or not v.theirs:
        return out
    road = (off_line(v.p, np.broadcast_to(v.net, v.p.shape), v.x[:, v.theirs]) > 2).all(1)
    ask("go", v.we & (v.p[:, 1] > 0) & (v.p[:, 1] < NET) & (v.far >= 12) & road, 15)
    if len(v.ours) == 1 and len(v.theirs) > 1:
        ask("keep", v.we, 15)
    if len(v.theirs) == 1 and len(v.ours) > 1:
        ask("hunt", v.they, 15)
    men, puck = np.linalg.norm(v.x[:, v.ours] - v.home, axis=-1), np.linalg.norm(v.p - v.home, axis=-1)
    last = -1
    for k in range(1, v.n):
        if v.own[k - 1] >= 0:
            last = v.own[k - 1]
        if v.they[k] and last in v.ours and v.p[k, 1] > 0 and not (men[k] < puck[k]).any():
            out.append(("home", k, int(v.own[k])))
    for j in v.theirs:
        ask("cover", v.they & (v.own != j) & (v.p[:, 1] < -15) & v.at_net(j, v.home) & v.free(j, v.ours), 10, j)
    for j in v.ours:
        ask("feed", v.we & (v.own != j) & (v.p[:, 1] > 15) & v.at_net(j, v.net) & v.free(j, v.theirs), 10, j)
        ask("stuck", (v.keys[:, j] != 0).any(-1) & (v.v[:, j] < 1), HZ, j)
    nearer = v.gap[:, v.theirs].min(1) - v.gap[:, v.ours].min(1) > 1
    ask("loose", (v.own < 0) & (v.speed < 8) & nearer & (v.gap[:, v.ours].min(1) < 15), 15, -1)
    ask("behind", v.we & (v.p[:, 1] > NET), 10)
    return out


def verdict(name, v, k, slot=-1):
    """True, False, or None if the shift ends before the answer"""
    end = k + round(QUESTIONS[name][0] * HZ)
    if end >= v.n:
        return None
    w = slice(k + 1, end + 1)
    if name == "go":
        return bool(v.far[k] - v.far[w].min() >= 6 and not v.they[w].any())
    if name == "keep":
        return not v.they[w].any()
    if name in ("hunt", "loose"):
        first = np.flatnonzero(v.we[w] | v.they[w]) if name == "loose" else np.flatnonzero(v.we[w])
        return bool(len(first) and v.we[w][first[0]])
    if name == "home":
        road = (off_line(v.p[w], np.broadcast_to(v.home, v.p[w].shape), v.x[w][:, v.ours]) < 2).any(1)
        return bool(v.we[w].any() or road.any())
    if name == "cover":
        return bool(v.we[w].any() or (np.linalg.norm(v.x[w][:, v.ours] - v.x[w][:, [slot]], axis=-1) < 2).any())
    if name == "feed":
        shot = v.we[k:end] & (v.speed[k + 1:end + 1] > 14) & (v.far[k:end] < 12)
        return bool((v.own[w] == slot).any() or shot.any())
    if name == "stuck":
        return bool(np.linalg.norm(v.x[end, slot] - v.x[k, slot]) >= 3)
    return bool((v.we[w] & (v.p[w][:, 1] < NET) & (v.far[w] < 15)).any())


def answer(name, shift, side, k=0, slot=-1):
    return verdict(name, View(shift, side), k, slot)


def moments(shift, side):
    v = View(shift, side)
    return [(q, k, slot, verdict(q, v, k, slot)) for q, k, slot in situations(v)]


def state(shift, k):
    """The arrays of the contract at sample k, and three samples earlier"""
    out = dict(puck=shift.puck[k], body=shift.body[k], flag=shift.flag[k], puck3=shift.puck[k - 3], body3=shift.body[k - 3], flag3=shift.flag[k - 3])
    return {n: np.round(np.asarray(a, float), 3).tolist() for n, a in out.items()} | dict(hand=np.asarray(shift.hand).tolist(), roles=np.asarray(shift.roles).tolist())


def load(question=None, lineup=None):
    """The starts of starts.json as arrays for rink.reset, plus "side" (who is asked, 0 red 1 blue), "slot", "question", "lineup" and "film" """
    rows = [r for r in json.loads((HERE / "starts.json").read_text(encoding="utf-8"))["starts"] if question in (None, r["question"]) and lineup in (None, r["lineup"])]
    out = {n: np.array([r["state"][n] for r in rows], np.int64 if n == "roles" else np.float32) for n in FIELDS}
    return out | {n: np.array([r[n] for r in rows]) for n in ("side", "slot", "question", "lineup", "film")}


def opening(tape, leg, k, name, mode, slot=0):
    """The same moment for the real game: an opening like D01, with 34 pictures of history. k is the sample of a Shift, one behind the tape"""
    from phl_brains.ctu.openings import Opening
    k += 1
    f, b = tape["f"][k - 33:k + 1, :12].copy(), tape["b"][k - 33:k + 1].copy()
    f[:, 0] = np.arange(-33, 1)
    f[:, [1, 2, 3, 10, 11]], b[..., 46:] = 0, 0
    return Opening(name, "nasty", max(slot, 0), f, b, np.asarray(leg["roles"]), tape["spin"][k].copy(), mode)


# ---- finding them again

def sources(data=Path("local"), fetch=False, names=("stock", "link", "flow", "people")):
    """(source, film, exam.Shift, side, who plays on that side). A shift that is a copy of an earlier one comes only once."""
    from research.weak_spots import habits
    seen = set()
    for source in names:
        made = habits.people() if source == "people" else getattr(habits, source)(Path(data) / source, fetch)
        for film, s, side in made:
            if source == "people":
                yield source, film, s, side, "people"
                continue
            mark = np.asarray(s.puck, "f4").tobytes()
            if mark in seen:
                continue
            seen.add(mark)
            other = "Gather" if source == "flow" or s.lineup == "1v1" and source == "stock" else "Link" if source == "link" else "Cradle Lines"
            yield source, film, s, side, "Flow" if source == "flow" else "house"
            yield source, film, s, 1 - side, other


def count(data=Path("local"), fetch=False, names=("stock", "link", "flow", "people"), seed=19, also=None):
    """Asks every question everywhere. {who: {question: {line-up: [yes, asked]}}} and the chosen starts. also(film, shift, side, who) sees every side too"""
    from research.weak_spots.habits import lineup
    tally, pool = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0]))), defaultdict(list)
    for source, film, s, side, who in sources(data, fetch, names):
        if also:
            also(film, s, side, who)
        for q, k, slot, yes in moments(s, side):
            if yes is None:
                continue
            cell = tally[who][q][lineup(s, side)]
            cell[0], cell[1] = cell[0] + int(yes), cell[1] + 1
            if source in ("stock", "link") and k >= 34:
                pool[q, lineup(s, side)].append(dict(question=q, lineup=lineup(s, side), side=side, slot=slot, film=film, second=round(k / HZ, 2), sample=k, who=who, recorded=yes,
                                                     state=state(s, k)))
    chosen, rng = [], np.random.default_rng(seed)
    for key in sorted(pool):                    # by lot, one from a shift before a second one from the same shift. The recorded answer plays no part
        first, second, films = [], [], set()
        for i in rng.permutation(len(pool[key])):
            r = pool[key][i]
            (second if r["film"] in films else first).append(r)
            films.add(r["film"])
        chosen += (first + second)[:KEEP]
    for i, r in enumerate(chosen, 1):
        r["id"] = f"W{i:03d}"
    return json.loads(json.dumps(tally)), chosen


def tidy(a):
    """Whole numbers without a decimal point, so that the file stays small"""
    return [tidy(x) for x in a] if isinstance(a, list) else int(a) if a == int(a) else a


def write(chosen, path=HERE / "starts.json"):
    lines = []
    for r in chosen:
        r = r | dict(state={n: tidy(a) for n, a in r["state"].items()})
        lines.append(json.dumps({k: r[k] for k in ("id", "question", "lineup", "side", "slot", "film", "second", "sample", "who", "recorded", "state")}, separators=(",", ":")))
    path.write_text('{"format":"phl.nasty.v1","starts":[\n' + ",\n".join(lines) + "\n]}\n")


def show(tally, by=False):
    print(f"{'':14s}" + "".join(f"{q:>14s}" for q in QUESTIONS))
    for who in tally:
        rows = {who: {q: [sum(c[i] for c in tally[who].get(q, {}).values()) for i in (0, 1)] for q in QUESTIONS}}
        if by:
            rows |= {f"  {l}": {q: tally[who].get(q, {}).get(l, [0, 0]) for q in QUESTIONS} for l in sorted({l for q in tally[who].values() for l in q})}
        for name, row in rows.items():
            print(f"{name:14s}" + "".join(f"{f'{y} of {n}' if n else '':>14s}" for y, n in row.values()))
