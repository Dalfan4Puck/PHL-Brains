"""A counting model of a shift: what would each repair be worth?

A shift is a chain of spells. For every kind of spell (whose puck, how far from the net, is the other one beaten?) the films show how long it
lasted, whether a shot came and what followed. The model starts with the real openings and lets that chain run for 30 seconds. It goes
backwards in time, so nothing is drawn by lot. A shot counts as much as its chance by distance. A repair changes one link and leaves the rest.
"""
from collections import defaultdict

import numpy as np

from research.shift_ledger.ledger import NET

ZONES = 8, 16, 28, 45, 62                       # metres from the attacked net. The ice behind the goal line is a zone of its own
CLOSE = 4.0                                     # metres. A defender between puck and net who is farther away than this does not disturb
STEP, LONG = 0.2, 30.0                          # seconds
KEPT = 24                                       # a spell cut off by the horn borrows at most so many endings from others


class Model:
    """The spells of one group. "helpers" are spells of other players that count less, for kinds of spells that the group hardly knows."""

    def __init__(self, shifts, chance, helpers=(), weight=0.1, zones=ZONES, step=STEP):
        self.chance, self.zones, self.step, self.T = chance, zones, step, int(LONG / step)
        self.half = 3 * (len(zones) + 2)
        self.names = sorted({h["start"] for h in shifts})
        extra = sorted({h["start"] for h in helpers})
        self.home = {n: i for i, n in enumerate(self.names)} | {"+" + n: len(self.names) + i for i, n in enumerate(extra)}
        self.rows = []
        for own, group in ((True, shifts), (False, helpers)):
            for h in group:
                for r in h["rows"]:
                    self.rows.append(r | dict(own=own, w=1.0 if own else weight, g=self.home[("" if own else "+") + h["start"]], length=h["seconds"]))
        self.first = [r for r in self.rows if r["own"] and r["last"] is None]
        self.follow()

    def zone(self, x, out):
        return 0 if out <= 0 else 1 + int(np.digitize(np.hypot(x, out), self.zones))

    def kind(self, who, x, out, behind, rival):
        """Number of a kind of spell. Modulo 3: the other one is beaten (0), goal side and near (1), goal side and far away (2)."""
        return (0 if who == "us" else self.half) + 3 * self.zone(x, out) + (0 if behind > 0 else 1 if rival < CLOSE else 2)

    def begin(self, r):
        return self.kind(r["who"], r["x0"], r["out0"], r["behind"], r["rival"])

    def follow(self):
        """What came after each spell: (weight, seconds, kind of the next spell, that spell). After the horn or a goal it is borrowed."""
        pool = defaultdict(list)
        for r in self.rows:
            r["end"] = r["shot"] if r["ended"] == "shot" else r["to"]
            r["dur"], r["links"] = r["end"] - r["from"], None
            q = r["next"]
            if q is not None:
                r["links"] = [(1.0, max(q["from"] - r["end"], 0.0), self.begin(q), q)]
                pool[r["who"], r["ended"]].append(r["links"][0][1:])
        for r in self.rows:
            if r["links"] is None and r["ended"] == "end":
                r["links"] = [(1.0, 0.0, self.kind(r["who"], r["x1"], r["out1"], r["left"], r["body"]), None)]
            elif r["links"] is None:
                ends = pool[r["who"], r["ended"]]
                q = ends if r["goal"] else [z for z in ends if z[0] >= r["length"] - r["end"]]
                q = sorted(q, key=lambda z: z[0])[::len(q) // KEPT + 1]
                r["links"] = [(1 / len(q), *z) for z in q] if q else [(1.0, 2 * LONG, 0, None)]

    def table(self, change=None, gain=1.0):
        """Flat arrays, one line per spell and possible follower. change(r, lines) may return other lines."""
        out = []
        for r in self.rows:
            us = r["who"] == "us"
            p = min(float(self.chance(r["d"])) * (gain if us else 1.0), 1.0) if r["d"] is not None else 1.0 if r["goal"] else 0.0
            side = us if r["goal"] != -1 else not us
            lines = [(w, r["dur"], p, r["dur"] + t, n) for w, t, n, _ in r["links"]]
            for w, t1, p1, t2, n in (change and change(r, lines)) or lines:
                out.append((self.begin(r), w * r["w"], r["g"], t1, p1, side, t2, n))
        out.sort(key=lambda z: z[0])
        return [np.array(v) for v in zip(*out)]

    def draws(self, count, seed):
        """The first column is what happened. The others draw the starts again, for the group and for the helpers."""
        rng, n = np.random.default_rng(seed), len(self.names)
        out = [np.ones(len(self.home))]
        for _ in range(count):
            a, b = np.bincount(rng.integers(0, n, n), minlength=n), np.ones(len(self.home) - n)
            if len(b):
                b = np.bincount(rng.integers(0, len(b), len(b)), minlength=len(b))
            out.append(np.r_[a, b])
        return np.array(out, float).T

    def solve(self, draw, change=None, gain=1.0):
        """Goals per 100 shifts for us and for them, one column per draw, and the worth of every kind of spell at every time."""
        s, w, g, t1, p, side, t2, n = self.table(change, gain)
        kinds, edge = np.unique(s, return_index=True)
        w = w[:, None] * draw[g]
        total = np.add.reduceat(w, edge, axis=0)
        w /= np.where(total > 0, total, 1)[np.searchsorted(kinds, s)]
        n1, n2 = np.rint(t1 / self.step).astype(int), np.maximum(np.rint(t2 / self.step).astype(int), 1)
        V = np.zeros((2, self.T + 1, 2 * self.half, draw.shape[1]))
        for t in range(self.T - 1, -1, -1):
            hit = np.where(t + n1 <= self.T, p, 0.0)
            later = np.minimum(t + n2, self.T)          # the last line stays zero: the shift is over
            for i, mine in enumerate((side, ~side)):
                V[i, t, kinds] = np.add.reduceat(w * ((hit * mine)[:, None] + (1 - hit)[:, None] * V[i, later, n]), edge, axis=0)
        k = np.minimum(np.rint(np.array([r["from"] for r in self.first]) / self.step).astype(int), self.T)
        share = draw[[r["g"] for r in self.first]]
        begin = [self.begin(r) for r in self.first]
        return np.array([(V[i, k, begin] * share).sum(0) / share.sum(0) for i in (0, 1)]) * 100, V

    # The repairs. Each returns new lines for a spell, or None to leave it alone.

    def keep(self, how, share):
        """He does not lose it this way in so many of the cases. The puck stays with him where he lost it."""
        def f(r, lines):
            if r["who"] == "us" and r["ended"] == how:
                still = self.kind("us", r["x1"], r["out1"], r["left"], r["body"])
                return [(share, *lines[0][1:3], r["dur"], still)] + [(w * (1 - share), *z) for w, *z in lines]
        return f

    def shoot(self, front=None, reach=None, value=1.0):
        """Every carry in front of the net (or at this distance, from any side) ends in a shot, with the chance of that place times "value"."""
        after = [(r["w"] * w, t, n) for r in self.rows if r["who"] == "us" and r["ended"] == "shot" and r["d"] < 16 for w, t, n, _ in r["links"]]
        total = sum(z[0] for z in after)

        def f(r, lines):
            if r["who"] != "us" or r["shot"] is not None or r["goal"]:
                return None
            if front and r["best"] is not None and r["best"] <= front:
                p = float(self.chance(r["best"])) * value
            elif reach and r["near"] <= reach:
                p = float(self.chance(reach)) * value
            else:
                return None
            return [(w / total, r["dur"], p, r["dur"] + t, n) for w, t, n in after]
        return f

    def goalside(self, share=1.0, near=False):
        """He is between the puck and our net when they get it, as near or as far away as he is when he does get there. With "near" he is
        always within four metres, also when he stood goal side but far away."""
        seen = defaultdict(float)
        for r in self.rows:
            if r["who"] == "them":
                seen[self.begin(r)] += r["w"]

        def f(r, lines):
            out = []
            for w, t1, p, t2, n in lines:
                zone, now = n - n % 3, n % 3
                a, b = (1, 0) if near else (seen[zone + 1], seen[zone + 2])
                if n >= self.half and now != 1 and (near or now == 0) and a + b:
                    out += [(w * share * a / (a + b), t1, p, t2, zone + 1), (w * share * b / (a + b), t1, p, t2, zone + 2), (w * (1 - share), t1, p, t2, n)]
                else:
                    out.append((w, t1, p, t2, n))
            return out
        return f

    def win(self, which, share):
        """So many of the loose pucks that they get, in the cases that "which" names, are ours instead, with him close behind."""
        def f(r, lines):
            out = []
            for (w, t1, p, t2, n), (_, t, _, q) in zip(lines, r["links"]):
                if q is not None and q["who"] == "them" and which(r, q, t):
                    ours = self.kind("us", q["x0"], 2 * NET - q["out0"], -1.0, 1.0)
                    out += [(w * share, t1, p, t2, ours), (w * (1 - share), t1, p, t2, n)]
                else:
                    out.append((w, t1, p, t2, n))
            return out
        return f

    def near_only(self, far):
        """No shots from farther away than this. He keeps the puck instead."""
        def f(r, lines):
            if r["who"] == "us" and r["d"] is not None and r["d"] > far:
                return [(1.0, r["dur"], 0.0, r["dur"], self.kind("us", r["x"], r["out"], r["late"], r["close"]))]
        return f

    @staticmethod
    def both(*parts):
        """Several repairs at once. The first one that fits a spell counts."""
        return lambda r, lines: next((z for z in (f(r, lines) for f in parts) if z is not None), None)


def race(r, q, t):
    """A loose puck that either could reach: at least 0.3 s loose, not taken off the blade, their ways differ by less than 3 m."""
    return t >= 0.3 and r["ended"] != "taken" and r["mine"] is not None and abs(r["mine"] - r["his"]) < 3


def our_net(r, q, t):
    """They pick up a loose puck in front of our net, within 16 m."""
    return t >= 0.3 and q["out0"] > 0 and q["d0"] < 16


def their_net(r, q, t):
    """The same place in front of their net: they clear a puck that we could have shot."""
    out = 2 * NET - q["out0"]
    return t >= 0.3 and out > 0 and np.hypot(q["x0"], out) < 16
