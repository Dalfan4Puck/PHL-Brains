"""Teach the pass part: rows of rows.py in, research/brain/passer.npz out. PyTorch, three minutes on one processor, five more with --cuts.

    python -m research.pass_moments.learn people.npz choose.npz tapes.npz --out passer.npz [--cuts]

It learns from the games before --unseen (85) and the starts D03 to D05. The later games and the start D06 are only asked. Two nets:
    arrive   he is the next one to touch the puck, for a pass at this speed. 24 cells, half of them dropped at every step
    begin    one small net for every mate, one for the man with the puck: a pass to him begins within the next ten decisions, or none,
             and what the place is worth three seconds later with that pass and without a pass
"""
from argparse import ArgumentParser

import numpy as np
import torch
from torch import nn

from research.brain import passer
from .rows import SOON, read

HIS_UNSEEN = 6                                      # start of the tapes that is only asked
BETA, WIDE, DROP = 6., 48, .2                       # goals per hundred that count a pass e times as much, cells
GROUPS = {"the place on the rink": ("him", [0, 1, 2, 18], "mate", [2, 3, 4, 5, 13]), "rivals at the man with the puck": ("him", [5, 6, 7, 8, 9]),
          "his own puck and body": ("him", [3, 4, 10, 11, 12, 13, 14, 15, 16, 17]), "the free lane": ("how", [4, 5, 6, 8]),
          "room at the mate": ("mate", [14], "how", [7]), "speed and side of the mate": ("mate", [6, 7, 8, 9, 10, 11, 12, 15], "how", [3]),
          "distance of the mate": ("mate", [0, 1], "how", [0, 1, 2])}


def net(*wide):
    return nn.Sequential(*[m for a, b in zip(wide, wide[1:]) for m in (nn.Linear(a, b), nn.ReLU())][:-1])


def go(model, loss, steps, size, pool, lr, weight=None, decay=.01):
    optim, pool = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay), torch.tensor(pool)
    weight = None if weight is None else torch.tensor(weight[pool.numpy()], dtype=torch.float)
    for k in range(steps):
        for g in optim.param_groups:
            g["lr"] = lr * min(1, (k + 1) / 100) * (1 - k / steps) ** .5
        pick = torch.randint(len(pool), (size,)) if weight is None else torch.multinomial(weight, size, replacement=True)
        e = loss(pool[pick])
        optim.zero_grad()
        e.backward()
        optim.step()
    return model.eval()


def surprise(p, y):
    p = np.clip(p, .01, .99)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


class Part(nn.Module):
    """Begin (none, row 0 to 3), the worth of keeping, the worth of a pass to each mate. In tens of goals per hundred."""

    def __init__(self, him, mate, how, d=WIDE):
        super().__init__()
        self.pair, self.alone, self.keep = net(him + mate + how + 2, d, d, d), net(him + 1, d, d), net(2 * d, d, 2)
        self.out, self.drop = nn.Linear(d, 2), nn.Dropout(DROP)

    def forward(self, him, mate, how, top, game, ok):
        x = torch.cat((him[:, None].expand(-1, 4, -1), mate, how, top[..., None], game[:, None, None].expand(-1, 4, 1)), -1)
        v = self.drop(self.pair(x)) * ok[..., None]
        k = self.keep(torch.cat((self.drop(self.alone(torch.cat((him, game[:, None]), 1))), v.max(1).values), 1))
        o = self.out(v)
        return torch.cat((k[:, :1], torch.where(ok, o[..., 0], -30.)), 1), k[:, 1], o[..., 1]


class Lesson:
    def __init__(self, d, steps, unseen=85):
        self.steps = steps
        n = self.n = len(d["ok"])
        self.game = d["source"] >= 1000                                 # our tapes. The others are people's games
        start = np.where(self.game, d["leg"] // 100, 0)
        self.held = np.where(self.game, start == HIS_UNSEEN, d["source"] >= unseen)
        self.learn, self.ok, self.arrived, r = ~self.held, d["ok"], d["arrived"], np.arange(n)
        self.whole = d["source"] * 1000 + d["leg"]                      # one stretch of play
        # What came: the place three seconds later minus the place now, or the goal
        goal = (d["won"] != 0) & (d["left"] <= SOON)
        self.came = 100 * (np.where(goal, d["won"], d["after3"]) - d["now"])
        # The pass that people really made, and the pass that the house player planned
        self.to, wait = d["to"].astype(int), d["wait"].astype(int)
        plan, plan_wait = np.where(d["planned"] > 0, d["plan_to"], -1).astype(int), d["plan_wait"].astype(int)
        self.released = (self.to >= 0) & (wait >= 0) & d["ok"][r, np.maximum(self.to, 0)]
        self.wait, planned = wait, (plan >= 0) & d["ok"][r, np.maximum(plan, 0)]
        # begin: 0 none, 1 to 4 a pass to row 0 to 3 within the next ten decisions. In the middle of a stroke nobody asks (use)
        self.begin, self.use, self.near = np.zeros(n, int), np.ones(n, bool), np.zeros((n, 4), bool)
        people, him = self.released & ~self.game, planned & self.game
        a, b = people & (wait >= 3) & (wait <= 12), him & (plan_wait >= 0) & (plan_wait <= 9)
        self.begin[a], self.begin[b] = self.to[a] + 1, plan[b] + 1
        self.use[(people & ~((wait >= 3) & (wait <= 12))) | (him & (plan_wait < 0) & (plan_wait >= -12))] = False
        self.near[r[people], self.to[people]] = self.near[r[him], plan[him]] = True
        # Our own forward skates in these tapes, too. His passes teach nothing
        own = (d["custom"] == 0) | ~self.game
        self.good = good = np.isfinite(self.came) & own
        # What a pass is worth. People: one that left the stick. The house player: every one that he began, a third of them never leave as wished
        self.passing = np.where(self.game, planned & (plan_wait >= 0) & (plan_wait <= 9), self.released & (wait <= 10)) & good
        self.keeping = np.where(self.game, d["planned"] == 0, True) & ~self.released & good
        self.toward = np.maximum(np.where(self.game, plan, self.to), 0)
        self.ahead = np.where(self.game, plan_wait, wait)
        # Numbers of the same size, by the moments to learn from
        t, there = torch.tensor(self.learn), torch.tensor(d["ok"])
        self.scale, self.x = {}, {}
        for k in ("him", "mate", "how"):
            x = torch.tensor(d[k])
            mine = x[t] if k == "him" else x[t[:, None] & there].reshape(-1, x.shape[-1])
            m, s = mine.mean(0), mine.std(0).clamp(min=.05)
            self.scale |= {f"{k}_mean": m, f"{k}_size": s}
            self.x[k] = ((x - m) / s).clamp(-4, 4)
        self.flag, self.there = torch.tensor(self.game.astype("f4")), there
        self.fold = np.where(self.game, d["leg"] % 100, d["source"]).astype(int) % 4       # by whole games
        self.arrival(d["speed"], own)

    def arrival(self, speed, own):
        """The first net. Every game to learn from is judged by one that has not seen it: a bigger net learned the 84 games by heart."""
        rows = np.flatnonzero(self.released & (self.wait <= 10) & own)
        s, k, paces = speed[rows], torch.arange(len(rows)), passer.PACES
        a = np.clip(np.searchsorted(paces, s) - 1, 0, 4)
        f = torch.tensor(np.clip((s - paces[a]) / (paces[a + 1] - paces[a]), 0, 1).astype("f4"))[:, None]
        how = self.x["how"][rows, self.to[rows]]
        x = torch.cat((self.x["him"][rows], self.x["mate"][rows, self.to[rows]], how[k, a] * (1 - f) + how[k, a + 1] * f, self.flag[rows][:, None]), 1)
        y, learn, weight, fold = torch.tensor(self.arrived[rows]), self.learn[rows], np.where(self.game[rows], 4., 1.), self.fold[rows]

        def teach(mask):
            m = nn.Sequential(nn.Dropout(.15), nn.Linear(x.shape[1], 24), nn.ReLU(), nn.Dropout(.5), nn.Linear(24, 1))
            loss = lambda j: nn.functional.binary_cross_entropy_with_logits(m(x[j])[:, 0], y[j])
            return go(m, loss, min(self.steps, 700), 512, np.flatnonzero(mask), 4e-3, weight, .1)

        self.arrive = teach(learn)
        others = [teach(learn & (fold != k)) for k in range(4)]
        with torch.no_grad():
            p = np.stack([m(x)[:, 0].sigmoid().numpy() for m in (*others, self.arrive)])[np.where(learn, fold, 4), np.arange(len(rows))]
            for name, w in (("people, each game unseen", ~self.game[rows]), ("the house player, each unseen", self.game[rows])):
                if w.sum() > 20:
                    q, z = p[w], y.numpy()[w]
                    better = 100 * (1 - surprise(q, z) / surprise(np.full(len(z), z.mean()), z))
                    quarters = " ".join(f"{q[c].mean():.2f}/{z[c].mean():.2f}" for c in np.array_split(np.argsort(q), 4))
                    print(f"arrives, {name}: {better:+.1f}% less surprise than their average, says/is {quarters}", flush=True)
            sure, wide = torch.zeros(self.n, 4, len(paces)), lambda q: q[:, None].expand(-1, 4, -1)
            for k, m in enumerate((*others, self.arrive)):
                i = torch.tensor(np.flatnonzero(self.learn & (self.fold == k) if k < 4 else self.held))
                for c in range(len(paces)):
                    sure[i, :, c] = m(torch.cat((wide(self.x["him"][i]), self.x["mate"][i], self.x["how"][i][:, :, c], wide(self.flag[i][:, None])), -1))[..., 0]
        best = sure.argmax(-1)
        self.x["how"] = self.x["how"][np.arange(self.n)[:, None], np.arange(4)[None], best]       # from here on only the best speed
        self.x["top"] = sure.max(-1).values

    def ask(self, m, j, cut=()):
        x = {k: self.x[k][j] for k in self.x}
        for k, numbers in zip(cut[::2], cut[1::2]):
            x[k] = x[k].clone()
            x[k][..., numbers] = 0
        return m(x["him"], x["mate"], x["how"], x["top"], self.flag[j], self.there[j])

    def teach(self, counts=None, cut=(), steps=None, worth=True):
        """The second net. counts: how much the choice in each moment counts."""
        torch.manual_seed(1)
        m = Part(*(self.x[k].shape[-1] for k in ("him", "mate", "how")))
        begin, use, to = torch.tensor(self.begin), torch.tensor(self.use), torch.tensor(self.toward)
        came = torch.tensor(np.nan_to_num(self.came) / 10, dtype=torch.float)
        passing, keeping = torch.tensor(self.passing), torch.tensor(self.keeping)
        counts = torch.ones(self.n) if counts is None else torch.tensor(counts, dtype=torch.float)

        def loss(j):
            b, k, v = self.ask(m, j, cut)
            e = (nn.functional.cross_entropy(b, begin[j], reduction="none") * use[j] * counts[j]).mean()
            if worth:
                e = e + .02 * ((k - came[j]) ** 2 * keeping[j]).mean() + .2 * ((v.gather(1, to[j][:, None])[:, 0] - came[j]) ** 2 * passing[j]).mean()
            return e
        return go(m, loss, steps or self.steps, 2048, np.flatnonzero(self.learn & self.ok.any(1)), 2e-3, np.where(self.game, 3., 1.))

    def say(self, m, cut=()):
        """begin n, 5, the worth of keeping n, and of a pass to each mate n, 4."""
        with torch.no_grad():
            b, k, v = (torch.cat(q) for q in zip(*(self.ask(m, torch.arange(c, min(c + 20000, self.n)), cut) for c in range(0, self.n, 20000))))
        return b.softmax(1).numpy(), 10 * k.numpy(), np.where(self.ok, 10 * v.numpy(), 0)

    def hits(self, p, name):
        """A die thrown by his chance: how often does a pass to this mate really begin within half a second? And in any moment, by luck?"""
        for who, w in (("people", self.held & ~self.game & self.use), ("house player", self.held & self.game)):
            w = w & self.ok.any(1)
            q, near = p[w][:, 1:], self.near[w]
            if q.sum() > 0:
                hit, luck, one, any_ = (q * near).sum() / q.sum(), near[self.ok[w]].mean(), (q.sum(1) * near.any(1)).sum() / q.sum(), near.any(1).mean()
                print(f"{name}, {who}: to this mate {hit:.1%}, by luck {luck:.1%}, {hit / luck:.1f} times | to anybody {one:.0%}, {any_:.0%}, {one / any_:.1f} times", flush=True)

    def brought(self, p, usual, name):
        """The passes that were made in unseen games: what they brought beyond the usual there, all of them and by his chance. Drawn by whole stretches."""
        rng = np.random.default_rng(0)
        for who, w in (("people", ~self.game), ("house player", self.game)):
            i = np.flatnonzero(self.held & self.passing & w & (self.ahead >= np.where(self.game, 0, 3)))
            if len(i) > 8:
                more, chance, ids = self.came[i] - usual[i], p[i, self.toward[i] + 1], np.unique(self.whole[i])
                diff = lambda t: (chance[t] * more[t]).sum() / chance[t].sum() - more[t].mean()
                draws = [diff(np.concatenate([np.flatnonzero(self.whole[i] == q) for q in rng.choice(ids, len(ids))])) for _ in range(400)]
                print(f"  {name}, {who}: all {len(i)} rows {more.mean():+.1f}, by his chance {diff(slice(None)) + more.mean():+.1f}, "
                      f"more by {diff(slice(None)):+.1f} [{np.quantile(draws, .05):+.1f}, {np.quantile(draws, .95):+.1f}] goals per hundred", flush=True)


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--out")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--unseen", type=int, default=85)
    p.add_argument("--cuts", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = Lesson(read(a.files), a.steps, a.unseen)
    print(f"{x.n} moments, {x.learn.sum()} to learn from", flush=True)
    m = x.teach()
    begin, keep, there = x.say(m)
    usual = begin[:, 0] * keep + (begin[:, 1:] * there).sum(1)
    x.hits(begin, "as they do")
    x.brought(begin, usual, "as they do")
    # A pass after which things went better than usual counts more, up to five times
    counts = np.clip(np.exp(np.clip(np.where(x.good, x.came - usual, 0) / BETA, -4, 2)), .05, 5)
    m = x.teach(counts)
    begin, keep, there = x.say(m)
    x.hits(begin, "what paid counts more")
    x.brought(begin, usual, "what paid counts more")
    begin[:, 1:] *= there > keep[:, None]
    x.hits(begin, "and only where it says gain")
    x.brought(begin, usual, "and only where it says gain")
    if a.out:
        pack = dict(x.scale)
        for name, part in (("arrive", x.arrive), ("pair", m.pair), ("alone", m.alone), ("keep", m.keep), ("out", [m.out])):
            for k, q in enumerate(q for q in part if isinstance(q, nn.Linear)):
                pack |= {f"{name}_{k}_w": q.weight.detach(), f"{name}_{k}_b": q.bias.detach()}
        np.savez_compressed(a.out, **{k: np.asarray(v, "f4") for k, v in pack.items()})
    if a.cuts:                                                      # how much is lost when it cannot see something
        steps = min(a.steps, 1500)
        for name, cut in {"nothing": (), **GROUPS}.items():
            x.hits(x.say(x.teach(None, cut, steps, False), cut)[0], f"without {name}")


if __name__ == "__main__":
    main()
