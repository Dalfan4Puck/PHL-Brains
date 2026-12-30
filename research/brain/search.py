"""The rink as a teacher: it tries out many orders for one skater, looks a second ahead, and keeps the best. No reward has to be guessed.

    s = Search(make, 64, tries=128)                 for 64 rinks at a time. make(n, device, seed) gives a rink like rink.py
    plan = s(rink, ask, who, others)                the plan for the next `every` decisions of skater `who` in every rink
    order(rink, who, plan)                          his orders by this plan in this moment: n, 8

rink    the rinks that are really played. Nothing in them is changed
ask     the question, for instance selfplay.Loose. What it says decides what is best
who     n, the slot of the skater who is searched for
others  n, 2, 4, 8: the orders that everybody else keeps while he tries

The house player follows rules. This one knows no rule about hockey, only the laws of the rink and the question. What it finds is written down as
lessons for the brain (`gather`), with the brain's own shifts as the moments, so that the brain learns what to do where it really gets to.

    python -m research.brain.search --brain PUPIL.npz --rival FIRST.npz --out FOLDER

does all of it: the quiz on starts that no lesson has seen, two rounds of lessons, the quiz again, a control and the gate. About 25 minutes on one
processor. It stops by itself. After a stop the same command goes on with the next step. PUPIL has learned with the hidden stick (net.py, numb).
"""

import torch

from .selfplay import HZ, SKATERS

EACH, LEARN = 1024, 120.                            # starts for every line-up, seconds of learning in a round
NIGHT = 1., 0., 0., 1.                              # how the loop plays (apprentice.py): the calm way, but always the likeliest angle of the stick
STEADY = .5, 1., 1., .5                             # half the randomness for the keys and the wrist, on top of that

FEET = [(s, d, f, 0, b) for s in (-1, 0, 1) for d, f, b in ((1, 0, 0), (1, 1, 0), (0, 0, 0), (0, 0, 1), (-1, 0, 0))]


def stick(rink, who, off, lead):
    """The pitch and yaw that put his blade on the ice beside the place where the puck will be after `lead` seconds."""
    from .rink import AHEAD, LENGTH, OFF, TOP, apply, axes
    n, puck, s = torch.arange(len(who), device=who.device), rink.puck, rink.s
    x, z, _, _, yaw, _, ahead, aside = s["place"][n, :, who].unbind(-1)
    to = puck[:, :3] + lead[:, None] * puck[:, 3:] * puck.new_tensor((1., 0., 1.))
    to = to + torch.stack((off[:, 0], 0 * off[:, 0], off[:, 1]), -1)
    right, up, front = apply(axes(yaw, ahead, aside), to - torch.stack((x, s["height"][n, who], z), -1)).unbind(-1)
    pitch = torch.rad2deg(torch.asin(((TOP - up) / LENGTH).clamp(-1, 1)))
    turn = torch.rad2deg(torch.atan2(right + s["hand"][n, who] * OFF, front - AHEAD))
    return torch.stack((pitch.clamp(-25, 80), turn.clamp(-92.5, 92.5)), -1)


def nearest(rink, side):
    """The slot of the skater of this side who is nearest to the puck."""
    slot = torch.arange(10, device=side.device)
    gap = (rink.body[..., :2] - rink.puck[:, None, [0, 2]]).norm(dim=-1)
    return torch.where((slot // 5 == side[:, None]) & (slot % 5 != 4) & (rink.roles > 0), gap, 999.).argmin(1)


def order(rink, who, plan):
    """The orders by a plan of Search: his feet, the roll of his wrist, and the stick to where the puck is now."""
    feet, off, lead, roll = plan
    return torch.cat((feet, roll[:, None], stick(rink, who, off, lead)), -1)


class Search:
    FAR = 12.                                       # who is so many metres from the puck stands still in the tries. That halves the work
    PARTS = 3                                       # his feet may do three different things in the time ahead
    METRE = .1                                      # what a metre nearer to the puck is worth. To have the puck is worth 1 to 2

    def __init__(self, make, n, tries=128, ahead=27, every=3, seed=0, device="cpu"):
        self.n, self.tries, self.ahead, self.every, self.device = n, tries, ahead, every, device
        self.rink, self.rng = make(n * tries, device, seed + 1), torch.Generator(device).manual_seed(seed)
        self.feet = torch.tensor(FEET, dtype=torch.float32, device=device)
        self.last = None

    def forget(self, over):
        """These rinks begin something new, their last plan is worth nothing."""
        if self.last is not None:
            self.fresh = self.fresh | over

    def plans(self, main, who):
        n, K, g, dev = self.n, self.tries, self.rng, self.device
        rows = torch.arange(n, device=dev)
        rand = lambda *s: torch.rand(*s, generator=g, device=dev)
        # half of the tries turn towards the puck, with the key that does it, the others do anything
        b = main.body[rows, who]
        to = main.puck[:, [0, 2]] + .3 * main.puck[:, [3, 5]] - b[:, :2]
        turn = torch.atan2(to[:, 0] * b[:, 5] - to[:, 1] * b[:, 4], (to * b[:, 4:6]).sum(-1))
        key = torch.where(turn.abs() < .12, 0, turn.sign()).long() + 1
        feet = torch.randint(len(FEET), (n, K, self.PARTS), generator=g, device=dev)
        feet[:, ::2, 0] = key[:, None] * 5 + feet[:, ::2, 0] % 5
        off, lead = .3 * torch.randn(n, K, 2, generator=g, device=dev), .2 * rand(n, K)
        roll = torch.randint(-1, 2, (n, K), generator=g, device=dev).float()
        if self.last is not None:                   # a third are the last plan with small changes, the first one is the last plan itself
            k = K // 3
            old = [x[:, None].expand(n, k, *x.shape[1:]) for x in self.last]
            use = ~self.fresh[:, None]
            near = torch.where(rand(n, k, self.PARTS) < .3, feet[:, :k], old[0]), old[1] + .1 * torch.randn(n, k, 2, generator=g, device=dev), \
                (old[2] + .04 * torch.randn(n, k, generator=g, device=dev)).clamp(0, .3), old[3]
            for new, x, same in zip((feet, off, lead, roll), near, old):
                x = x.clone()
                x[:, 0] = same[:, 0]
                new[:, :k] = torch.where(use.view(n, 1, *[1] * (new.dim() - 2)), x, new[:, :k])
        return feet, off, lead, roll

    def worth(self, main, ask, who, others, keys, off, lead, roll):
        """Plays all tries to their end and says how good each was: n, K. keys: n K, parts of the time ahead, 5. off, lead, roll: n K."""
        n, K, r, dev = self.n, self.tries, self.rink, self.device
        rows = torch.arange(n, device=dev)
        r.row.copy_(main.row.repeat_interleave(K, 0))
        r.t = main.t                                # the length of a decision follows a clock of its own
        far = (main.body[..., :2] - main.puck[:, None, [0, 2]]).norm(dim=-1) > self.FAR
        r.s["here"][:] = r.s["here"] * ~(far.index_put((rows, who), far.new_tensor(False)).repeat_interleave(K, 0))
        q = type(ask)(n * K, dev)
        for k, v in vars(ask).items():
            if torch.is_tensor(v) and v.dim() and len(v) == n:
                setattr(q, k, v.repeat_interleave(K, 0))
        w, i = who.repeat_interleave(K), torch.arange(n * K, device=dev)
        side, seat, orders = w // 5, w % 5, others.repeat_interleave(K, 0)
        got, worth = torch.zeros(n * K, dtype=torch.bool, device=dev), torch.zeros(n * K, device=dev)
        best = torch.full((n * K,), 9., device=dev)
        for h in range(self.ahead):
            orders[i, side, seat] = torch.cat((keys[:, h * keys.shape[1] // self.ahead], roll[:, None], stick(r, w, off, lead)), -1)
            r.step(orders)
            said = q(r) * (1 - 2 * side)            # goals pay nothing: in this rink they come through the mesh and from far away (CLAUDE-DOUBTER)
            worth += torch.where((said != 0) & ~got, said * (2. - h / self.ahead), 0.)
            got |= said != 0
            b = r.body[i, w]
            miss = (b[:, 7:10] - r.puck[:, :3]).norm(dim=-1) + .04 * (b[:, 2:4] - r.puck[:, [3, 5]]).norm(dim=-1)
            best = torch.minimum(best, miss)
        run = q.run[i, side * 4 + seat].float() / q.held
        # nobody has it yet: near is good, control that has begun is better, and from far away every metre counts a little
        return (worth + torch.where(got, 0., .3 * torch.exp(-best) + .5 * torch.exp(-miss) + .7 * run - self.METRE * miss.clamp(max=9.))).view(n, K)

    @torch.no_grad()
    def __call__(self, main, ask, who, others):
        n, dev = self.n, self.device
        rows, plan = torch.arange(n, device=dev), self.plans(main, who)
        feet, off, lead, roll = (x.flatten(0, 1) for x in plan)
        worth = self.worth(main, ask, who, others, self.feet[feet], off, lead, roll)
        pick = worth.argmax(1)
        self.last, self.fresh = [x[rows, pick].clone() for x in plan], torch.zeros(n, dtype=torch.bool, device=dev)
        self.sure = worth[rows, pick]
        # what the good tries have in common. The best one alone is partly luck, and a pupil who learns luck learns a wide, shaky hand
        w = (worth / .1).softmax(1)
        vote = lambda x, size: torch.zeros(n, size, device=dev).scatter_add_(1, x, w).argmax(1)
        feet, off, lead, roll = plan
        common = vote(feet[..., 0], len(FEET)), (w[..., None] * off).sum(1), (w * lead).sum(1), vote(roll.long() + 1, 3).float() - 1
        self.common = self.feet[common[0]], *common[1:]
        return self.feet[self.last[0][:, 0]], *self.last[1:]

    KEYS, OWN, FLOOR, SHARP, MORE = 8, .1, .1, .1, .3

    @torch.no_grad()
    def compare(self, main, ask, who, others, logp, own):
        """Is anything better than what he would do himself? His own keys and seven others begin, each with the same eight ways to go on, so the
        only difference is the beginning. Half of the ways keep the stick where he believes it best (the puck in OWN s), half try something else.
        logp: n, 72, how much he likes each choice of keys. own: n, 4, the tokens that he has just drawn.
        Returns the best plan of all, how he should like the keys now (his own liking, changed only by how much better or worse each one is), and
        where another stick is better than his by MORE than a little (n), with its orders in self.told."""
        from . import net
        n, A, C, g, dev = self.n, self.KEYS, self.tries // self.KEYS, self.rng, self.device
        rows, dice = torch.arange(n, device=dev), lambda *s: torch.rand(*s, generator=g, device=dev)
        codes = net.encode(torch.cat((self.feet, 0 * self.feet[:, :3]), -1))[:, 0]
        b = main.body[rows, who]
        to = main.puck[:, [0, 2]] + .3 * main.puck[:, [3, 5]] - b[:, :2]
        turn = torch.atan2(to[:, 0] * b[:, 5] - to[:, 1] * b[:, 4], (to * b[:, 4:6]).sum(-1))
        there = (torch.where(turn.abs() < .12, 0, turn.sign()).long() + 1) * 5                                     # the keys that turn him to the puck
        some = lambda k: torch.randint(len(FEET), (n, k), generator=g, device=dev)
        first = torch.cat((own[:, :1], torch.multinomial((logp / 3).softmax(-1), 2, generator=g), codes[there][:, None], codes[there + 1][:, None], codes[some(A - 5)]), 1)
        begin = net.decode(torch.cat((first[..., None], torch.zeros(n, A, 3, dtype=torch.long, device=dev)), -1))[..., :5]
        later = torch.where((dice(n, C, 2) < .5), there[:, None, None] + some(2 * C).view(n, C, 2) % 5, some(2 * C).view(n, C, 2))
        after = self.feet[later][:, None].expand(n, A, C, 2, 5).clone()
        after[:, :, 0] = begin[:, :, None]          # the first way: hold the same keys
        off, lead, roll = .3 * torch.randn(n, C, 2, generator=g, device=dev), .2 * dice(n, C), torch.randint(-1, 2, (n, C), generator=g, device=dev).float()
        off[:, ::2], lead[:, ::2], roll[:, ::2] = 0., self.OWN, net.decode(own)[:, 5:6]
        if self.last is not None:                   # the second way: what was best the last time
            use = ~self.fresh
            after[:, :, 1] = torch.where(use[:, None, None, None], self.last[0][:, None], after[:, :, 1])
            for x, y in zip((off, lead, roll), self.last[1:]):
                x[:, 1] = torch.where(use.view(-1, *[1] * (x.dim() - 2)), y, x[:, 1])
        keys = torch.cat((begin[:, :, None, None].expand(n, A, C, 1, 5), after), 3)
        wide = lambda x: x[:, None].expand(n, A, *x.shape[1:]).reshape(n * A * C, *x.shape[2:])
        worth = self.worth(main, ask, who, others, keys.reshape(n * A * C, 3, 5), wide(off), wide(lead), wide(roll)).view(n, A, C)
        pick = worth.view(n, -1).argmax(1)
        a, c = pick // C, pick % C
        self.last, self.fresh = [keys[rows, a, c, 1:], off[rows, c], lead[rows, c], roll[rows, c]], torch.zeros(n, dtype=torch.bool, device=dev)
        self.sure, good = worth[rows, a, c], worth.amax(2)
        self.better = self.sure - good[:, 0]        # so much better than everything that begins with his own keys
        his = torch.maximum(logp.gather(1, first), logp.new_tensor(self.FLOOR / len(FEET)).log())
        usual = (his.softmax(-1) * good).sum(-1, keepdim=True)
        like = logp.scatter(1, first, his + (good - usual) / self.SHARP).softmax(-1)
        mine, others_ = worth[:, :, ::2].flatten(1).amax(1), worth[:, :, 1::2]
        k = others_.flatten(1).argmax(1)
        self.told = begin[rows, k // (C // 2)], off[rows, 2 * (k % (C // 2)) + 1], lead[rows, 2 * (k % (C // 2)) + 1], roll[rows, 2 * (k % (C // 2)) + 1]
        return (begin[rows, a], *self.last[1:]), like, others_.flatten(1).amax(1) > mine + self.MORE


# ------------------------------------------------------------------------------------------------ lessons out of his own shifts

@torch.no_grad()
def gather(brain, make, drills, often, question, rinks=24, seconds=60., seed=0, tries=64, ahead=24, every=5, lead=.5, numb=False, heat=1., better=False, device="cpu"):
    """The brain plays whole shifts against itself. Whenever nobody has the puck, one side is asked the question: the search says what its nearest
    skater should do now. In a share `lead` of these moments he follows it, in the others his own head. Clock and memory begin together, as in
    the game, so nothing but the puck tells him that he is asked (CLAUDE-DOUBTER, issue 27). brain has cooled scores and does not see his last
    order. Returns arrays: his thoughts, the tokens of the search, how sure it was, and thoughts of those who are to stay as they are: everybody
    but the nearest skaters of both sides while the puck is loose, and everybody while somebody has it.
    better: the lesson for a pupil who is good already. The orders of the search are one good way among many, and who copies them loses his own.
    So he learns only what is better than his own choice (Search.compare), only in the moments when it is worked out: `like` instead of `sure`.
    Then the search leads in three ways, by turns: all, only his feet, only his stick. That shows which of the two he lacks."""
    import time
    from . import net
    from .selfplay import Bench, free
    rng, rows, n = torch.Generator(device).manual_seed(seed), torch.arange(rinks, device=device), rinks
    dice = lambda k: torch.rand(k, generator=rng, device=device)
    rink, ask, find = make(n, device, seed), question(n, device), Search(make, n, tries, ahead, every, seed, device)
    all_ = Bench(brain, torch.arange(2 * n, device=device), hide=True, numb=numb, heat=heat)
    hook = brain.register_forward_hook(lambda m, given, out: setattr(all_, "thought", out[0]))
    weight = torch.zeros(5, 5, device=device)
    for (a, b), w in often.items():
        weight[a, b] = w
    side, follow, on, ready = rows % 2, rows < 0, rows < 0, rows < 0
    clock, until, since, number = (torch.zeros(n, dtype=torch.long, device=device) for _ in range(4))
    out, tally = dict(thought=[], tokens=[], sure=[], shift=[], other=[]), dict(shifts=0, led=0, led_yes=0, own=0, own_yes=0, rival=0, late=0)
    part, more = torch.zeros(n, dtype=torch.long, device=device), dict(better=[], like=[], stick=[])
    out, names = out | more if better else out, ("all", "feet", "stick")
    tally |= {f"{x}{y}": 0 for x in names for y in ("", "_yes")} if better else {}

    def begin(over):
        some = over.nonzero()[:, 0]
        k = len(some)
        pick, flip = torch.multinomial(weight.flatten(), k, True, generator=rng), dice(k) < .5
        mine, theirs = pick // 5, pick % 5
        line = torch.stack((torch.where(flip, theirs, mine), torch.where(flip, mine, theirs)), -1)
        rink.reset(some, dict(drills(line, dice(k) < .85, rng), remaining=torch.full((k,), 30., device=device)))
        clock[some], until[some] = 0, ((.1 + .9 * dice(k)) * 30 * HZ).long()
        number[some] = number.max() + 1 + torch.arange(k, device=device)
        ask.reset(some)
        all_.cut(over)

    begin(rows >= 0)
    stop, t = time.perf_counter() + seconds, 0
    while time.perf_counter() < stop:
        new = ~on & free(ask, rink)
        if new.any():                                                   # a question begins, for a side that has skaters
            men = (rink.roles[:, SKATERS] > 0).view(n, 2, 4).any(-1)
            side = torch.where(new, torch.where(men.all(1), dice(n) < .5, men[:, 1]).long(), side)
            follow, on, ready, since = torch.where(new, dice(n) < lead, follow), on | new, ready & ~new, torch.where(new, 0, since)
            part = torch.where(new, torch.randint(3, (n,), generator=rng, device=device), part) if better else part
            ask.reset(new)
            find.forget(new)
            tally["late"] += int((new & (clock >= 3 * HZ)).sum())
        orders = all_.act(rink.look().flatten(0, 1), rink.roles[:, SKATERS].view(-1, 4), clock, rng)[0].view(n, 2, 4, 8)
        near = nearest(rink, side)
        if t % every == 0 and on.any():
            if t:
                find.forget(near != who)
            who, ready = near, on.clone()
            if better:
                x, his = all_.thought[0].view(n, 2, 4, -1).float()[rows, side, who % 5], all_.tokens.view(n, 2, 4, -1)[rows, side, who % 5]
                plan, like, other = find.compare(rink, ask, who, orders, brain.scores(x, his)[0], his)
                told = torch.where(other[:, None], net.encode(order(rink, who, find.told)), his)
                for name, y in (("thought", x), ("tokens", told), ("sure", find.sure), ("shift", number), ("better", find.better), ("like", like), ("stick", other)):
                    out[name].append(y[ready].clone())
            else:
                plan = find(rink, ask, who, orders)
        if t % every == 0 or t == 0:
            who = near if not on.any() else who
        z, seat, there = all_.thought[0].view(n, 2, 4, -1).float(), who % 5, (rink.roles[:, SKATERS] > 0).view(n, 2, 4).clone()
        if ready.any():
            best = order(rink, who, plan)
            if better:                                                  # only his feet are led, or only his stick
                his = orders[rows, side, seat]
                best = torch.cat((torch.where(part[:, None] == 2, his, best)[:, :5], torch.where(part[:, None] == 1, his, best)[:, 5:]), -1)
            else:
                some = ready.nonzero()[:, 0]
                for name, x in (("thought", z[rows, side, seat]), ("tokens", net.encode(order(rink, who, find.common))), ("sure", find.sure), ("shift", number)):
                    out[name].append(x[some].clone())
            orders[rows, side, seat] = torch.where((follow & ready)[:, None], best, orders[rows, side, seat])
        for man, his in ((near, side), (who, side), (nearest(rink, 1 - side), 1 - side)):
            there[rows, his, man % 5] &= ~on
        out["other"].append(z[there][::4].half())
        rink.step(orders)
        clock, since, t = clock + 1, since + 1, t + 1
        said = ask(rink) * (1 - 2 * side) * on
        over = (rink.goal != 0) | (clock >= until)
        ends = on & ((said != 0) | (since >= int(question.seconds * HZ)) | over)
        for name, here in (("led", follow), ("own", ~follow)):
            tally[name] += int((ends & here).sum())
            tally[name + "_yes"] += int((ends & here & (said > 0)).sum())
        for k, name in enumerate(names if better else ()):
            tally[name] += int((ends & follow & (part == k)).sum())
            tally[name + "_yes"] += int((ends & follow & (part == k) & (said > 0)).sum())
        tally["rival"] += int((said < 0).sum())
        on, ready = on & ~ends, ready & ~ends
        if over.any():
            tally["shifts"] += int(over.sum())
            begin(over)
    hook.remove()
    return {k: torch.cat(v).float() if k in ("thought", "other") else torch.cat(v) for k, v in out.items()}, tally


def learn(brain, first, lessons, rest=None, seconds=60., rate=1e-3, stay=1., batch=2048, seed=0, says=print):
    """The last layers learn what the search said (lessons), and stay as they were for everybody else (rest: more thoughts of that kind).
    A tenth of the shifts is kept out, and the weights with the best result there win."""
    import copy
    import time
    good = (lessons["sure"] > .9) | (lessons["sure"] >= 0) & (torch.arange(len(lessons["sure"])) % 3 == 0)     # plans without a yes count a third
    z, tokens, out = lessons["thought"][good], lessons["tokens"][good], lessons["shift"][good] % 10 == 0
    others, rng = lessons["other"] if rest is None else torch.cat((lessons["other"], rest)), torch.Generator().manual_seed(seed)
    for name, p in brain.named_parameters():
        p.requires_grad_(name.split(".")[0] in ("pick", "after"))
    weights = [p for p in brain.parameters() if p.requires_grad]
    adam, train, best = torch.optim.Adam(weights, lr=rate, eps=1e-5), (~out).nonzero()[:, 0], (1e9, None)

    def miss(net_, rows):
        return [-t.gather(-1, tokens[rows, k:k + 1]).mean() for k, t in enumerate(net_.scores(z[rows], tokens[rows]))]

    def drawn(x):
        with torch.no_grad():
            told = torch.zeros(len(x), 4, dtype=torch.long)
            for k in range(4):                      # his own choices, one after the other
                told[:, k] = torch.multinomial(first.scores(x, told)[k].exp(), 1, generator=rng)[:, 0]
            return told, first.scores(x, told)

    pool = others[torch.randperm(len(others), generator=rng)[:60000]]
    told, tables = drawn(pool)
    begin, k, wait = time.perf_counter(), 0, 0
    with torch.no_grad():
        says(f"{int(good.sum()):,} moments with an answer, {int(out.sum()):,} of them kept out, {len(pool):,} in which he stays as he was. Before: " + " ".join(f"{float(m):.2f}" for m in miss(brain, out)))
    while time.perf_counter() - begin < seconds and wait < 8:
        for _ in range(25):
            a, b = train[torch.randint(len(train), (batch,), generator=rng)], torch.randint(len(pool), (batch,), generator=rng)
            loss = sum(miss(brain, a)) + stay * sum((o[b].exp() * (o[b] - t)).sum(-1).mean() for t, o in zip(brain.scores(pool[b], told[b]), tables))
            adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.)
            adam.step()
            k += 1
        with torch.no_grad():
            now = float(sum(miss(brain, out)))
        wait = 0 if now < best[0] - .003 else wait + 1
        if now < best[0]:
            best = now, copy.deepcopy(brain.state_dict())
    brain.load_state_dict(best[1])
    with torch.no_grad():
        away = float(sum((o.exp() * (o - t)).sum(-1).mean() for t, o in zip(brain.scores(pool, told), tables)))
        says(f"{k} steps in {time.perf_counter() - begin:.0f} s. After: " + " ".join(f"{float(m):.2f}" for m in miss(brain, out)) + f". Everywhere else he moved by {away:.4f}")
    return brain


def improve(brain, first, lessons, seconds=60., rate=5e-4, stay=1., batch=2048, seed=0, says=print):
    """The last layers learn the keys that he should like better than his own, and another stick only where it is clearly better. In everything
    else he stays as he was: his stick in the same moments, his mates, everybody while somebody has the puck. The best weights on kept out shifts win."""
    import copy
    import time
    rng, n = torch.Generator().manual_seed(seed), len(lessons["like"])
    z, like, stick_, out = lessons["thought"], lessons["like"], lessons["stick"] > 0, lessons["shift"] % 10 == 0
    pool = lessons["other"][torch.randperm(len(lessons["other"]), generator=rng)[:60000]]
    for name, p in brain.named_parameters():
        p.requires_grad_(name.split(".")[0] in ("pick", "after"))
    weights = [p for p in brain.parameters() if p.requires_grad]
    adam, train, best = torch.optim.Adam(weights, lr=rate, eps=1e-5), (~out).nonzero()[:, 0], (1e9, None)
    with torch.no_grad():
        def drawn(x, told, begin=0):
            for k in range(begin, 4):
                told[:, k] = torch.multinomial(first.scores(x, told)[k].exp(), 1, generator=rng)[:, 0]
            return told, first.scores(x, told)
        keys = torch.multinomial(like, 1, generator=rng)
        mine, _ = drawn(z, torch.cat((keys, torch.zeros(n, 3, dtype=torch.long)), 1), 1)
        told = torch.where(stick_[:, None] & (torch.arange(4) > 0), lessons["tokens"], mine)
        before = first.scores(z, told)
        same, old = drawn(pool, torch.zeros(len(pool), 4, dtype=torch.long))

    def miss(rows):
        """Feet, stick where it is told, stick where it is not."""
        now = brain.scores(z[rows], told[rows])
        s = stick_[rows]
        feet = (like[rows] * (like[rows].clamp(min=1e-9).log() - now[0])).sum(-1).mean()
        hand = sum((-t.gather(-1, told[rows, k:k + 1])[:, 0] * s).mean() for k, t in enumerate(now) if k)
        rest = sum(((o[rows].exp() * (o[rows] - t)).sum(-1) * ~s).mean() for k, (o, t) in enumerate(zip(before, now)) if k)
        return feet, hand, rest

    kept = out.nonzero()[:, 0]
    with torch.no_grad():
        says(f"{n:,} moments, {len(kept):,} of them kept out. Something was better by more than .3 in {float((lessons['better'] > .3).float().mean()):.0%}, "
             f"another stick in {float(stick_.float().mean()):.0%}. Before: keys {miss(kept)[0]:.3f}, stick {miss(kept)[1]:.3f}")
    begin, k, wait = time.perf_counter(), 0, 0
    while time.perf_counter() - begin < seconds and wait < 8:
        for _ in range(25):
            a, b = train[torch.randint(len(train), (batch,), generator=rng)], torch.randint(len(pool), (batch,), generator=rng)
            loss = sum(miss(a)) + stay * sum((o[b].exp() * (o[b] - t)).sum(-1).mean() for t, o in zip(brain.scores(pool[b], same[b]), old))
            adam.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.)
            adam.step()
            k += 1
        with torch.no_grad():
            now = float(sum(miss(kept)))
        wait = 0 if now < best[0] - .001 else wait + 1
        if now < best[0]:
            best = now, copy.deepcopy(brain.state_dict())
    brain.load_state_dict(best[1])
    with torch.no_grad():
        away = float(sum((o.exp() * (o - t)).sum(-1).mean() for t, o in zip(brain.scores(pool, same), old)))
        wide = [float((-(p.exp() * p).sum(-1)).exp().median()) for p in (first.scores(z, told)[0], brain.scores(z, told)[0])]
        says(f"{k} steps in {time.perf_counter() - begin:.0f} s. After: keys {miss(kept)[0]:.3f}, stick {miss(kept)[1]:.3f}. Everywhere else he moved by {away:.4f}. "
             f"His choice of keys is worth {wide[0]:.1f} different ones before, {wide[1]:.1f} after")
    return brain


# ------------------------------------------------------------------------------------------------ all of it with one command

def gate(before, after, points=10.):
    """Points more in all questions, points more in those later than 3 s, and whether both are enough. before, after: tables of selfplay.quiz."""
    share = lambda q, yes, asked: 100 * sum(v[yes] for v in q.values()) / max(sum(v[asked] for v in q.values()), 1)
    gain = [share(after, *k) - share(before, *k) for k in ((0, 2), (3, 5))]
    return *gain, min(gain) >= points


def main(args=None):
    import argparse
    import copy
    import json
    import time
    from pathlib import Path
    from . import net
    from .rink import Rink
    from .selfplay import CALM, Loose, Plan, cool, marks, pool, quiz, read, write
    p = argparse.ArgumentParser(description="The loose puck: lessons from the search, the quiz and the gate")
    p.add_argument("--brain", type=Path, required=True, help="the pupil. He has learned with the hidden stick and plays that way")
    p.add_argument("--rival", type=Path, help="an older brain to compare with too. He feels his stick")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--starts", type=Path, help="the folder of moments.npz, if it is not the usual one")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seconds", type=float, default=360., help="of play in a round")
    p.add_argument("--shifts", type=int, default=64, help="of the quiz for each line-up")
    p.add_argument("--copy", action="store_true", help="copy the orders of the search. That helped a brain that got 10%% of the loose pucks and spoiled one that got 35%%")
    p.add_argument("--minutes", type=float, default=1e9, help="begin no step that would end later than that. The same command goes on")
    a = p.parse_args(args)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    begin, say = time.monotonic(), lambda *x: print(time.strftime("%H:%M:%S", time.gmtime()), *x, flush=True)
    load = lambda path: cool(net.load(path, "cpu"), CALM)
    keep = lambda brain, path: net.save(cool(brain, [1 / h for h in CALM]), path, made="search", way="night", numb=True)
    pupil, brain, rival, parts, tables = load(a.brain), load(a.brain), load(a.rival) if a.rival else None, [], {}

    def late(seconds):
        if time.monotonic() - begin + seconds < 60 * a.minutes:
            return False
        say("Not over yet, but the time is. The same command goes on from here.")
        return True

    def asked(name, who, other, feels=False):
        """One quiz, kept in a file. Returns False when there is no time for it."""
        known = a.out / f"quiz-{name.replace(' ', '-')}-{a.shifts}.json"
        if not known.exists():
            if late(2 * a.shifts):
                return False
            tests = pool(a.out / "quiz-starts.npz", "cpu", max(EACH // 4, 24), 1, a.starts, "loose", True, Rink)
            known.write_text(json.dumps(quiz(Plan(question="loose", calm=1), who, other, Rink, tests, a.shifts, numb=(True, not feels), heat=(NIGHT, 1. if feels else NIGHT))), encoding="utf-8")
        q = tables[name] = json.loads(known.read_text(encoding="utf-8"))
        n = [sum(v[k] for v in q.values()) for k in range(6)]
        say(f"{name}: {n[0]} of {n[2]} loose pucks, {n[0] / max(n[2], 1):.1%} : {n[1] / max(n[2], 1):.1%}, later than 3 s {n[3] / max(n[5], 1):.1%} : {n[4] / max(n[5], 1):.1%}")
        return True

    if not asked("pupil against himself", pupil, pupil) or rival and not asked("pupil against rival", pupil, rival, True):
        return None
    for k in range(1, a.rounds + 1):
        notes, file = a.out / f"lessons-{k}.npz", a.out / f"brain-{k}.npz"
        if not notes.exists():
            if late(a.seconds + 30):
                return None
            drills = pool(a.out / "starts.npz", "cpu", EACH, 0, a.starts, "loose", False, Rink)
            found, tally = gather(brain, Rink, drills, Loose.often, Loose, 24, a.seconds, 10 * k + 11, lead=.5 if k == 1 else .35, numb=True, heat=NIGHT, better=not a.copy)
            write(notes, found)
            say(f"round {k}: led by the search {tally['led_yes']} of {tally['led']} loose pucks, his own head {tally['own_yes']} of {tally['own']}")
            if not a.copy:
                say("  led in everything {all_yes} of {all}, only his feet {feet_yes} of {feet}, only his stick {stick_yes} of {stick}".format(**tally))
        parts.append(read(notes, "cpu"))
        parts[-1]["shift"] = parts[-1]["shift"] + 100000 * k
        if not file.exists():
            if late(150):
                return None
            old, new = load(a.brain), {n: torch.cat([x[n] for x in parts]) for n in parts[0]}
            if not a.copy:                          # his liking was worked out for the brain that played, so each round goes on from there
                old, new = copy.deepcopy(brain), parts[-1]
            keep((learn if a.copy else improve)(old, copy.deepcopy(old), new, seconds=LEARN, says=lambda x: print(" ", x, flush=True)), file)
        brain = load(file)
    brain = cool(brain, STEADY) if a.copy else brain
    keep(brain, a.out / "loose.npz")
    for name, who, other, feels in (("after the lessons against the pupil", brain, pupil, False), ("pupil with a steady hand against himself", cool(load(a.brain), STEADY), pupil, False),
                                    *([("after the lessons against rival", brain, rival, True)] if rival else [])):
        if not asked(name, who, other, feels):
            return None
    before, after, steady = (tables[n] for n in ("pupil against himself", "after the lessons against the pupil", "pupil with a steady hand against himself"))
    more, late_, yes = gate(before, after)
    print(f"\nHimself before and after\n{marks(before, after)}\n\nOnly the steady hand: {gate(before, steady)[0]:.1f} points more, later than 3 s {gate(before, steady)[1]:.1f}")
    if rival:
        print("Against the rival: {:.1f} points more, later than 3 s {:.1f}".format(*gate(tables["pupil against rival"], tables["after the lessons against rival"])[:2]))
    print(f"THE GATE SAYS {'YES' if yes else 'NO'}: {more:.1f} points more loose pucks, later than 3 s {late_:.1f}. It asks for 10 in both.\n"
          f"The brain is {a.out / 'loose.npz'}. Play him in the way of the loop: hide=True, numb=True, heat={[c * n for c, n in zip(CALM, NIGHT)]}.", flush=True)
    return yes


if __name__ == "__main__":
    main()
