"""The rink as a teacher: it tries out many orders for one skater, looks a second ahead, and keeps the best. No reward has to be guessed.

    s = Search(make, 64, tries=128)                 for 64 rinks at a time. make(n, device, seed) gives a rink like rink.py
    plan = s(rink, ask, who, others)                the plan for the next `every` decisions of skater `who` in every rink
    order(rink, who, plan)                          his orders by this plan in this moment: n, 8

rink    the rinks that are really played. Nothing in them is changed
ask     the question, for instance selfplay.Loose. What it says decides what is best
who     n, the slot of the skater who is searched for
others  n, 2, 4, 8: the orders that everybody else keeps while he tries

The house player follows rules. This one knows no rule about hockey, only the laws of the rink and the question. What it finds is written down as
lessons for the brain (`lessons`), with the brain's own shifts as the moments, so that the brain learns what to do where it really gets to.
"""

import torch

from .selfplay import HZ, SKATERS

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

    @torch.no_grad()
    def __call__(self, main, ask, who, others):
        n, K, r, dev = self.n, self.tries, self.rink, self.device
        rows, plan = torch.arange(n, device=dev), self.plans(main, who)
        feet, off, lead, roll = (x.flatten(0, 1) for x in plan)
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
            orders[i, side, seat] = torch.cat((self.feet[feet[:, h * self.PARTS // self.ahead]], roll[:, None], stick(r, w, off, lead)), -1)
            r.step(orders)
            said = (q(r) + r.goal.long()).clamp(-1, 1) * (1 - 2 * side)
            worth += torch.where((said != 0) & ~got, said * (2. - h / self.ahead), 0.)
            got |= said != 0
            b = r.body[i, w]
            miss = (b[:, 7:10] - r.puck[:, :3]).norm(dim=-1) + .04 * (b[:, 2:4] - r.puck[:, [3, 5]]).norm(dim=-1)
            best = torch.minimum(best, miss)
        run = q.run[i, side * 4 + seat].float() / q.held
        worth = worth + torch.where(got, 0., .3 * torch.exp(-best) + .5 * torch.exp(-miss) + .7 * run)
        pick = worth.view(n, K).argmax(1)
        self.last, self.fresh = [x[rows, pick].clone() for x in plan], torch.zeros(n, dtype=torch.bool, device=dev)
        self.sure = worth.view(n, K)[rows, pick]
        return self.feet[self.last[0][:, 0]], *self.last[1:]


# ------------------------------------------------------------------------------------------------ lessons out of his own shifts

@torch.no_grad()
def gather(brain, make, drills, often, question, rinks=24, seconds=60., seed=0, tries=64, ahead=24, every=5, lead=.5, device="cpu"):
    """The brain plays short questions against itself. In every moment the search says what the nearest skater of the asked side should do. In a
    share `lead` of the shifts he follows the search, in the others his own head. brain has cooled scores and does not see his last order.
    Returns arrays: his thoughts, the tokens of the search, how sure it was, and thoughts of the others, who are to stay as they are."""
    import time
    from . import net
    from .selfplay import Bench
    rng, rows, n = torch.Generator(device).manual_seed(seed), torch.arange(rinks, device=device), rinks
    rink, ask, find = make(n, device, seed), question(n, device), Search(make, n, tries, ahead, every, seed, device)
    all_ = Bench(brain, torch.arange(2 * n, device=device), hide=True)
    hook = brain.register_forward_hook(lambda m, given, out: setattr(all_, "thought", out[0]))
    weight = torch.zeros(5, 5, device=device)
    for (a, b), w in often.items():
        weight[a, b] = w
    clock, side, follow = torch.zeros(n, dtype=torch.long, device=device), rows % 2, rows >= 0
    out, tally, lines = dict(thought=[], tokens=[], sure=[], shift=[], other=[]), dict(shifts=0, led=0, led_yes=0, own=0, own_yes=0), torch.zeros(n, 2).long()
    number, top = torch.arange(n, device=device), int(question.seconds * HZ)

    def begin(over):
        some = over.nonzero()[:, 0]
        k = len(some)
        pick = torch.multinomial(weight.flatten(), k, True, generator=rng)
        side[some], follow[some] = torch.randint(2, (k,), generator=rng, device=device), torch.rand(k, generator=rng, device=device) < lead
        mine, theirs = pick // 5, pick % 5
        line = torch.stack((torch.where(side[some] == 0, mine, theirs), torch.where(side[some] == 0, theirs, mine)), -1)
        left = 3 + 24 * torch.rand(k, generator=rng, device=device)
        rink.reset(some, dict(drills(line, torch.rand(k, generator=rng, device=device) < .85, rng), remaining=left))
        rink.time[some] = 30 - left
        ask.reset(some)
        clock[some], number[some] = 0, number.max() + 1 + torch.arange(k, device=device)
        find.forget(over)
        all_.cut(over)

    begin(rows >= 0)
    ready, plan, who = torch.zeros(n, dtype=torch.bool, device=device), None, nearest(rink, side)
    stop, t = time.perf_counter() + seconds, 0
    while time.perf_counter() < stop:
        orders = all_.act(rink.look().flatten(0, 1), rink.roles[:, SKATERS].view(-1, 4), clock, rng)[0].view(n, 2, 4, 8)
        if t % every == 0:
            new = nearest(rink, side)
            find.forget(new != who)
            who = new
            plan, ready = find(rink, ask, who, orders), rows >= 0
        best = order(rink, who, plan)
        z, seat = all_.thought[0].view(n, 2, 4, -1).float(), who % 5
        out["thought"].append(z[rows, side, seat]), out["tokens"].append(net.encode(best)), out["shift"].append(number.clone())
        out["sure"].append(torch.where(ready, find.sure, -1.))
        there = (rink.roles[:, SKATERS] > 0).view(n, 2, 4).clone()
        there[rows, side, seat] = False
        out["other"].append(z[there][::3])
        orders[rows, side, seat] = torch.where((follow & ready)[:, None], best, orders[rows, side, seat])
        rink.step(orders)
        clock, t = clock + 1, t + 1
        said = ask(rink) * (1 - 2 * side)
        over = (said != 0) | (rink.goal != 0) | (clock >= top)
        if over.any():
            for name, here in (("led", follow), ("own", ~follow)):
                tally[name] += int((over & here).sum())
                tally[name + "_yes"] += int((over & here & (said > 0)).sum())
            tally["shifts"] += int(over.sum())
            ready = ready & ~over
            begin(over)
    hook.remove()
    return {k: torch.cat(v) for k, v in out.items()}, tally


def learn(brain, first, lessons, rest, seconds=60., rate=1e-3, stay=1., batch=2048, seed=0, says=print):
    """The last layers learn what the search said (lessons), and stay as they were for everybody else and in whole shifts (rest: thoughts).
    A tenth of the shifts is kept out, and the weights with the best result there win."""
    import copy
    import time
    good = (lessons["sure"] > .9) | (lessons["sure"] >= 0) & (torch.arange(len(lessons["sure"])) % 3 == 0)     # plans without a yes count a third
    z, tokens, out = lessons["thought"][good], lessons["tokens"][good], lessons["shift"][good] % 10 == 0
    others, rng = torch.cat((lessons["other"], rest)), torch.Generator().manual_seed(seed)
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
