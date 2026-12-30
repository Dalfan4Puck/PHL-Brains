"""The free road to the net, as people take it: one lesson in `--ways` of apprentice.py is nothing but this.

A free road: he has the puck more than 12 m from the net, and no opponent is within two metres of the straight line to it. CLAUDE-RIVAL counted who goes:

    speed to the net at that moment   people          house player   our brain (run 2)
    under 1 m/s                       53% of 255      36%            3 of 20
    1 to 4 m/s                        70% of 277      67%
    over 4 m/s                        85% of 984      81%            23 of 34

From a slow start people are better than the house player, and our brain mostly stands still. When the house player took our seat at such moments, 51 ways brought no
goal (CLAUDE-REFEREE, DUET-1). So his words there are no lesson any more (stale.py), and people are the teacher. Half of the windows begin from a slow start.

A window lies between the first moment of the free road and five seconds after it, so that the end of the way is in some of them too, a shot for example. Only ways
that worked, by RIVAL's rule: two seconds after the road has been free for half a second the puck is six metres closer, and they did not get it.

A man plays under a name, and learns what stands under this name. So the words of the man with the road stand under the two names under which our brain plays, as
long as he has the puck. All others in the window keep the names of people, as in every lesson from their games.
"""
import numpy as np

from phl_brains.ctu.geometry import NET

from .helper import HALF

AFTER, CLOSER, WAY, SLOW = 60, 6., 150, 1.        # decisions until we look whether it worked, metres, decisions of a way that are a lesson, and metres a second


def far(book, tick, way):
    """How far the puck is from the net at these ticks. way: 1 for the net of blue, -1 for that of red."""
    import torch
    p = book.puck[tick].float() * book.steps["puck"]
    return torch.hypot(p[:, 0], NET - way * p[:, 2])


def free(book, a, z):
    """Who has the puck and a free road at the ticks a to z of a Corpus, -1 for nobody. The rule of helper.Road."""
    import torch
    t, s, ten = torch.arange(a, z, device=book.device), book.stretch[a:z], torch.arange(10, device=book.device)
    man = book.holder(t, book.start[s])
    way = torch.where(man < 5, 1., -1.)
    puck, body = book.puck[a:z].float() * book.steps["puck"], book.body[a:z, :, :2].float() * book.steps["body"][:2]
    here = torch.stack((puck[:, 0], way * puck[:, 2]), 1)
    line = torch.tensor([0., NET], device=book.device) - here
    men = torch.stack((body[..., 0], way[:, None] * body[..., 1]), -1) - here[:, None]
    u = ((men * line[:, None]).sum(-1) / (line * line).sum(-1).clamp(min=1)[:, None]).clamp(0, 1)
    theirs = (book.roles[s] % 3 > 0) & ((ten < 5)[None] != (man < 5)[:, None])
    off = (u[..., None] * line[:, None] - men).norm(dim=-1).masked_fill(~theirs, 99).amin(1)
    good = (man >= 0) & (t - book.last[a:z] <= 10) & (here[:, 1] > 0) & (here[:, 1] < NET) & (line.norm(dim=-1) >= 12) & (off > 2)
    return torch.where(good, man, -1)


def find(book, room=48):
    """Every way of people in a Corpus: the tick at which the road has been free for half a second, the stretch, the man, whether it worked, and his speed to the net.
    room: the stretch has at least so many ticks."""
    import torch
    man = torch.cat([free(book, a, min(a + 200_000, book.ticks)) for a in range(0, book.ticks, 200_000)])
    new = torch.ones_like(man, dtype=torch.bool)
    new[1:] = (man[1:] != man[:-1]) | (book.stretch[1:] != book.stretch[:-1])
    a = torch.nonzero(new)[:, 0]
    s, long = book.stretch[a], torch.diff(a, append=a.new_tensor([book.ticks]))
    keep = (man[a] >= 0) & (long >= HALF) & book.people[s] & (book.stop[s] - book.start[s] >= room + 3)
    at, s, who = a[keep] + HALF - 1, s[keep], man[a][keep]
    then, way = torch.minimum(at + AFTER, book.stop[s] - 1), torch.where(who < 5, 1., -1.)
    now = far(book, at, way)
    return at, s, who, (now - far(book, then, way) >= CLOSER) & (book.holder(then, book.start[s]) // 5 == who // 5), (far(book, at - HALF + 1, way) - now) * 30 / (HALF - 1)


def good(book, room=48):
    """What lesson() takes: ticks, stretches and men of the ways that worked, first those from a slow start, and how many these are. None without any."""
    import torch
    if not hasattr(book, "stretch"):            # learn.Toy, no games at all
        return None
    at, s, who, ok, speed = find(book, room)
    if not ok.any():
        return None
    order = torch.cat([torch.nonzero(ok & q)[:, 0] for q in (speed < SLOW, speed >= SLOW)])
    return at[order], s[order], who[order], int((ok & (speed < SLOW)).sum())


def lesson(book, ways, n, T, rng):
    """n windows as learn.unpack gives them. ways: see good."""
    import torch
    from . import corpus, learn, net
    put, one = lambda a: torch.from_numpy(a).to(book.device), torch.arange(n, device=book.device)
    many, slow = len(ways[0]), ways[3]
    k = put(np.where((rng.random(n) < .5) & (slow > 0), rng.integers(max(1, slow), size=n), rng.integers(many, size=n)))
    at, s, who = (w[k] for w in ways[:3])
    at = at - HALF + 1 + put(rng.integers(0, max(1, WAY + HALF - T), n))
    at = torch.minimum(torch.maximum(at, book.start[s] + corpus.LAG), book.stop[s] - T)
    x = learn.unpack(book.window(at, s, torch.ones(n, device=book.device), T, put(rng.random(n) < .5)))
    tick, line, seat = at + torch.arange(T, device=book.device)[:, None], 2 * one + who // 5, who % 5
    x.mask[:, line, seat] &= (book.holder(tick, book.start[s].expand(T, n)) == who) & (tick - book.last[tick] <= HALF)
    x.who[line, seat] = torch.where(put(rng.random(n) < .5), net.WHO.index("Brain") + 3 * net.LUCK, net.WHO.index("teacher"))     # as in swing.lesson
    x.luck = None                               # it would be added to the name, which has its own
    return x
