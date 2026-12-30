"""Whole shots and passes as lessons, and one number that says whether a brain knows how a swing goes on. Found and tried by CLAUDE-DOUBTER.

A shot is twelve orders in a row. The teacher's word on somebody else's play ends where the stick does not follow him, so in the lessons of the loop
(apprentice.py) fewer than one word in a thousand came from a whole swing. In the middle of the teacher's shots run 1's brain gave his yaw 28.8% of
its chance, loop 2's brain 11.8% after 101,855 steps: it knew how a shot begins and not how it goes on. After 400 small steps with whole swings 27.5%.

    mend      a swing that is cut off later is no lesson from its first word on. For files from before 30 December, 12:00. The newer ones are made so
    taught    the whole swings in one shift of the loop: the house player's own, and those that he finished in our seats
    stored    the same in the published shifts of bots
    lesson    windows of the store with a whole swing in each. Its words count ten times
    begins    how often a big swing begins with the puck on the blade, by him and by the teacher in his place
    quiz      the house player's shots from D01 and D02, that no lesson ever holds, and knows(): the chance that a brain gives to his yaw there
"""
import numpy as np

HEAVY, BEFORE, AFTER, TURN = 10., 9, 3, 30.     # so much more do the words count from 9 before the release to 2 after it. A swing turns the stick by 30 degrees


def mend(mask, busy=None):
    """The mask T,2,4 of a file without the first words of swings that were cut off. busy: what he was busy with. Older files do not have it."""
    out = mask.copy()
    for side, j in np.argwhere(mask.any(0)):
        m = mask[:, side, j]
        if busy is None:                        # he had said one to three words of it when the stick did not follow
            for a in np.flatnonzero(m[:-1] & ~m[1:]):
                out[max(0, a - 2):a + 1, side, j] = False
            continue
        cut = np.flatnonzero(np.diff(np.concatenate([[0], np.isin(busy[:, side, j], (2, 6)), [0]])))
        for a, b in zip(cut[::2], cut[1::2]):
            if not m[a:b].all():
                out[a:b, side, j] = False
    return out


def taught(s, busy=None):
    """The whole swings that the teacher gave in a shift: the tenth of its twelve words, side, seat, and 6 for a shot or 2 for a pass. s: a part of the Shelf, without
    the three states before it. busy T,2,4 says which words are his swing, own() adds the ones in our seats. The oldest files do not have it, there the shots that left
    a stick are looked for."""
    his, yaw, out = np.abs(s["played"] - s["controls"])[..., 5:].max(-1) < 1e-2, s["controls"][..., 7], []
    if busy is not None:
        for side, j in np.argwhere(np.isin(busy % 10, (2, 6)).any(0)):
            x = np.where(np.isin(busy[:, side, j] % 10, (2, 6)), busy[:, side, j], 0)
            cut = np.flatnonzero(np.diff(np.concatenate([[0], x, [0]])))
            for a, b in ((k, k + BEFORE + AFTER) for u, v in zip(cut, cut[1:]) if x[u] for k in range(u, v - BEFORE - AFTER + 1, BEFORE + AFTER)):
                if s["mask"][a:b, side, j].all() and his[a:b, side, j].all() and np.abs(np.diff(yaw[max(0, a - 1):b, side, j])).sum() >= TURN:
                    out.append((int(a) + BEFORE, int(side), int(j), int(x[a]) % 10))
        return out
    from . import exam
    events = exam.count(exam.Shift("", "", 0, s["puck"], s["body"], s["flag"], s["roles"], 0, ""))[1]
    for e in events:
        t, side, j = int(e["sample"]), e["slot"] // 5, e["slot"] % 5
        if (e["kind"] == "shot" and j < 4 and BEFORE + 1 < t < len(yaw) - 4 and s["mask"][t - BEFORE:t + AFTER, side, j].all() and his[t - 5:t + AFTER, side, j].all()
                and np.abs(np.diff(yaw[t - BEFORE - 1:t + AFTER, side, j])).sum() >= TURN):
            out.append((t, side, j, 6))
    return out


# marks of the orders in our seats that were not our brain's, as in GAVE of helper.py: of the shooter beside it (shooter.py), of the planner at the puck (planner.py), and of
# the planner in the middle of a shot
OWN, READ, AIMS = 3, 4, 5
CLOSE = 15.                                     # metres to the goal line. From nearer than that the house player is the better teacher for the shot itself


def mine(agents, gave):
    """Marks the swings of our own shooters in gave (T,2,4), where the teacher did not have the seat. agents: who played red and blue."""
    from .shooter import SWING
    gave = gave.copy()
    for side, agent in enumerate(agents):
        for b in getattr(getattr(agent, "hands", None), "began", ()):
            piece = gave[b["t"]:b["t"] + SWING, side, b["who"]]
            if not piece.any():                 # the teacher took the stick away
                piece[:] = OWN
    return gave


def pieces(gave, mark=OWN):
    """side, seat, first and last decision of every piece with this mark."""
    for side, j in np.argwhere((gave == mark).any(0)):
        cut = np.flatnonzero(np.diff(np.concatenate([[0], gave[:, side, j] == mark, [0]])))
        yield from ((int(side), int(j), int(a), int(b)) for a, b in zip(cut[::2], cut[1::2]))


def sent(s):
    """The shots and passes of a shift, as exam.count finds them. left: the first decision in which the puck had left his blade. A pass counts only when it arrives."""
    from . import exam
    events = exam.count(exam.Shift("", "", 0, s["puck"], s["body"], s["flag"], s["roles"], 0, ""))[1]
    ends = [(e["end"], e["slot"]) for e in events if e["kind"] == "carry"]
    return [{**e, "left": int(e["sample"] if e["kind"] == "shot" else max((t for t, slot in ends if slot == e["slot"] and t <= e["sample"]), default=e["sample"]))}
            for e in events if e["kind"] in ("shot", "pass")]


def became(s, gave):
    """What came of the swings of our own shooter: his pieces, and for each one the shot or the pass that left his stick, or nothing."""
    own = list(pieces(gave))
    if not own:
        return []
    events = sent(s)
    return [(p, next((e for e in events if e["slot"] == 5 * p[0] + p[1] and p[2] <= e["left"] <= p[3] + 2), None)) for p in own]


def own(s, gave, busy=None):
    """Our own shooter's orders become lessons (in s): where a shot or a pass came of a swing, its stick is the word to learn. Where nothing came of it, nobody learns
    from the teacher there either, because he spoke about a stick that was in the middle of a swing.
    A swing that the teacher gave in our seat is his word from its first decision on. Right after our man got the puck, Link's words stand there in the file.
    busy gets the marks of all these swings, 10 more than the teacher's, so that two swings side by side stay two."""
    if busy is not None:
        for side, j, a, b in pieces(gave, 1):
            if np.isin(busy[a:b, side, j], (2, 6)).any():
                s["controls"][a:b, side, j] = s["played"][a:b, side, j]
                busy[a:b, side, j] = 16 if (busy[a:b, side, j] == 6).any() else 12
    for (side, j, a, b), e in became(s, gave):
        if e:                                   # the house player holds the keys of his feet through a whole swing (CLAUDE-BRAIN). Where they were held here, they are the word too
            k = 0 if (s["played"][a:b, side, j, :5] == s["played"][a, side, j, :5]).all() else 5
            s["controls"][a:b, side, j, k:] = s["played"][a:b, side, j, k:]
            if busy is not None:
                busy[a:b, side, j] = 16 if e["kind"] == "shot" else 12
        else:
            s["mask"][a:b, side, j] = False
    learned(s, gave, busy)


def learned(s, gave, busy=None):
    """Where the planner played one of our men (planner.py), his orders for the stick are the words to learn, whatever the teacher said: he catches, turns and carries better
    than anybody. The feet are another thing. He nearly always takes the keys that our own network proposes, so they would teach it what it does already: in EXAM-READ our man
    came 0.4 m a second nearer to the net with the puck, the house player 1.9 (CLAUDE-BREAKER). So the teacher's word for the feet stays, in walk, and feet says where it is one.
    controls keeps the feet that were really played: the network chooses the stick for the feet that it has chosen, and his stick belongs to these.
    A shot of his is a word too, with its feet, when it came from CLOSE or farther. busy gets the marks of these whole swings, from nine orders before the moment in which the puck left his
    blade to three after it, like the teacher's. From nearer he hit the goal with 4 of 18 shots in DUET-2, the house player with 8 of 11. Nobody learns the stick
    from those twelve orders, nor from a swing of his that sent nothing away. A whole swing of the house player is never lost here: it is whole only where the stick did what he said."""
    his = gave >= READ
    if not his.any():
        return
    from .stale import NET
    s["walk"], s["feet"] = np.concatenate((s["controls"][..., :5], 0 * s["controls"][..., 5:]), -1).round().astype("i1"), s["mask"].copy()
    s["controls"][his], s["mask"][his] = s["played"][his], gave[his] == READ
    if busy is not None:
        busy[his] = 1
    for e in sent(s):
        side, j = divmod(e["slot"], 5)
        t = min(e["left"], len(his) - 1)
        if e["kind"] != "shot" or j > 3 or not his[t, side, j]:
            continue
        a, b, stroke = max(0, t - BEFORE), t + AFTER, np.zeros(len(his), bool)
        stroke[a:b] = his[a:b, side, j]
        for x, y, u, v in pieces(gave, AIMS):
            stroke[u:v] |= (x, y) == (side, j) and u <= t <= v + 2
        far = NET - (1 - 2 * side) * s["puck"][t, 2] >= CLOSE
        s["mask"][stroke, side, j] = far
        if far:
            s["walk"][stroke, side, j, :5], s["feet"][stroke, side, j] = s["played"][stroke, side, j, :5].round(), True
        if far and busy is not None and his[a:b, side, j].sum() == BEFORE + AFTER:
            busy[a:b, side, j] = 16


def begins(s, seats):
    """How often a big swing begins in these seats (2, 4): by the orders that were played, and by the teacher's at the same moments. CLAUDE-DOUBTER's count:
    the puck within 0.6 m of the blade, and the yaw turns 60 degrees or more in five words. One swing counts once, the next one ten words later."""
    from .house import SEATS
    close, out = np.linalg.norm(s["body"][:, SEATS, 7:10] - s["puck"][:, None, None, :3], axis=-1) < .6, []
    for orders in (s["played"], s["controls"]):
        wide, n = close[1:-5] & (np.abs(orders[5:-1, ..., 7] - orders[:-6, ..., 7]) >= 60), 0
        for side, j in np.argwhere(seats):
            last = -10
            for t in np.flatnonzero(wide[:, side, j]):
                if t - last >= 10:
                    last, n = t, n + 1
        out.append(n)
    return out


def stored(book, kinds=("shots", "passes"), never=(), T=48):
    """Ticks, stretches and slots of the house player's whole swings in a Corpus. never: names of series that stay out. T: so long is a window."""
    import torch
    from . import corpus, net
    if not hasattr(book, "aim"):
        return None
    rows = torch.cat([getattr(book, k)[:2] for k in kinds], 1)
    tick, slot = rows[:, rows[1] % 5 != 4]
    s, k = book.stretch[tick], slot - (slot > 4).long()
    named = torch.tensor([not n.startswith(tuple(never)) if never else True for n in book.names], device=tick.device)[torch.searchsorted(book.first, tick, right=True) - 1]
    fine = named & (book.who[s, slot] == net.WHO.index("house")) & (tick - 12 >= book.start[s] + corpus.LAG) & (tick + 4 <= book.stop[s])
    fine &= book.stop[s] - book.start[s] >= T + corpus.LAG
    tick, slot, s, k = (q[fine] for q in (tick, slot, s, k))
    yaw = book.aim[tick[:, None] + torch.arange(-BEFORE - 1, AFTER, device=tick.device), k[:, None], 1].float() * corpus.ANGLE
    wide = yaw.diff(dim=1).abs().sum(1) >= TURN
    return tick[wide], s[wide], slot[wide]


def place(book, which, before):
    """The ticks at which windows of T begin that hold these swings, `before` words before the release, or at the first moment of the stretch. which: tick, stretch, slot."""
    import torch
    from . import corpus
    tick, s, _ = which
    return torch.minimum(torch.maximum(tick - before[0], book.start[s] + corpus.LAG), book.stop[s] - before[1])


def lesson(book, which, n, T, rng):
    """n windows as learn.unpack gives them, with a whole swing of the store in each. The release stands between the first quarter and the last four words."""
    import torch
    from . import learn, net
    put = lambda a: torch.from_numpy(a).to(book.device)
    which = [q[put(k)] for k in [rng.integers(len(which[0]), size=n)] for q in which]
    at = place(book, which, (put(rng.integers(T // 4, T - 4, n)), T))
    x = learn.unpack(book.window(at, which[1], torch.ones(n, device=book.device), T, put(rng.random(n) < .5)))
    x.heavy = learn.team(put(heavy(T, zip((which[0] - at).tolist(), (which[2] // 5).tolist(), (which[2] % 5).tolist()), n)))
    x.mask, x.ahead, x.luck = x.mask & (x.who == net.WHO.index("house")), None, None
    x.who = torch.where(put(rng.random(2 * n) < .5), net.WHO.index("Brain") + 3 * net.LUCK, net.WHO.index("teacher"))[:, None].expand(-1, 4)       # two names, as in the Shelf
    return x


def heavy(T, swings, n):
    """How much each word counts, n,T,2,4. swings: the word of the release, the side and the seat for each window."""
    out = np.ones((n, T, 2, 4), "f4")
    for q, (t, side, j) in enumerate(swings):
        out[q, max(0, t - BEFORE):t + AFTER, side, j] = HEAVY
    return out


def quiz(book, T=48):
    """The house player's shots in the shifts that only check (from D01 and D02), and the words 3, 2 and 1 before each release. The same moments every time."""
    import torch
    from . import learn, net
    which = stored(book, ("shots",), T=T)
    if which is None or not len(which[0]):
        return None
    n = len(which[0])
    at = place(book, which, (T - 8, T))
    x = learn.unpack(book.window(at, which[1], torch.ones(n, device=book.device), T, torch.zeros(n, dtype=torch.bool, device=book.device)))
    x.who = torch.full_like(x.who, net.WHO.index("Brain") + 3 * net.LUCK)
    line, seat = 2 * torch.arange(n, device=book.device) + which[2] // 5, which[2] % 5
    return x, torch.cat([which[0] - at - k for k in (3, 2, 1)]), line.repeat(3), seat.repeat(3)


def knows(brain, asked, numb=True):
    """The chance that he gives to the teacher's yaw, within 6 degrees, at these words. As in play he never sees his last order."""
    import torch
    from . import net
    x, t, line, seat = asked
    with torch.no_grad():
        dull = ~net.feeling(x.obs[..., 40] > 0)[0] if numb else None
        z, _ = brain(x.obs, x.roles, brain.start(x.obs.shape[1], x.obs.device), x.last, None, x.who.expand(len(x.obs), -1, 4), torch.ones_like(x.mask), dull)
        yaw, his = brain.scores(z[t, line, seat], x.tokens[t, line, seat])[1].float().exp(), x.tokens[t, line, seat][:, 1:2]
        return float((yaw * ((torch.arange(yaw.shape[1], device=yaw.device) - his).abs() * net.STEP <= 6)).sum(1).mean())
