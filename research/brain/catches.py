"""Whole ways to a loose puck that somebody won, with the orders that were really played, from the start of the race until 0.6 s after the first blow.

In LEVEL's matches (matches.py) a die gave the nearest man to somebody at every loose puck. What came of it within three seconds, real game, team play:

    who had the man        dice   touched it   control at a blow   of these 0.3 s   0.5 s
    house player            851   44%          38%                 58%              43%
    Link                    642   66%          62%                 72%              49%
    Pickup                  647   64%          57%                 65%              42%
    our brain (loop 2)    1,159   58%          52%                 67%              45%

Our brain keeps nearly as many as Link, but he gets to fewer: with no rival within five metres Link touched 78% and our brain 62%. So the way there is the lesson. A
teacher's words at the brain's own moments never show him a whole one. (In CODEX's test with 60 arriving pucks our brain kept 1 and Link 43. That was the empty ice: he had
never seen a rink without goalies. With two goalies in view he keeps as many as Link.)

A way is a lesson when
* the man did not have the puck in the five decisions before the blow, and it was his at a real blow of his blade (the tracker's rule and CODEX's, research/loose_puck)
* Link or Pickup played him at the blow. The words begin where this player took the seat, at the earliest three seconds before
They end with the blow. Where the puck stayed his for 15 decisions without a break, they go on until 0.6 s after it. After 0.3 s the house player has the seat again, and
his orders are words too, because he really kept the puck with them. Half of the windows hold the blow, the others lie anywhere on the way.

Every tenth shift is never read, it only checks (`check`). --catches of apprentice.py: one lesson in so many, 0 for none.
"""
import numpy as np

WAY, AFTER, KEPT, FREE = 90, 18, 15, 5            # decisions: words before and after the blow, how long he must keep it, how long he did not have it before
HEAVY = 10                                        # so much more counts a word of the way, as in swing.py
PLAYERS = {1: "Link", 2: "Pickup"}                # who of LEVEL's match teaches it
CHECK = 10


def control(puck, body, flag, roles):
    """Who has the puck in every picture, -1 for nobody. The rule of the tracker, picture by picture, without its patience."""
    roles, t = np.asarray(roles), np.arange(len(puck))
    gap = np.linalg.norm(body[..., 7:10] - puck[:, None, :3], axis=-1)
    gap[:, roles == 0] = np.inf
    order, man = np.partition(gap, 1, axis=1), gap.argmin(1)
    slip = np.linalg.norm(body[t, man, 2:4] - puck[:, [3, 5]], axis=-1)
    good = np.isin(roles[man], (1, 2)) & (order[:, 0] < .88) & (order[:, 1] - order[:, 0] > .12) & (slip < 8) & (flag[t, man, 3] < .5) & (puck[:, 1] < .5)
    return np.where(good, man, -1)


def find(puck, body, flag, roles, hit):
    """Every puck that a man won with a real blow: the decision of the blow, the man, and for how many decisions it stayed his without a break.
    puck, body and flag have one picture more than hit (T,10), the hardest blow of every blade in each decision."""
    own, out = control(puck, body, flag, roles), []
    cut = np.flatnonzero(np.diff(np.concatenate([[-2], own, [-2]])))
    for a, b in zip(cut, cut[1:]):
        i = own[a]
        if a and i >= 0 and not (own[max(0, a - FREE):a] == i).any():
            blow = max(0, a - 3) + np.flatnonzero(hit[max(0, a - 3):b, i] > .001)
            if len(blow):
                at = max(int(a) - 1, int(blow[0]))
                out.append((at, int(i), int(b) - at - 1))
    return out


def whole(q):
    """The lessons in a shift of level.py: the decision of the blow, side, seat, the first word and the end of the words."""
    out, T = [], len(q["who"])
    for at, i, kept in find(q["puck"], q["body"], q["flag"], q["roles"], q["hit"]):
        w = q["who"][:, i]
        if int(w[at]) in PLAYERS:
            other = np.flatnonzero(w[:at] != w[at])
            out.append((at, i // 5, i % 5, max(0, at - WAY, int(other[-1]) + 1 if len(other) else 0), at + (AFTER if kept >= KEPT and at + AFTER <= T else 1)))
    return out


def put(s, found, check=False):
    """Writes these ways into a part of the Shelf: what was really played is the word there. check: only to ask him, never to read."""
    s["controls"], s["mask"] = s["controls"].copy(), s["mask"].copy()
    for _, side, j, a, z in found:
        s["controls"][a:z, side, j] = s["played"][a:z, side, j]
        s["mask"][a:z, side, j] = True
    s["catches"], s["asks"] = ([], found) if check else (found, [])


def start(at, first, end, T, most, rng):
    """Where a window of T decisions begins. One half: the blow and all words after it are in it, and at least a quarter of it lies before the blow. The others: anywhere
    from a quarter of a window before the first word to the last window with words only at its end."""
    if rng.random() < .5:
        low, high = at - max(T // 4, T - (end - at)), at - T // 4
    else:
        low, high = sorted((first - T // 4, end - T))
    return int(np.clip(rng.integers(low, high + 1), 0, most))


def heavy(T, words, n):
    """How much each word counts, n,T,2,4. words: the first word, the end, the side and the seat for each window."""
    out = np.ones((n, T, 2, 4), "f4")
    for q, (a, z, side, j) in enumerate(words):
        out[q, a:z, side, j] = HEAVY
    return out
