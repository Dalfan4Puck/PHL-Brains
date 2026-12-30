"""The teacher finishes what he begins, in a seat of our brain.

A shot or a pass of the house player is a swing of 12 decisions. When he only says what he would do, our man does not follow, and
the lesson breaks off after one or two of them. In run 1 he began 35 swings in our seats, and not one was whole in the lessons
(CLAUDE-COACH, issue 23). With a free road to the net our brain went there in 7 of 24 cases, he in 27 of 41 (CLAUDE-RIVAL, issue
19). So in about three of ten shifts of the loop (apprentice.py) he takes the seat for as long as it lasts:

    swing   he begins a shot or a pass there: until it is over, 12 decisions
    road    our man has had the puck for half a second in their half, nobody is near the straight way to their net, and he does not
            go there: for two seconds. In the shifts that begin at such a moment (research/weak_spots/roads.py) from the first decision

Our man falls: he gives the seat back at once. Our brain thinks on all the time and remembers the orders that were really given.
Every decision keeps the mark who gave it. A skater who is alone on his side has Link as his teacher and is never helped.

CODEX built the same switch on the same morning (branch codex/teacher-shows, research/brain/swings.py). Two things here are his:
the teacher gives only the eight controls that our brain can give too, thirty times a second and without his finer path of the
stick, and a plan is new when the bench says that it was launched in this decision.

NO EXAM, NO YARDSTICK AND NO SHIFT THAT IS COUNTED GETS HELP. It works only inside of `with lent()`, and only apprentice.player
opens that. tests/test_brain_apprentice.py plays exams and looks at every order in them.
"""
from contextlib import contextmanager

import numpy as np

from phl_brains.ctu.geometry import NET
from research.teamplay import Shift

from . import house
from .see import compact

GAVE = "brain", "swing", "road", "own swing"    # who gave an order: 0 our brain or whoever sits there, 1 and 2 the teacher, 3 the shooter that belongs to our brain (swing.py)
SWING, LENGTH, ROAD = (2, 6), 12, 60            # what he is busy with in a pass and in a shot, and how long he may stay, in decisions
HALF, SPEED = 15, 3.                            # the road is free for so many decisions, and our man came nearer to the net by less than 3 m/s


def alone(roles):
    """The sides, 0 and 1, that have one skater."""
    return [k for k in (0, 1) if sum(int(r) in (1, 2) for r in roles[5 * k:5 * k + 4]) == 1]


class Road:
    """Whose road to the net is free, and does he go? The rule is the question "go" of research/weak_spots/starts.py, decision by decision."""

    def __init__(self, roles):
        self.roles, self.t = np.asarray(roles), 0
        self.man, self.last, self.free, self.far = -1, -99, 0, []

    def look(self, frame):
        """The slot of a man who has had the puck and a free road for half a second and does not go. Otherwise -1."""
        body, flag, _ = compact(frame.b[None])
        body, puck, skater = body[0], frame.f[4:10], (self.roles == 1) | (self.roles == 2)
        gap = np.where(self.roles != 0, np.linalg.norm(body[:, 7:10] - puck[:3], axis=-1), np.inf)
        near, two = int(gap.argmin()), np.partition(gap, 1)
        holds = (skater[near] and two[0] < .88 and two[1] - two[0] > .12 and flag[0, near, 3] == 0 and puck[1] < .5
                 and np.linalg.norm(body[near, 2:4] - puck[[3, 5]]) < 8)            # as in corpus.happened
        self.t += 1
        if holds and near != self.man or not holds and self.t - self.last > 10:
            self.man, self.free, self.far = near if holds else -1, 0, []
        if holds:
            self.last = self.t
        if self.man < 0:
            return -1
        way = 1 if self.man < 5 else -1
        here, net = np.array([puck[0], way * puck[2]]), np.array([0., NET])
        theirs = [i for i in (range(5, 9) if self.man < 5 else range(4)) if skater[i]]
        line, men = net - here, body[theirs, :2] * [1, way] - here
        u = np.clip((men @ line) / max(line @ line, 1.), 0, 1)
        off = np.linalg.norm(u[:, None] * line - men, axis=-1)
        far = float(np.hypot(*line))
        if 0 < here[1] < NET and far >= 12 and (off > 2).all():
            self.free, self.far = self.free + 1, [*self.far, far][-HALF:]
        else:
            self.free, self.far = 0, []
        return self.man if self.free >= HALF and (self.far[0] - far) * 30 / (HALF - 1) < SPEED else -1


class Helping(Shift):
    """The hook of a match for one shift in which the teacher helps. gave: a row of ten marks for each decision, see GAVE."""

    def __init__(self, play, ticks, red=None, blue=None, first=None, everybody=False, road=True, **more):
        """first: the slot of a man who has a free road from the first moment (research/weak_spots/roads.py). everybody: a man without a mate too (duet.py)."""
        super().__init__(play, ticks, red, blue, **more)
        self.may, self.gave, self.road = self.mask.copy(), [], Road(play.roles) if road else None
        for k in () if everybody else alone(play.roles):
            self.may[5 * k:5 * k + 4] = False
        self.left, self.why, self.busy = np.zeros(10, int), np.zeros(10, int), np.zeros(10, int)
        if first is not None and self.may[first]:
            self.left[first], self.why[first] = ROAD, 2

    def step(self, frame, commands, wrists, record=None):
        out, path = super().step(frame, commands, wrists, record)
        ear, stands = house.HEARD[-1], self.road.look(frame) if self.road else -1
        busy = ear.busy[-1]
        for i in np.flatnonzero(self.may):
            swing, sent = busy[i] in SWING, ear.sent[i // 5]
            if frame.b[i, 3]:                                       # he lies on the ice
                self.left[i] = 0
            elif swing and (busy[i] != self.busy[i] or sent == self.n - 1):     # he begins. His first order counts already
                self.left[i], self.why[i] = LENGTH, 1
            elif self.why[i] == 1 and not swing:
                self.left[i] = 0
            elif i == stands and not self.left[i]:
                self.left[i], self.why[i] = ROAD, 2
            if self.left[i]:
                self.left[i] -= 1
                out[i, :8] = commands[i, :8]
                self.tell(i, commands[i, :8])
            else:
                self.why[i] = 0
        self.busy = busy.copy()
        self.gave.append(self.why.astype("i1"))
        return out, path

    def tell(self, i, order):
        """Our brain remembers the order that was given in its seat, not the one that it had in mind."""
        import torch
        from . import net
        agent = self.controllers[i // 5]
        if hasattr(agent, "memory") and hasattr(agent, "brain"):
            with torch.inference_mode():
                agent.memory[0, i % 5, agent.brain.cells:agent.brain.cells + 4] = (net.encode(torch.from_numpy(order.copy())[None])[0] + 1).to(agent.memory)


@contextmanager
def lent(first=None, everybody=False, road=True):
    """Shifts of research.teamplay.play.leg inside of this are played with help. The list that it gives gets the hook of each of them.
    road: he also takes the seat of every man who gets a free road to the net in play. The loop does without since DUET-1: those ways ended where they began.
    first: the man of a shift that begins with a ready free road. There his help brought 12 shots and 3 goals in 29 shifts of 10 s (CLAUDE-REFEREE, loop 2)."""
    from research.teamplay import play as stage
    shift, hooks = stage.Shift, []

    def hook(*args, **more):
        hooks.append(Helping(*args, first=first, everybody=everybody, road=road, **more))
        return hooks[-1]

    stage.Shift = hook
    try:
        yield hooks
    finally:
        stage.Shift = shift


def shown(gave):
    """What he showed in a shift: from which decision to which, one row for each piece and seat. gave: T, 2, 4."""
    out = []
    for side, j in np.argwhere(gave.any(0)):
        cut = np.flatnonzero(np.diff(np.concatenate([[0], gave[:, side, j], [0]])))
        out += [(int(a), int(b)) for a, b in zip(cut, cut[1:]) if gave[a, side, j]]
    return out


def arrivals(s, seats):
    """How the skaters in these seats (2, 4) come to a loose puck, as CODEX counts it (issue 23): how often, how often one has it within half
    a second, and how often his blade stays more than 15 cm above the ice all that time.

    He comes nearer than 3 m to a low and slow puck in front of him that nobody has had for a third of a second. No mate is nearer and no
    rival within 5 m of it. The first second of a shift does not count."""
    from .corpus import happened
    puck, body, T = s["puck"], s["body"], len(s["puck"])
    owner, man, out = happened(puck, body, s["flag"][..., 3], s["roles"])[0], np.isin(s["roles"], (1, 2)), [0, 0, 0]
    gap = puck[:, None, [0, 2]] - body[..., :2]
    far, ahead = np.where(man, np.linalg.norm(gap, axis=-1), 99.), (gap * body[..., 4:6]).sum(-1) > 0
    calm = (puck[:, 1] < .5) & (np.hypot(puck[:, 3], puck[:, 5]) < 8)
    for side, j in np.argwhere(seats):
        i, ours, theirs = 5 * side + j, slice(5 * side, 5 * side + 4), slice(5 - 5 * side, 9 - 5 * side)
        for t in np.flatnonzero((far[1:, i] <= 3) & (far[:-1, i] > 3)) + 1:
            if 30 <= t <= T - 15 and calm[t] and ahead[t, i] and (owner[t - 9:t + 1] < 0).all() and far[t, theirs].min() >= 5 and far[t, i] <= far[t, ours].min():
                out = [n + int(x) for n, x in zip(out, (1, (owner[t:t + 15] == i).any(), (body[t:t + 15, i, 8] > .15).all()))]
    return out


def swings(s, seats):
    """The passes and shots that he began in these seats (2, 4), and how many of them are whole in the lesson. One that the end cuts off is not counted."""
    begun = whole = 0
    for side, j in np.argwhere(seats):
        busy, sure, T = s["busy"][:, side, j], s["mask"][:, side, j], len(s["busy"])
        cut = np.flatnonzero(np.diff(np.concatenate([[-1], busy, [-1]])))
        for a, b in zip(cut, cut[1:]):
            if busy[a] in SWING and b < T:
                begun, whole = begun + 1, whole + bool(sure[a:b].all())
    return [begun, whole]
