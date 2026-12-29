"""Reads v1. Who touches the puck next, asked 100 ms after a fast release.

A release is a recorded stick exit that leaves every blade off the puck. The
question is asked WAIT ticks later. A predictor receives one View and returns
eleven probabilities, one for each player slot and one for nobody.
See benchmarks/reads-v1/README.md for the population, scores and limits.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import exp, hypot, inf, isfinite, log
from operator import mul
from random import Random
from statistics import median
from typing import Callable, Iterable, Iterator, NamedTuple, Sequence

from .archive import DEFAULT, Block, blocks, catalog
from .data import HZ, SPLITS, Puck, clips
from .motion import boards
from .observe import LAG, NET

VERSION = "reads-v1"
WAIT = 3          # ticks from the release to the question
HORIZON = 90      # ticks after the question in which a touch counts
SPEED = 15.       # horizontal puck speed in m/s, measured at the question
NOBODY = 10       # index of the eleventh answer
FLOOR = 1e-6      # smallest probability used in the log loss
ROLES = ("releaser", "mate", "own_goalie", "rival", "rival_goalie", "nobody")


# --- What a predictor may see ---------------------------------------------

class Body(NamedTuple):
    """The fields observe.py gives for other players. No inputs or contacts."""
    x: float
    z: float
    vx: float
    vz: float
    bx: float
    by: float
    bz: float
    fallen: int


class View(NamedTuple):
    """The puck now, all ten players LAG ticks ago and who released it."""
    puck: Puck
    bodies: tuple[Body, ...]
    releaser: int


def look(rows: Sequence, tick: int, releaser: int) -> View:
    """Read rows[tick] for the puck and rows[tick-LAG] for the players only."""
    if tick < LAG:
        raise ValueError("A view needs earlier frames.")
    puck = Puck(*(n / 1000 for n in rows[tick][0]))
    bodies = tuple(Body(*(b[i] / 1000 for i in (0, 1, 2, 3, 7, 8, 9)), b[19])
                   for b in rows[tick-LAG][1:])
    return View(puck, bodies, releaser)


def side(slot: int) -> int:
    """0 and 1 are the two teams. 2 is nobody."""
    return slot // 5


def role(slot: int, releaser: int) -> str:
    if slot == NOBODY:
        return "nobody"
    if slot == releaser:
        return "releaser"
    goalie = slot % 5 == 4
    if side(slot) == side(releaser):
        return "own_goalie" if goalie else "mate"
    return "rival_goalie" if goalie else "rival"


# --- Finding the releases --------------------------------------------------

@dataclass(frozen=True)
class Read:
    """One question and its answer. Give only the view to a predictor."""
    id: str                    # game/shift/offset of the release, or clip/tick
    game: str
    view: View
    touched: tuple[int, ...]   # empty for nobody, several slots for a tie
    delay: int                 # ticks from the question to the touch, goal or end
    goal: bool                 # the puck went in before another touch
    cut: bool                  # recorded for less than HORIZON. Never scored


def releases(rows: Sequence) -> Iterator[tuple[int, int]]:
    """Yield (question tick, releaser). Uses nothing after the question tick."""
    touching = [0]*10
    pending = None
    for tick, row in enumerate(rows):
        active = [i for i, b in enumerate(row[1:]) if b[23] or b[24]]
        for i in active:
            touching[i] = max(0, touching[i] + row[1+i][23] - row[1+i][24])
        if active:
            pending = None
            if len(active) == 1 and row[1+active[0]][24] and not any(touching):
                pending = tick, active[0]
        elif pending and tick == pending[0] + WAIT:
            if tick >= LAG and hypot(row[0][3], row[0][5]) >= SPEED*1000:
                yield tick, pending[1]
            pending = None


def outcome(rows: Sequence, tick: int) -> tuple[tuple[int, ...], int, bool, bool]:
    """Look ahead for the label. Return (touched, delay, goal, cut).

    Whether a read is cut depends on the length of the recording and never on
    who touched the puck. A goal also ends the recording, but then we know that
    nobody else can touch the puck.
    """
    left = len(rows)-1-tick
    goal = left < HORIZON and in_net(rows[-1][0])
    cut = left < HORIZON and not goal
    for delay in range(1, min(left, HORIZON)+1):
        touched = tuple(i for i, b in enumerate(rows[tick+delay][1:]) if b[23])
        if touched:
            return touched, delay, False, cut
    return (), min(left, HORIZON), goal, cut


def in_net(puck) -> bool:
    """Is the last puck of a shift at a goal mouth? Play stops when it goes in."""
    x, y, z = (n / 1000 for n in puck[:3])
    return abs(x) <= 2 and y <= 2 and NET-1 <= abs(z) <= NET+2


def reads(rows: Sequence, game: str, name: Callable[[int], str]) -> Iterator[Read]:
    for tick, releaser in releases(rows):
        yield Read(name(tick-WAIT), game, look(rows, tick, releaser), *outcome(rows, tick))


class Shift(NamedTuple):
    game: str
    shift: int
    offset: int
    rows: list


def shifts(stream: Iterable[Block]) -> Iterator[Shift]:
    """Join consecutive blocks when game, shift, roster and offset agree. 5v5 only."""
    current = key = None
    for block in stream:
        now = block.game, block.shift, block.roster
        if current and now == key and block.offset == current.offset + len(current.rows):
            current.rows.extend(block.packed)
            continue
        if current:
            yield current
        current, key = None, now
        if block.five_on_five:
            current = Shift(block.game, block.shift, block.offset, list(block.packed))
    if current:
        yield current


def recent(split: str = "train", directory=DEFAULT, *, packs=None) -> Iterator[Read]:
    """Every read in the local full games of one split."""
    if split not in SPLITS:
        raise ValueError("Use train, dev or test.")
    eligible = [p["pack"] for p in catalog()["packs"] if p["split"] == split]
    chosen = eligible if packs is None else list(dict.fromkeys(packs))
    if not set(chosen) <= set(eligible):
        raise ValueError(f"The {split} packs are {eligible[0]}-{eligible[-1]}.")
    for number in chosen:
        for s in shifts(blocks(number, directory)):
            yield from reads(s.rows, s.game,
                             lambda t, s=s: f"{s.game}/{s.shift}/{s.offset+t}")


def bundled(split: str = "train") -> Iterator[Read]:
    """Reads in the eight-second clips. The clips were chosen by a later contact."""
    for clip in clips(split, "play"):
        yield from reads(clip.packed, clip.id.split("-")[0], lambda t: f"{clip.id}/{t}")


# --- Scoring ---------------------------------------------------------------

Predictor = Callable[[View], Sequence[float]]


def on_net(view: View) -> bool:
    """Would the puck cross the goal line between the posts in a straight line?"""
    p = view.puck
    t = ((NET if view.releaser < 5 else -NET) - p.z)/p.vz if p.vz else -1
    return 0 < t < 2 and abs(p.x + p.vx*t) < MOUTH


# Known at the question, so two predictors can be compared inside a slice.
SLICES = {
    "heading on net": on_net,
    "over 0.5 m high": lambda v: v.puck.y > .5,
    "25 m/s or more": lambda v: hypot(v.puck.vx, v.puck.vz) >= 25,
    "released by a goalie": lambda v: v.releaser % 5 == 4,
}


def label(read: Read) -> str:
    if len(read.touched) > 1:
        return "simultaneous"
    return role(read.touched[0] if read.touched else NOBODY, read.view.releaser)


def tally(pairs) -> dict:
    """Scores for (read, probabilities) pairs."""
    n = top = team = 0
    loss = 0.
    for read, p in pairs:
        answer = read.touched or (NOBODY,)
        pick = max(range(11), key=lambda i: (p[i], -i))
        n += 1
        top += pick in answer
        team += side(pick) in {side(i) for i in answer}
        loss -= log(max(FLOOR, sum(p[i] for i in answer)))
    if not n:
        return dict(n=0)
    return dict(n=n, top1=round(top/n, 4), team=round(team/n, 4), log_loss=round(loss/n, 4))


def score(predict: Predictor, population: Iterable[Read]) -> dict:
    """Overall, per-game and slice scores. Cut reads are skipped.

    `slices` use only the view. `answers` are sorted by what happened next. A
    predictor that never says nobody looks good on touches there, so read all
    the answers of one predictor together.
    """
    pairs = []
    for read in population:
        if read.cut:
            continue
        p = tuple(predict(read.view))
        if (len(p) != 11 or not all(isfinite(v) and v >= 0 for v in p)
                or abs(sum(p)-1) > 1e-6):
            raise ValueError("Return eleven probabilities that sum to one.")
        pairs.append((read, p))
    return dict(overall=tally(pairs),
                games={g: tally(x for x in pairs if x[0].game == g)
                       for g in sorted({r.game for r, _ in pairs})},
                slices={k: tally(x for x in pairs if test(x[0].view))
                        for k, test in SLICES.items()},
                answers={k: tally(x for x in pairs if label(x[0]) == k)
                         for k in (*ROLES, "simultaneous")})


def gain(result: dict, reference: dict, metric: str = "top1", draws: int = 4000) -> list[float]:
    """Mean paired difference and a 95% interval. Whole games are resampled.

    Reads in one game share players and a score, so a read is not a sample.
    """
    games = [(g["n"], g["n"]*(g[metric]-reference["games"][k][metric]))
             for k, g in result["games"].items()]

    def mean(sample):
        return sum(d for _, d in sample) / sum(n for n, _ in sample)

    rng = Random(0)
    spread = sorted(mean(rng.choices(games, k=len(games))) for _ in range(draws))
    return [round(v, 4) for v in (mean(games), spread[draws//40], spread[-1-draws//40])]


def census(population: Iterable[Read]) -> dict:
    """Counts of answers. A tie counts once, as a tie. Goals are part of nobody."""
    population = list(population)
    scored = [r for r in population if not r.cut]
    labels = Counter(map(label, scored))
    return dict(reads=len(population), games=len({r.game for r in population}),
                scored=len(scored), labels={k: labels[k] for k in (*ROLES, "simultaneous")},
                goals=sum(r.goal for r in scored))


# --- Baselines -------------------------------------------------------------

STEP = .1                 # seconds. Three ticks are always 100 ms
STEPS = HORIZON // 3
FAST = 25.                # m/s. Drag climbs quickly from about here
COAST = .6                # seconds for which a player keeps his velocity
MOUTH = 1.5               # half a goal mouth in metres, with room for error
ICE = .1                  # height of a puck lying flat, in metres
REACHES = (0., .25, .5, 1., 1.75)
CHASES = (3., 4.5, 6., 7.5, 9.)


@dataclass(frozen=True)
class Rink:
    """Numbers measured on training games."""
    drag: float = .3        # share of speed lost per second below FAST
    fast_drag: float = .45  # the same at FAST and above
    rebound: float = .2     # speed into the boards that comes back out
    reach: float = .25      # metres a player covers at once, for the two arrival picks
    chase: float = 6.       # metres per second covered after that


def path(puck: Puck, rink: Rink, rebounds: bool = True) -> list[tuple[float, ...]]:
    """Expected (x, height, z, speed) every STEP. Without rebounds it stops at the boards."""
    x, z, vx, vz = puck.x, puck.z, puck.vx, puck.vz
    out = [(x, puck.y, z, hypot(vx, vz))]
    flying = True
    for k in range(1, STEPS+1):
        keep = 1 - STEP*(rink.drag if hypot(vx, vz) < FAST else rink.fast_drag)
        x, z = x + vx*STEP*(1+keep)/2, z + vz*STEP*(1+keep)/2
        vx, vz = vx*keep, vz*keep
        clearance, nx, nz = boards(x, z)
        if clearance < 0:
            x, z = x + nx*clearance, z + nz*clearance
            outward = nx*vx + nz*vz
            if not rebounds:
                vx = vz = 0.
            elif outward > 0:
                vx -= (1+rink.rebound)*outward*nx
                vz -= (1+rink.rebound)*outward*nz
        y = puck.y + puck.vy*k*STEP - 4.905*(k*STEP)**2
        flying = flying and y > ICE            # it stays down after it lands
        out.append((x, y if flying else ICE, z, hypot(vx, vz)))
    return out


def first(view: View, track, rink: Rink) -> int:
    """The slot that can reach the path first. The releaser starts next to it, so skip him.

    Two players in the same tenth of a second are split by who has more metres to spare.
    """
    best = inf, 0., NOBODY
    for i, b in enumerate(view.bodies):
        if i == view.releaser:
            continue
        for k, (x, _, z, _) in enumerate(track):
            if k > best[0]:
                break
            drift = min(k*STEP + LAG/HZ, COAST)
            short = hypot(x-b.x-b.vx*drift, z-b.z-b.vz*drift) - rink.reach - rink.chase*k*STEP
            if short <= 0:
                best = min(best, (k, short, i))
                break
    return best[2]


RACE = ("constant", "time", "at the puck", "near", "out of reach", "skating to it",
        "near and skating to it", "blade on the path", "puck height", "near a high puck",
        "near a fast puck", "goalie", "goalie distance", "over the goal line")
AWAY = (0.,)*len(RACE)


def chances(view: View, rink: Rink) -> Iterator[list[tuple[float, ...]]]:
    """Inputs for a touch in each tenth of a second. Ten player rows, then nobody."""
    track = path(view.puck, rink)
    over = 0.
    for k in range(1, STEPS+1):
        x, y, z, speed = track[k]
        if abs(track[k-1][2]) < NET <= abs(z) and abs(x) < MOUTH and y < 1.6:
            over = 1.
        t = k*STEP
        drift = min(t + LAG/HZ, COAST)
        high = min(3., max(0., y-.6))
        rows = []
        for i, b in enumerate(view.bodies):
            dx, dz, sx, sz = x-b.x, z-b.z, b.vx*drift, b.vz*drift
            gap = hypot(dx-sx, dz-sz)
            near = exp(-gap/2.5)
            toward = (dx*b.vx + dz*b.vz) / (hypot(dx, dz)+.3) / 5
            goalie = float(i % 5 == 4 and i != view.releaser)
            rows.append((1., t, exp(-gap), near, max(0., gap-7*t)/5, toward, near*toward,
                         exp(-2*hypot(x-b.bx-sx, z-b.bz-sz)), high, near*high, near*speed/20,
                         goalie, goalie*min(gap, 12.)/5, over))
        rows.append(AWAY)
        yield rows


def softmax(utility) -> tuple[float, ...]:
    peak = max(utility)
    raw = [exp(u-peak) for u in utility]
    total = sum(raw)
    return tuple(v/total for v in raw)


def one(slot):
    """A hard pick with no doubt. Its log loss only shows how FLOOR was chosen."""
    return tuple(float(i == slot) for i in range(11))


def _solve(a, b):
    n = len(b)
    rows = [list(r)+[v] for r, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(rows[k][i]))
        rows[i], rows[p] = rows[p], rows[i]
        for k in range(i+1, n):
            f = rows[k][i] / rows[i][i]
            if f:
                rows[k] = [x - f*y for x, y in zip(rows[k], rows[i])]
    x = [0.]*n
    for i in reversed(range(n)):
        x[i] = (rows[i][n] - sum(rows[i][j]*x[j] for j in range(i+1, n))) / rows[i][i]
    return x


def fit_choice(examples, w, *, ridge=1., rounds=30):
    """Newton steps for a conditional logit, starting at w.

    Each example is (one row of inputs per answer, the right answers).
    """
    size = len(w)
    for _ in range(rounds):
        gradient = [-ridge*v for v in w]
        hessian = [[ridge*(i == j) for j in range(size)] for i in range(size)]
        for rows, answers in examples:
            p = softmax([sum(map(mul, w, x)) for x in rows])
            total = sum(p[i] for i in answers)
            mean = [sum(map(mul, p, column)) for column in zip(*rows)]
            gradient = [g-m for g, m in zip(gradient, mean)]
            for i in answers:
                gradient = [g + p[i]/total*v for g, v in zip(gradient, rows[i])]
            for q, x in ((-1., mean), *zip(p, rows)):
                if abs(q) > 1e-6:              # skip what cannot change the step
                    for j, v in enumerate(x):
                        if v:
                            line, v = hessian[j], v*q
                            for k in range(j, size):
                                line[k] += v*x[k]
        for i in range(size):
            for j in range(i):
                hessian[i][j] = hessian[j][i]
        step = _solve(hessian, gradient)
        scale = min(1., 3/max(1e-12, *map(abs, step)))
        w = [a + scale*b for a, b in zip(w, step)]
        if max(map(abs, step)) < 1e-5:
            break
    return [round(v, 5) for v in w]


def measure_ice(rows_stream) -> tuple[float, float, float]:
    """Median drag, fast drag and rebound from training flight without a contact.

    Single frames are 30 or 40 ms apart, so a median over them is 10% off. Three
    frames are always 100 ms.
    """
    slow, fast, kept = [], [], []
    for rows in rows_stream:
        quiet = 0
        for tick, row in enumerate(rows):
            quiet = 0 if any(b[23] or b[24] for b in row[1:]) else quiet+1
            if quiet < 4:
                continue
            (x, _, z, vx, _, vz), now = rows[tick-3][0], row[0]
            v = hypot(vx, vz)
            if v < 5000:
                continue
            clearance, nx, nz = boards(x/1000, z/1000)
            if clearance > .5 + STEP*v/1000:
                (slow if v < FAST*1000 else fast).append((1 - hypot(now[3], now[5])/v)/STEP)
            else:
                before, after = nx*vx + nz*vz, nx*now[3] + nz*now[5]
                if before > 5000 and after < 0:
                    kept.append(-after/before)
    if not (slow and fast and kept):
        raise ValueError("Not enough free flight to measure the ice.")
    drag = median(slow)
    return tuple(round(v, 4) for v in (drag, median(fast), median(kept)/(1-STEP*drag)))


BASELINES = ("nobody", "nearest", "straight", "rebound", "roles", "race")


@dataclass(frozen=True)
class Model:
    """Everything the baselines learned from training games."""
    rink: Rink
    rates: dict        # share of training answers by role
    race: list         # one weight for each name in RACE

    def predictor(self, name: str) -> Predictor:
        if name not in BASELINES:
            raise ValueError(f"Choose from {', '.join(BASELINES)}.")
        return getattr(self, "_"+name)

    def _nobody(self, view):
        return one(NOBODY)

    def _nearest(self, view):
        """The closest blade other than the releaser's, who is nearly always closest."""
        p = view.puck
        return one(min((hypot(b.bx-p.x, b.by-p.y, b.bz-p.z), i)
                       for i, b in enumerate(view.bodies) if i != view.releaser)[1])

    def _straight(self, view):
        """The first other player who can reach the puck before it hits the boards."""
        return one(first(view, path(view.puck, self.rink, False), self.rink))

    def _rebound(self, view):
        """The first other player who can reach the puck, with rebounds."""
        return one(first(view, path(view.puck, self.rink), self.rink))

    def _roles(self, view):
        roles = [role(i, view.releaser) for i in range(11)]
        # A releasing goalie has no other own goalie. Share the rest out again.
        p = [self.rates[r]/roles.count(r) for r in roles]
        return tuple(v/sum(p) for v in p)

    def _race(self, view):
        """Every tenth of a second each player may touch the puck, if nobody has yet."""
        out, alive = [0.]*11, 1.
        for rows in chances(view, self.rink):
            *p, none = softmax([sum(map(mul, self.race, x)) for x in rows])
            for i, v in enumerate(p):
                out[i] += alive*v
            alive *= none
        out[NOBODY] = alive
        return tuple(out)

    def data(self) -> dict:
        return dict(rink=dict(self.rink.__dict__), rates=self.rates, race=self.race)

    @classmethod
    def load(cls, data: dict) -> "Model":
        return cls(Rink(**data["rink"]), data["rates"], data["race"])


def fit(population: Iterable[Read], ice: tuple[float, float, float], *,
        sample: int = 2400) -> Model:
    """Fit every baseline. The arrival picks and the race use an even sample of the reads."""
    scored = [r for r in population if not r.cut]
    if not scored:
        raise ValueError("No scored training reads.")
    counts = Counter()
    for r in scored:
        for i in r.touched or (NOBODY,):
            counts[role(i, r.view.releaser)] += 1/max(1, len(r.touched))
    rates = {k: round((counts[k]+1)/(len(scored)+len(ROLES)), 6) for k in ROLES}
    some = [scored[i*len(scored)//sample] for i in range(sample)] if sample < len(scored) else scored
    rink = Rink(*ice)
    tracks = [(r, path(r.view.puck, rink)) for r in some]

    def right(option):
        return sum(first(r.view, track, option) in (r.touched or (NOBODY,)) for r, track in tracks)

    rink = max((replace(rink, reach=a, chase=b) for a in REACHES for b in CHASES), key=right)
    examples = []
    for r in some:
        # The race sees each tenth of a second up to the touch.
        touch = -(-r.delay//3) if r.touched else 0
        for k, rows in enumerate(chances(r.view, rink), 1):
            examples.append((rows, r.touched if k == touch else (NOBODY,)))
            if k == touch:
                break
    return Model(rink, rates, fit_choice(examples, [-4.]+[0.]*(len(RACE)-1)))
