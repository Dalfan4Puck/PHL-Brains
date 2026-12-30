"""The stick angles that people gave. A recording shows the blade, the keys and the roll, but not where the mouse pointed.

    aim, sure, off = infer(body, flag, hand, roles, start)

The arrays are those of README.md, T ticks at 30 Hz: body T,10,13  flag T,10,7  hand T,10 or 10  roles T,10 or 10. start is
where the unbroken stretches begin, as in research.replays (without it the whole recording is one stretch). Back come
    aim   T,10,2   pitch and yaw in degrees, the target of the decision at that tick: the blade follows in the next three ticks
    sure  T,10     true where the angles can be trusted: not fallen, not at an end of a stretch, and the stick rule agrees
    off   T,10     metres between the recorded blade and the blade that the stick rule makes out of the angles

How: no network. The stick rule of benchmarks/pond is turned round. The angles that would hold the blade where it is two
ticks later are the first guess. Then the rule plays them along the recorded skater, and what is missing at the
blade goes back into the angles, three times. NumPy only, a few seconds for a game.

    python -m research.brain.wrists G085 G086             # games of people: how far is the blade off?
    python -m research.brain.wrists local/rink/s5-dev.zip # match files of bots (needs PyTorch): how many degrees are the angles off?
"""
import sys

import numpy as np

# Where an aim puts the blade and the spring that pulls the blade there. Both from benchmarks/pond.
SPRING = 2.35847, -1.86497, .501738, .105456, -.076831, -.023882, .066
OFF, AHEAD, TOP, LENGTH, FLOOR, H = .50, .30, 1.50, 2.50, .0286, .01
# How the body leans and sinks. Read off 148 skaters of the match files. Both are springs: speeding up = pull * (goal - now) - brake * pace.
# He leans ahead with his speed and into a turn with speed ahead * turn, in a slide half as much. The spring acts in the axes of the rink.
LEAN = .01474, .01102, .00539, 54.4, 9.36               # ahead per m/s, to the side per m/s2, the same in a slide, pull, brake
SINK = .031, -.240, 91.2, 7.20                          # the height on his feet, in a long slide, pull, brake
KEEPER = .029, .03, -.27                                # a goalie holds his stick higher. In his slide the hand and the body drop
LOW, HIGH = np.array([-25., -92.5], "f4"), np.array([80., 92.5], "f4")
COUNT = 3, 4, 3                                         # steps of 10 ms per tick, in turn. In people's games the long tick may stand elsewhere, see rhythm
WINDOW, WARM, REST = 147, 30, 6                         # ticks per piece of a game, how many only warm the springs up, and how many only look ahead
ROUNDS, RIDGE = 3, .1                                   # how often the error goes back, and how careful
AIR = .06                                               # above this height nothing lifts the blade, in metres


def cross(a, b):
    return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class Arm:
    """N skaters along their recorded way, T ticks. All vectors stand first: 3,..."""

    def __init__(self, body, flag, hand, goalie=False, long=1):
        """long: the long tick of 40 ms is the first, second or third of every three: 0, 1 or 2."""
        T, N = body.shape[:2]
        goalie = np.broadcast_to(np.asarray(goalie), N)
        n = np.where(np.arange(T - 1) % 3 == long, 4, 3)
        self.T, self.N, self.n, self.hand = T, N, n, np.asarray(hand, "f4")
        k = np.r_[0, np.repeat(np.arange(T - 1), n)]    # row 0 is the first tick itself, then one row for every 10 ms
        s = np.concatenate([[0], *(np.arange(1, m + 1) / m for m in n)]).astype("f4")
        self.k, self.s, self.end = k, s, np.r_[0, np.cumsum(n)]
        mix = lambda a: a[k] + (a[k + 1] - a[k]) * s[:, None]
        yaw = np.unwrap(np.arctan2(body[..., 4], body[..., 5]).astype(float), axis=0)
        self.turn = np.gradient(yaw, 1 / 30, axis=0).astype("f4")
        yaw, vx, vz, turn = mix(yaw), mix(body[..., 2]), mix(body[..., 3]), mix(self.turn)
        fx, fz = np.sin(yaw).astype("f4"), np.cos(yaw).astype("f4")
        slide = flag[..., 1] > 0
        down = slide[np.minimum(k + (s > 0), T - 1)]    # the keys of a tick hold for the way to it
        self.up_down(down, goalie)
        ahead, side = LEAN[0] * np.hypot(vx, vz), np.where(down, LEAN[2], LEAN[1]) * (vx * fx + vz * fz) * turn
        gx, gz = fx * ahead + fz * side, fz * ahead - fx * side
        ux, uz = np.empty_like(gx), np.empty_like(gx)
        x, z, dx, dz = gx[0], gz[0], 0 * gx[0], 0 * gx[0]
        ux[0], uz[0] = x, z
        for i in range(1, len(k)):
            dx = dx + H * (LEAN[3] * (gx[i] - x) - LEAN[4] * dx)
            dz = dz + H * (LEAN[3] * (gz[i] - z) - LEAN[4] * dz)
            x, z = x + H * dx, z + H * dz
            ux[i], uz[i] = x, z
        uy = np.sqrt(np.maximum(0, 1 - ux * ux - uz * uz))
        along = fx * ux + fz * uz
        front = np.stack([fx - ux * along, -uy * along, fz - uz * along])
        front /= np.sqrt((front * front).sum(0))
        up = np.stack([ux, uy, uz])
        self.right, self.up, self.front = cross(up, front), up, front                          # 3,K,N each
        self.top = (TOP + goalie * (KEEPER[0] - KEEPER[1] * down)).astype("f4")                 # K,N
        self.floor = (FLOOR + goalie * KEEPER[0]).astype("f4")
        self.place = np.stack([mix(body[..., 0]), self.high, mix(body[..., 1])]).astype("f4")
        self.tall = np.stack([self.right[1], up[1], front[1]])                                 # the way up, seen from the body
        old = lambda v: np.concatenate([v[:, :1], v[:, :-1]], 1)
        gain = lambda v: np.diff(v, axis=0, prepend=v[:1]) * 100
        ax, az, back = gain(vx), gain(vz), [old(v) for v in (self.right, up, front)]
        self.pull = np.stack([-(v[0] * ax + v[2] * az) for v in back]).astype("f4")
        self.spin = (np.stack([v[1] for v in back]) * turn).astype("f4")
        self.kick = (np.stack([v[1] for v in back]) * gain(turn)).astype("f4")
        turned = lambda a, t: np.stack([(a * v[:, self.end[t]]).sum(0) for v in (self.right, self.up, self.front)])
        self.at = turned(np.moveaxis(body[..., 7:10], -1, 0) - self.place[:, self.end], slice(None))     # the blade at the ticks, 3,T,N
        self.go = []                                    # and its speed at the first two ticks, all in the axes of the leaning body
        for t in (0, 1):
            rush = np.stack([body[t, :, 10] - body[t, :, 2], body[t, :, 11], body[t, :, 12] - body[t, :, 3]])
            self.go.append(turned(rush, t) - cross(self.tall[:, self.end[t]] * self.turn[t], self.at[:, t]))

    def up_down(self, down, goalie):
        """The height of the body at every 10 ms."""
        goal = np.where(down, np.where(goalie, KEEPER[2], SINK[1]), SINK[0]).astype("f4")
        self.high, y, w = np.empty_like(goal), goal[0], 0 * goal[0]
        for i, g in enumerate(goal):
            if i:
                w = w + H * (SINK[2] * (g - y) - SINK[3] * w)
                y = y + H * w
            self.high[i] = y

    def spot(self, aim, i):
        """Where an aim (N,2) puts the blade in the axes of the body. The ice lifts it."""
        p, y = np.radians(aim[:, 0]), np.radians(aim[:, 1])
        c = LENGTH * np.cos(p)
        g = np.stack([c * np.sin(y) - self.hand * OFF, self.top[i] - LENGTH * np.sin(p), c * np.cos(y) + AHEAD])
        return g + np.maximum(self.floor - (g * self.tall[:, i]).sum(0) - self.place[1, i], 0) * self.tall[:, i]

    def swing(self, aim):
        """Play the aims (T,N,2): aim[t] is reached evenly between the ticks t - 1 and t. The blade at the ticks, in the body: 3,T,N.
        It starts with the place and the speed that were recorded."""
        W, y1, now = SPRING, self.at[:, 0], aim[0]
        v, more = self.go[0] * H, (self.go[1] - self.go[0]) / self.n[0] * H
        y2, y3 = y1 - v + more / 2, y1 - 2 * v + 2 * more
        g1 = self.spot(now, 0)
        g2 = 2 * g1 - self.spot(now + (aim[1] - now) / self.n[0], 0)
        out, t = np.empty((3, self.T, self.N), "f4"), -1
        out[:, 0] = y1
        for i in range(1, len(self.k)):
            if self.k[i] != t:
                t, old = self.k[i], now
                to = aim[t + 1]
            now = old + (to - old) * self.s[i]
            g, spin = self.spot(now, i), self.spin[:, i]
            pull = self.pull[:, i] - cross(spin, cross(spin, y1) + (y1 - y2) * (2 / H)) - cross(self.kick[:, i], y1)
            y = W[0] * y1 + W[1] * y2 + W[2] * y3 + W[3] * g + W[4] * g1 + W[5] * g2 + W[6] * H * H * pull
            y1, y2, y3, g1, g2 = y.astype("f4"), y1, y2, g, g1
            if self.s[i] == 1:
                out[:, t + 1] = y1
        return out


def rhythm(body):
    """Which of every three ticks is the long one, for each tick T of an unbroken stretch: 0, 1 or 2.

    The game makes 100 steps a second and a recording has 30 ticks, so ticks last 3, 4, 3 steps. A stretch of people starts
    anywhere in this rhythm, and about twice a minute it slips. The way of all skaters through their speed tells the steps."""
    b, T = body.astype("f8"), len(body)
    way, change = b[1:, :, :2] - b[:-1, :, :2], np.abs(b[1:, :, 2:4] - b[:-1, :, 2:4]).max(-1)
    v = (b[1:, :, 2:4] + b[:-1, :, 2:4]) / 2
    use = ((v * v).sum(-1) > 4) & (change < .6) & ((way * way).sum(-1) < 1)
    top, low = ((way * v).sum(-1) * use).sum(1), ((v * v).sum(-1) * use).sum(1)
    n = np.where(low > 4, 100 * top / np.maximum(low, 1e-9), 0)
    clear, votes = np.abs(n - 3.5) < .8, np.zeros((3, T))
    for k in range(3):                                  # the ticks half a second around decide together
        vote = np.where((n > 3.5) == (np.arange(T - 1) % 3 == k), 1., -1.) * clear
        votes[k, :-1] = np.convolve(vote, np.ones(31))[15:-15]
    best = votes.argmax(0)
    top = np.sort(votes, 0)                             # where nobody moves or the vote is close, the last clear one counts
    known = np.maximum.accumulate(np.where(top[2] - top[1] >= 8, np.arange(T), -1))
    return np.where(known >= 0, best[np.maximum(known, 0)], 1)


def shift(a, k):
    """a at the ticks k later, along the axis before the last. The ends repeat."""
    T = a.shape[-2]
    return a[..., np.clip(np.arange(T) + k, 0, T - 1), :]


def aims(arm, g, e):
    """The angles that put the blade at g (3,T,N in the axes of the body at the steps e): the stick rule the other way round."""
    up = arm.tall[:, e]
    d = np.stack([g[0] + arm.hand * OFF, g[1] - arm.top[e], g[2] - AHEAD])                        # from the top hand to the blade
    along = (d * up).sum(0)
    under = along + np.sqrt(np.maximum(along ** 2 + LENGTH ** 2 - (d * d).sum(0), 0))             # how far the ice has lifted it
    air = np.clip(((g * up).sum(0) + arm.place[1, e] - arm.floor) / AIR, 0, 1)
    d = d - np.maximum(under, 0) * (1 - air) * up
    pitch, yaw = np.arctan2(-d[1], np.hypot(d[0], d[2])), np.arctan2(d[0], d[2])
    return np.clip(np.degrees(np.stack([pitch, yaw], -1)), LOW, HIGH).astype("f4")


def undo(ridge=RIDGE, back=2, ahead=5):
    """The numbers c that turn a missing piece of blade into a missing piece of aim: aim(t) = sum of c[k] blade(t + k).
    aim(t) is reached at the tick t."""
    W, answers = SPRING, []
    for phase in range(3):                              # the blade at the next ticks when the aim is off for one tick only
        y, g, line, old = [0.] * 3, [0.] * 2, [], 0.
        for q in range(14):
            n = COUNT[(phase + q) % 3]
            for i in range(n):
                a = old + ((q == 0) - old) * (i + 1) / n
                y, g = [W[0] * y[0] + W[1] * y[1] + W[2] * y[2] + W[3] * a + W[4] * g[0] + W[5] * g[1], *y[:2]], [a, g[0]]
            line.append(y[0])
            old = float(q == 0)
        answers.append(line)
    h, ks, lags = np.mean(answers, 0), np.arange(-back, ahead + 1), np.arange(-12, 13)
    A = np.array([[h[k - g] if 0 <= k - g < 14 else 0. for k in ks] for g in lags])
    return dict(zip(ks.tolist(), np.linalg.solve(A.T @ A + ridge * np.eye(len(ks)), A.T @ (lags == 0))))


def solve(arm, rounds=ROUNDS):
    """The aims T,N,2 that are reached at the ticks, and what is still wrong at the blade in metres, 3,T,N."""
    later = np.minimum(np.arange(arm.T) + 1, arm.T - 1)
    aim, c, e = aims(arm, arm.at[:, later], arm.end[later]), undo(), arm.end
    for _ in range(rounds):
        wrong = arm.at - arm.swing(aim)
        p, y = np.radians(aim[..., 0]), np.radians(aim[..., 1])
        far = LENGTH * np.cos(p)
        g = np.stack([far * np.sin(y) - arm.hand * OFF, arm.top[e] - LENGTH * np.sin(p), far * np.cos(y) + AHEAD])
        g = g + np.maximum(arm.floor - (g * arm.tall[:, e]).sum(0) - arm.place[1, e], 0) * arm.tall[:, e]
        aim = aims(arm, g + sum(q * shift(wrong, k) for k, q in c.items()), e)
    return aim, arm.at - arm.swing(aim)


def infer(body, flag, hand, roles, start=None, rounds=ROUNDS):
    T = len(body)
    hand, roles = (np.broadcast_to(np.asarray(v), (T, 10)) for v in (hand, roles))
    start = np.array([0, T]) if start is None else np.asarray(start)
    aim, sure, off = np.zeros((T, 10, 2), "f4"), np.zeros((T, 10), bool), np.full((T, 10), np.nan, "f4")
    step, where, whom, first, last, long = WINDOW - WARM - REST, [], [], [], [], []
    parts = []                                          # a stretch ends where the rhythm slips
    for a, b in zip(start[:-1], start[1:]):
        if b - a >= 8:
            place = rhythm(body[a:b])
            cut = [0, *(np.flatnonzero(np.diff(place)) + 1), b - a]
            parts += [(a + p, a + q, (place[p] - p) % 3) for p, q in zip(cut[:-1], cut[1:])]
    for a, b, beat in parts:
        if b - a < 8:
            continue
        for at in range(a, b, step):
            if at > a and at + WARM >= b:
                break
            for i in np.flatnonzero(roles[a] > 0):
                where.append(at), whom.append(i), first.append(0 if at == a else WARM), last.append(b), long.append(beat)
    where, whom, first, last, long = (np.array(v, int) for v in (where, whom, first, last, long))
    for some in [part for beat in range(3) for part in np.array_split(np.flatnonzero(long == beat), max(1, (long == beat).sum() // 1500)) if len(part)]:
        t = np.minimum(where[some] + np.arange(WINDOW)[:, None], last[some] - 1)
        i = np.broadcast_to(whom[some], t.shape)
        arm = Arm(body[t, i], flag[t, i], hand[t[0], i[0]], roles[t[0], i[0]] == 3, long[some[0]])
        got, wrong = solve(arm, rounds)
        got = np.concatenate([got[1:], got[-1:]])       # the decision at a tick is reached at the next one
        wrong = np.sqrt((wrong * wrong).sum(0))
        fine = np.arange(WINDOW)[:, None]
        fine = (fine >= first[some]) & (fine < WINDOW - REST) & (where[some] + fine < last[some])
        aim[t[fine], i[fine]], off[t[fine], i[fine]] = got[fine], wrong[fine]
        down = flag[t, i, 3] > 0
        good = (where[some] + np.arange(WINDOW)[:, None] < last[some] - 3) & (np.arange(WINDOW)[:, None] > 1)
        for k in range(-2, 4):
            good = good & ~shift(down, k) & (shift(wrong, k) < .10 if k in (0, 1, 2) else True)
        sure[t[fine], i[fine]] = good[fine]
    return aim, sure, off


def say(label, off, sure, degrees=None):
    q = lambda v: " ".join(f"{x:.2f}" for x in np.quantile(v, [.5, .75, .9, .99])) if len(v) else "nobody"
    print(f"{label}: {len(off)} ticks, trusted {sure.mean():.1%}. Quantiles 50 75 90 99%. Blade off in cm {q(100 * off[np.isfinite(off)])}"
          + (f", trusted ones: pitch {q(degrees[sure][:, 0])}, yaw {q(degrees[sure][:, 1])} degrees" if degrees is not None else ""), flush=True)


def tapes(path):
    """A match file of bots: body, flag, hand, roles and the true targets of every leg."""
    import io
    from zipfile import ZipFile

    from phl_brains.ctu.protocol import timing

    from .see import compact
    with ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".npz")):
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as d:
                b, commands, path_ = d["b"], d["commands"], d["wrists"]
            aim, end = commands[:, :, 6:8].copy(), 0
            for t in range(len(aim)):
                end += timing(t)
                own = path_[end - 1, :, 0] > 0          # the hands of a brain may set every 10 ms. Then the last one counts
                aim[t, own] = path_[end - 1, own, 2:]
            b = b[:len(aim)]
            yield *compact(b), np.where(b[..., 0] == 0, 0, np.where(b[..., 2] > 0, 3, 1)), aim


def main():
    import time
    for name in sys.argv[1:] or ["G085"]:
        t = time.time()
        if name.endswith(".zip"):
            out = []
            for body, flag, hand, roles, true in tapes(name):
                aim, sure, off = infer(body, flag, hand, roles)
                out.append((roles, sure, off, np.abs(aim - true)))
            roles, sure, off, wrong = (np.concatenate(v) for v in zip(*out))
        else:
            if name > "G112":
                raise SystemExit("That game stays closed.")
            from research.replays import load
            g = load(name)
            roles, wrong = np.broadcast_to(np.array([1, 1, 1, 1, 3] * 2), (len(g.puck), 10)), None
            aim, sure, off = infer(g.body, g.flag, np.repeat(g.hand, np.diff(g.start), 0), roles, g.start)
        for who, role in (("skaters", 1), ("goalies", 3)):
            on = roles == role
            say(f"{name} {who}, {time.time() - t:.0f} s", off[on], sure[on], None if wrong is None else wrong[on])


if __name__ == "__main__":
    main()
