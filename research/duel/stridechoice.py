"""Change the first stride of a threatened backcheck. Controls stay with a neural skater."""

import numpy as np
from phl_brains.ctu import score, geometry as g
from . import escape, mind, turns, melee, scrimmage, breakup, review


FIELDS = scrimmage.FIELDS_OUT + "openCost safety approaching spent endedWith fullHold".split()


def rush(o, belief):
    if (
        o[0, 9] >= 0.5
        or o[0, 18] >= 0.45
        or not 2.20 < o[0, 17] < 9.5
        or o[0, 29] < 0.55
        or o[0, 82] >= 11
        or belief[0, 2] < 0.51
        or belief[0, 1] > 0.30
    ):
        return False
    body, _, vel = mind.relative(o)
    line = o[0, 33:35] - body[0]
    line = line / max(0.05, np.linalg.norm(line))
    depth = float(body[0] @ line)
    speed = float(vel[0] @ line)
    rate = float((vel[0] - o[0, 3:5]) @ line)
    return speed > 1.4 and depth > -1.9 and depth + 0.35 * rate > -1.15


class Step:
    """Called by escape.Options after the same three warm-up frames in either role."""

    def __init__(self, choose, once=False):
        self.choose = choose
        self.once = once
        self.reset()

    def reset(self):
        self.first = None
        self.t = escape.EYES
        self.off = self.cycle = self.changes = self.option = 0
        self.gain = 0.0

    def act(self, o, one, three, belief, request):
        t = self.t
        self.t += 1
        if self.off:
            self.off -= 1
        if self.cycle and (
            belief[0, 2] < 0.34
            or belief[0, 1] > 0.35
            or o[0, 9] > 0.5
            or o[0, 17] < 2.12
            or o[0, 29] < 0.46
        ):
            self.cycle = 0
        if not self.cycle and not self.off and (not self.once or self.first is None) and rush(o, belief):
            x = escape.readout(o, one, three, belief, request)
            if self.first is None:
                self.first = t, x.copy()
            self.option, self.gain = self.choose(x)
            if not 0 <= self.option < turns.N:
                raise ValueError("Unknown rush action")
            self.off = 15 if self.option else 4
            self.cycle = escape.LENGTH if self.option else 0
        if not self.cycle:
            return None
        self.cycle -= 1
        feet = escape.ACTIONS[self.option].copy()
        feet[0] *= o[0, 10]
        update = not np.array_equal(feet, request[0, :5])
        self.changes += int(update)
        request[0, :5] = feet
        return [-float(self.option), float(self.gain), float(escape.LENGTH - self.cycle), float(update)]


def more(frames, raw, start, seat):
    b, h = score.samples(frames, raw)
    i, j = 5 * seat, 5 - 5 * seat
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    threat = breakup.exposed(b, puck, owner, seat)
    me = g.flat(b[:, i, 4:7])
    them = g.flat(b[:, j, 4:7])
    net = np.array([0, (1 if i else -1) * g.NET])
    axis = g.unit(net - them)
    beaten = ((them - me) * axis).sum(1) > 0.65
    line = net - g.flat(puck[:, :3])
    depth = g.length(line)
    speed = (g.unit(line) * g.flat(puck[:, 3:6])).sum(1)
    touch = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    impact = (h[:, :, 6:8] > 0).any((1, 2))
    own = owner == i
    other = owner == j
    hits = review.disruptions(other, own, touch, impact, depth, speed, beaten)
    full = [
        v
        for v in hits
        if v["tick"] >= start
        and v["tick"] + 100 <= len(other)
        and not other[v["tick"] : v["tick"] + 100].any()
    ]
    ended = [v for v in full if own[v["tick"] + 99]]
    timely = any(v["beaten"] and v["safe"] and v["tick"] >= start for v in hits)
    stepping = g.length(g.flat(b[:, i, 11:14]))
    stumbles = (stepping < 1.2) | (b[:, i, 3] > 0.5)
    near = g.length(g.blade(b[:, i])[0] - puck[:, :3]) < 0.85
    return [
        threat[start:].mean(),
        timely,
        (near & other)[start:].mean(),
        stumbles[start:].mean(),
        bool(ended),
        any(v["held"] for v in full),
    ]


def check_players(base, new):
    from . import run

    if run.digest(base) != run.digest(new):
        raise ValueError("Compare the same skater on both sides")


def table(ice, op, team, models, seed):
    seat = 1 - int(op.focus) // 5

    def fresh():
        people = [team.new(models[k ^ seat], seed + k) for k in range(2)]
        people[seat].steer = escape.Options(check=Step(lambda x: (0, 0.0), once=True))
        for p in people:
            p.reset()
        return people

    people = fresh()
    rider = people[seat].steer.check
    first = scrimmage.prefix(ice, op, people, rider, 180, 22)
    if first is None:
        return None, "outside"
    step, x = rider.first
    if step + 1 != len(first.raw):
        raise ValueError("Unexpected clock")
    path, clone = turns.restore(op, first, step, fresh)
    start = sum(map(len, path.raw))
    outcomes = np.zeros((turns.N + 1, len(FIELDS)), "f")
    changes = np.zeros(turns.N + 1, "i1")
    drift = 0.0
    for j in np.random.default_rng(seed + 37645).permutation(turns.N + 1):
        for _ in range(7):
            live = scrimmage.Ice(ice, op, 180)
            if melee.repeat(live, path):
                break
        else:
            return None, "prefix"
        players = clone()
        bot = players[seat].steer.check
        bot.choose = lambda a, m=int(j % turns.N): (m, 0.0)
        for t in range(escape.HORIZON):
            done = live.step(players)
            if not t:
                if bot.first is None or bot.first[0] != step:
                    return None, "read"
                drift = max(drift, float(np.max(abs(x - bot.first[1]))))
                if drift > 0.2:
                    return None, "drift"
            if done:
                break
        raw = np.concatenate(live.raw)
        base = scrimmage.outcome(live.frames, raw, start, 5 * seat)
        outcomes[j] = np.r_[base, more(live.frames, raw, start, seat)]
        changes[j] = bot.changes
    if changes[[0, -1]].any() or not np.isfinite(outcomes).all():
        raise ValueError("Ordinary stride changed")
    return dict(
        scores=outcomes, changes=changes, x=x, drift=np.float32(drift), step=np.int32(step)
    ), "used"


def count(tally, v):
    tally["repeat"] += int(np.max(abs(v[0, 7:9] - v[-1, 7:9])) > 0.08)
    tally["choice"] += int(np.ptp(v[:, 7] - v[:, 8]) > 0.18)
    tally["clean"] += int(v[:, 1].max())
    tally["direct"] += int(v[:, 2].max())
    tally["relief"] += int(v[:, FIELDS.index("safety")].max())


def grade(y):
    f = {name: y[..., i] for i, name in enumerate(FIELDS)}
    duration = f["clock"] * 0.01
    margin = duration * (f["own"] - f["them"])
    danger = f["breakaway"] * duration
    possession = f["lastOwn"] - f["lastThem"]
    urgent = f["emergency"] + 0.85 * f["lateClear"]
    grade = (
        margin
        + 0.24 * f["moving"] * duration
        + 0.18 * possession
        + 0.17 * f["direct"]
        + 0.33 * f["clean"]
        + 0.19 * f["endedWith"]
        + 0.14 * f["fullHold"]
        + 0.06 * f["lateHit"]
        + 0.16 * f["safety"]
        + 0.31 * urgent
        + 0.10 * f["reach"]
        + 0.12 * f["exit"]
        + 0.12 * f["progress"].clip(-6, 6) / 6
        - 0.64 * danger
        - 0.19 * f["turn"]
        - 0.28 * f["openCost"]
        - 0.20 * f["shotDanger"]
        - 0.14 * f["wall"]
        - 0.15 * f["spent"]
        - 0.15 * f["crowded"]
        - 0.14 * f["chips"]
        + 3 * f["goal"]
    )
    return np.stack(
        [
            grade / 2,
            margin,
            danger,
            urgent,
            f["clean"],
            f["direct"],
            f["endedWith"],
            f["openCost"],
            f["own"],
            f["them"],
            f["spent"],
            f["moving"],
            f["goal"],
            f["shotDanger"],
            f["crowded"],
            f["approaching"],
            f["fullHold"],
            f["safety"],
        ],
        -1,
    )


def targets(y):
    p = grade(y)
    z = p[:, :-1].copy()
    z[:, 0] = 0.5 * (p[:, 0] + p[:, -1])
    return z - z[:, :1]


def results(scores, options, held):
    selected = options[held]
    n = len(selected)
    if not n or selected.min() < 0 or selected.max() >= turns.N:
        raise ValueError("Bad comparison")
    a = scores[held, 0]
    b = scores[held, selected]
    delta = grade(b) - grade(a)

    def report(z):
        d = {}
        for k in (
            "own",
            "them",
            "breakaway",
            "moving",
            "direct",
            "clean",
            "lateHit",
            "safety",
            "lateClear",
            "emergency",
            "goal",
            "spent",
            "endedWith",
            "openCost",
            "fullHold",
            "crowded",
            "wall",
        ):
            v = z[:, FIELDS.index(k)]
            if k in ("own", "them", "breakaway", "moving", "spent", "crowded", "wall"):
                v = v * z[:, FIELDS.index("clock")] * 0.01
            d[k] = round(float(v.sum(dtype="f8")), 5)
        return d

    return dict(
        n=n,
        changed=int((selected != 0).sum()),
        counts=np.bincount(selected, minlength=turns.N).tolist(),
        value=float(delta[:, 0].mean()),
        margin=float(delta[:, 1].mean()),
        better=int((delta[:, 1] > 0.05).sum()),
        worse=int((delta[:, 1] < -0.05).sum()),
        before=report(a),
        after=report(b),
    )


def qualifies(q):
    a, b = q["before"], q["after"]
    return (
        q["changed"] >= 10
        and q["value"] > 0
        and q["margin"] > 0
        and b["breakaway"] < a["breakaway"]
        and b["clean"] >= a["clean"]
        and b["goal"] >= a["goal"]
    )
