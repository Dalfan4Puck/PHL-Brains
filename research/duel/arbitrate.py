"""Choose between two neural readings using the value of the resulting play."""

import json

import numpy as np

from . import melee, observer, regains, run, scrimmage, spar, turns

SPAN = 12
HORIZON = 45
ACTIONS = np.array([0, 1], "i4")
FIELDS = scrimmage.FIELDS_OUT + "reversals owner".split()
SIZE = spar.INPUT + 7
INSTANT = "opinion-contact-1"


def close_blade(o):
    """Only a current or already observed blade can start the one-decision trial."""
    return float(np.linalg.norm(o[0, 24:26] - o[0, 15:17])) <= 1.25


class Trust:
    """Twelve fresh observations from the preferred reader, never twelve fixed commands."""

    def __init__(self, pick, once=False, *, instant=False):
        self.instant = instant or getattr(pick, "instant", False)
        self.pick = pick
        self.once = once
        self.reset()

    def reset(self):
        self.first = None
        self.last = -SPAN
        self.t = self.take = self.changes = 0
        self.history = []
        self.output = [0.0] * 4

    def consult(self, o, one, three, belief, newer, prior):
        t = self.t
        self.t += 1
        ordinary = belief[:, :3]
        now = np.concatenate([ordinary[0], newer[0]])
        diff = float(abs(ordinary - newer).max())
        ready = (
            t >= 3
            and t - self.last >= SPAN
            and (not self.once or self.first is None)
            and o[0, 9] < 0.5
            and o[0, 17] < 10
            and o[0, 18] < 0.55
            and o[0, 82] < 11
            and diff >= 0.20
            and (not self.instant or close_blade(o) or close_blade(one))
        )
        if ready:
            # This is before a command. Omit the five proposed keys entirely.
            x = spar.handed(o, one, three, belief, prior, prior)
            x = np.concatenate([now, self.history[0], x[:16], x[21:]])
            self.take = int(self.pick(x))
            if self.take not in (0, 1) or x.shape != (SIZE,):
                raise ValueError("Invalid second opinion")
            self.last = t
            if self.first is None:
                self.first = t, x
        self.history = (self.history + [now])[-3:]
        use = self.take and 0 <= t - self.last < (1 if self.instant else SPAN)
        self.changes += int(use)
        self.output = [float(ready), diff, float(self.take), float(use)]
        return newer if use else ordinary


def setup(player, reader, rival):
    """Require exactly the intended possession reader and the Switch-based rival."""
    parent = run.digest(player)
    with np.load(reader, allow_pickle=False) as f:
        cfg = json.loads(f["settings"].tobytes())
        if cfg["assembled"]["base"] != parent or not cfg["observer"]["sticks"]:
            raise ValueError("Wrong reader")
        model = observer.read(f, cfg["observer"])
    with np.load(rival, allow_pickle=False) as f:
        if json.loads(f["settings"].tobytes())["lane"]["parent"] != parent:
            raise ValueError("Wrong practice opponent")
    return model, str(rival)


def outcome(stage, tick, step, seat, timeline):
    from phl_brains.ctu import score

    raw = np.concatenate(stage.raw)
    i = seat * 5
    result = scrimmage.outcome(stage.frames, raw, tick, i)
    b, h = score.samples(stage.frames, raw)
    owners = score.custody(raw[:, 4:10], b, h)
    timeline[:] = regains.note(owners, tick)
    owner = owners[tick - 1]
    mine = int(owner == i) - int(owner == 5 - i)
    delta = np.diff(np.stack(stage.commands)[step - 2 :, i, 6:8], axis=0)
    flip = (delta[1:] * delta[:-1] < 0) & (np.minimum(abs(delta[1:]), abs(delta[:-1])) > 3)
    return np.r_[result, flip.any(1).sum(), mine].astype("f")


def table(ice, op, team, parent, detector, seat, seed, capture=False, *, instant=False):
    model, challenger = detector
    chase = int(np.random.default_rng(seed + 971).integers(2))

    def fresh():
        players = [team.new(challenger if k != seat and chase else parent, seed + k) for k in (0, 1)]
        players[seat].tracker = observer.Tracker(model)
        players[seat].trust = Trust(lambda x: 0, once=True, instant=instant)
        for skater in players:
            skater.reset()
        return players

    pair = fresh()
    scout = pair[seat].trust
    trial = scrimmage.prefix(ice, op, pair, scout, 180, 60)
    if trial is None:
        return None, "outside", {}
    step, x = scout.first
    path, clone = turns.restore(op, trial, step, fresh)
    tick = sum(map(len, path.raw))
    y = np.zeros((3, len(FIELDS)), "f")
    changes = np.zeros(3, "i4")
    timeline = np.empty((3, 365), "i2")
    films, commands = {}, {}
    retries = drift = 0
    for i in np.random.default_rng(seed + 439).permutation(3):
        for _ in range(8):
            stage = scrimmage.Ice(ice, op, 180)
            if melee.repeat(stage, path):
                break
            retries += 1
        else:
            return None, "prefix", {}
        people = clone()
        control = people[seat].trust
        control.pick = lambda z, use=int(i == 1): use
        for k in range(HORIZON):
            end = stage.step(people)
            if k == 0:
                if control.first is None or control.first[0] != step:
                    return None, "read", {}
                drift = max(drift, float(abs(control.first[1] - x).max()))
                if drift > 0.20:
                    return None, "drift", {}
            if end:
                break
        y[i] = outcome(stage, tick, step, seat, timeline[i])
        changes[i] = control.changes
        commands[i] = np.stack(stage.commands)[step : step + (1 if instant else SPAN), seat * 5, :8]
        if capture:
            films[int(i)] = stage
    if changes[[0, 2]].any() or not changes[1] or not np.isfinite(y).all():
        raise ValueError("Invalid control")
    # Count key differences separately. Unchanged decisions still enter the fit.
    n = min(map(len, commands.values()))
    diff = abs(commands[0][:n] - commands[1][:n])
    return (
        dict(
            x=x,
            scores=y,
            changes=changes,
            timeline=timeline,
            step=np.int32(step),
            side=np.int32(seat),
            drift=np.float32(drift),
            retries=np.int32(retries),
            chase=np.int32(chase),
            feet=np.int32((diff[:, :5] > 0.5).any()),
            hands=np.int32((diff[:, 5:] > 0.5).any()),
        ),
        "used",
        films,
    )
