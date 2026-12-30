"""DUET-2. One Night 2 team inference, with Read taking a single nearby wrist.

This is an explicitly assisted offline experiment. It has no access to the
house actions, future observations, referee, goalie calls or the other side's
orders. Night 2 remains responsible for approaches outside the near pocket.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np

from . import verify
from .course import Cover
from .release import Aligned
from .together import Join

BRAIN = "bb04419fbb493367fe748acded407b563857bea6f8ef6dc2635cfd884b8ce3e6"
WAY = {"hide": True, "numb": True, "heat": [0.3, 0.0, 0.0, 0.5]}
NAME = "DUET-2 HYBRID Night 2 + Read"


def select(obs, roles, incumbent=-1, committed=False):
    """Choose at most one approaching player. Reward continuity only while still in reach."""
    best, index = np.inf, -1
    for i in np.flatnonzero(roles):
        o = obs[i]
        if o[9] or o[18] > 1.1:
            continue
        # Closest point over a short reaction window. Same geometry used in Read's approach.
        relative = o[19:21] - o[3:5]
        t = np.clip(
            -np.dot(relative, o[15:17] - o[24:26])
            / max(0.1, float(relative @ relative)),
            0.0,
            0.23,
        )
        point = o[15:17] + t * relative
        distance = min(float(o[17]), float(np.linalg.norm(point)))
        if distance >= 4.7 or (o[16] < -0.4 and point[1] < -0.4):
            continue
        if i == incumbent and committed and o[29] < 1.4:
            return int(i)
        cost = 0.50 * o[29] + 0.27 * distance + 0.23 * np.linalg.norm(point - o[24:26])
        cost -= 0.36 * (i == incumbent) + 0.6 * (o[29] < 0.47)
        if cost < best:
            best, index = cost, int(i)
    return index


class _Seat(Cover):
    """Pass the shared skater's choice through the same near-obstacle check as Read."""

    def __init__(self):
        super().__init__(None)
        self.action = self.logits = self.heading = None

    def reset(self):
        self.last = self.action = self.logits = self.heading = None
        self.count = 0

    def step(self, obs, roles):
        i = int(np.flatnonzero(roles)[0])
        out = np.zeros((4, 8), dtype=np.float32)
        out[i] = self.action
        if self.last is not None and self.relevant(obs[i]):
            self.choose(obs[i], self.heading, self.last, out[i], self.logits)
        return out


def arm(folder):
    return Aligned(Join(_Seat(), folder, coupled=True), folder)


def synchronise(arm, obs, now, previous):
    """Restart an idle hand from its own last actual commands, never a teammate's pose."""
    arm.reset()
    arm.heading = arm.pupil.heading = obs[13:15].copy()
    arm.prev = arm.pupil.prev = now[5:8].copy()
    if previous is not None:
        arm.pupil.rate = (now[5:8] - previous[5:8]).copy()
    arm.pupil.previous = now[:5].copy()
    arm.pupil.base.heading = obs[13:15].copy()
    arm.pupil.base.last = now.copy()


class Offers:
    """Optional, seat-local launch proposals. One decision is 1/30 s."""

    def __init__(self, make):
        self.call = [make() for _ in range(4)]
        self.reset()

    def reset(self):
        for proposal in self.call:
            proposal.reset()
        self.last = [-2] * 4
        self.ready = [0] * 4
        self.seat = -1
        self.plan = None
        self.begins = []

    def locked(self, obs, roles):
        if self.plan is not None and (not roles[self.seat] or obs[self.seat, 9]):
            self.plan = None
        return self.seat if self.plan is not None else -1

    def ask(self, obs, i, t, last):
        """A new sequence must begin from a measured command. Drop stale heading memory."""
        from research.teamplay import LOW, HIGH

        if last is None or t < self.ready[i]:
            return
        if self.last[i] != t - 1:
            self.call[i].reset()
        self.last[i] = t
        offer = self.call[i](obs.copy(), i, last[i].copy())
        if offer is None:
            return
        plan = np.array(offer, dtype="f", copy=True)
        if (
            plan.shape != (12, 8)
            or not np.isfinite(plan).all()
            or (plan < LOW).any()
            or (plan > HIGH).any()
            or not np.array_equal(plan[:, :6], plan[:, :6].round())
        ):
            raise ValueError("Expected twelve valid teamplay orders")
        self.plan, self.start, self.seat = plan, t, i
        self.ready[i] = t + 19
        self.begins.append([t, i])

    def take(self, t):
        k = t - self.start
        order = self.plan[k].copy()
        if k == 11:
            self.plan = None
        return order


class Team:
    def __init__(self, actor, hands, *, shooter_factory=None, name=NAME):
        self.name = name
        self.offers = Offers(shooter_factory) if shooter_factory is not None else None
        self.actor = actor
        self.hands = hands
        self.clear()

    def clear(self):
        self.last = self.before = self.observations = None
        self.current = -1
        self.sent = []
        self.swings = []
        self.base = []
        self.begins = []

    def reset(self):
        self.actor.reset()
        if self.offers is not None:
            self.offers.reset()
        for hand in self.hands:
            hand.reset()
        self.clear()

    def step(self, obs, roles):
        import torch

        from research.brain.net import encode

        active = self.current >= 0 and self.hands[self.current].plan is not None
        i = self.offers.locked(obs, roles) if self.offers is not None else -1
        if i < 0:
            i = select(obs, roles, self.current, active)
        # Capture the skating logits from this same network call. No second draw for a selected seat.
        scores = []
        hook = None
        if i >= 0:
            hook = self.actor.brain.pick[0].register_forward_hook(
                lambda layer, x, y: scores.append(y[0, i].detach().cpu().numpy())
            )
        try:
            raw = self.actor.step(obs, roles)
        finally:
            if hook is not None:
                hook.remove()
        out = raw.copy()
        self.base.append(raw.copy())
        self.sent.append(i)
        self.swings.append(False)
        if i >= 0:
            hand = self.hands[i]
            view = hand.pupil.base
            if self.last is not None:
                if i != self.current:
                    prior = self.before[i] if self.before is not None else None
                    synchronise(hand, self.observations[i], self.last[i], prior)
                view.heading = self.observations[i, 13:15].copy()
                view.last = self.last[i].copy()
            view.action, view.logits = raw[i], scores[0]
            mask = np.zeros_like(roles)
            mask[i] = roles[i]
            n = len(hand.events)
            active = hand.plan is not None
            prior_k = hand.k if active else -1
            t = len(self.sent) - 1
            if self.offers is not None and self.offers.plan is None and not active:
                self.offers.ask(obs, i, t, self.last)
            if self.offers is not None and self.offers.plan is not None:
                out[i] = self.offers.take(t)
                self.swings[-1] = True
                if self.offers.start == t:
                    self.begins.append([t, i])
                # Rejoin the feedback controller at the wrist and speed that actually played.
                if self.offers.plan is None:
                    synchronise(hand, obs[i], out[i], self.last[i])
                    hand.idle = 7
            else:
                out[i] = hand.step(obs, mask)[i]
                self.swings[-1] = hand.plan is not None or (active and hand.k > prior_k)
                if len(hand.events) > n:
                    self.begins.append([t, i])
            # Keep the recurrent state and the blade-feeling counter. Record what was played.
            m = self.actor.memory
            a = self.actor.brain.cells
            with torch.inference_mode():
                m[0, i, a : a + 4] = (
                    encode(torch.as_tensor(out[i], device=m.device)) + 1
                )
        self.current = i
        self.before, self.last = self.last, out.copy()
        self.observations = obs.copy()
        return out

    def trace(self):
        extra = {}
        if self.offers is not None:
            extra["offered"] = np.asarray(self.offers.begins, dtype="i4").reshape(-1, 2)
        return {
            **extra,
            "hybrid": np.array(self.name),
            "base": np.stack(self.base),
            "selected": np.asarray(self.sent, dtype="i1"),
            "swings": np.asarray(self.swings, dtype=np.bool_),
            "begins": np.asarray(self.begins, dtype="i4").reshape(-1, 2),
        }


def verified_brain(brain):
    brain = Path(brain)
    if (
        not brain.is_file()
        or brain.stat().st_size != 3397948
        or sha256(brain.read_bytes()).hexdigest() != BRAIN
    ):
        raise ValueError("Use night-2-brain.npz from the night-2 release")
    return brain


def factory(folder, brain):
    """Verify the public assets once. Recreate the recurrent state and dice for each opening."""
    from research.brain import player

    folder = verify(folder, release=True)
    weights = player.Player(verified_brain(brain)).brain

    def make(seed=0):
        return Team(player.Player(weights, seed=seed, **WAY), [arm(folder) for _ in range(4)])

    return make


def training_factory(folder, brain, *, shooter_factory=None):
    """Use a changing practice checkpoint. Keep factory() pinned to the verified exam.

    Accepts a numeric brain path or a ready CPU Brain. Load once per round. A
    shooter_factory, if provided, is a zero-argument maker of stateful callables
    with reset(). None from a callable leaves Read in control of this decision.
    """
    from research.brain import player

    if brain is None:
        raise ValueError("Supply a practice brain")
    folder = verify(folder, release=True)
    weights = player.Player(brain).brain
    if next(weights.parameters()).device.type != "cpu":
        raise ValueError("Pass a CPU snapshot for teamplay")
    name = "Read practice" if shooter_factory is None else "Read practice + offers"

    def make(seed=0):
        return Team(
            player.Player(weights, seed=seed, **WAY),
            [arm(folder) for _ in range(4)],
            shooter_factory=shooter_factory,
            name=name,
        )

    return make
