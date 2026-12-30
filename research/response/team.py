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


class Team:
    def __init__(self, actor, hands):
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
        for hand in self.hands:
            hand.reset()
        self.clear()

    def step(self, obs, roles):
        import torch

        from research.brain.net import encode

        active = self.current >= 0 and self.hands[self.current].plan is not None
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
            out[i] = hand.step(obs, mask)[i]
            self.swings[-1] = hand.plan is not None or (active and hand.k > prior_k)
            if len(hand.events) > n:
                self.begins.append([len(self.sent) - 1, i])
            # Keep the recurrent state and the blade-feeling counter. Record what was played.
            m = self.actor.memory
            a = self.actor.brain.cells
            with torch.no_grad():
                m[0, i, a : a + 4] = (
                    encode(torch.as_tensor(out[i], device=m.device)) + 1
                )
        self.current = i
        self.before, self.last = self.last, out.copy()
        self.observations = obs.copy()
        return out

    def trace(self):
        return {
            "hybrid": np.array(NAME),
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
        return Team(
            player.Player(weights, seed=seed, **WAY), [arm(folder) for _ in range(4)]
        )

    return make
