from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.mechanics.aim as aim
import phl_brains.ctu.roster.mechanics.handle_policy as handling
import phl_brains.ctu.roster.mechanics.measures as measures
import phl_brains.ctu.roster.team.cooperate as cooperate
import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.options as options
import phl_brains.ctu.roster.team.serve as serve
import phl_brains.ctu.roster.through as through
from phl_brains.ctu.roster.data import blade, length

MODES = ("carry", "hold", "handle", "pass", "shoot")


class Actions(cooperate.Collective):
    def begin(self, play):
        super().begin(play)
        self.swing = None
        self.swung = -1
        self.handing = None
        self.packet_actor = -1
        self.received = None
        self.personal = None
        self.last_request = -1
        self.quick = 0
        self.executed = []

    def horizon(self, frame, i, u):
        """Offer pass and shot candidates using visible actors and a known puck."""
        visible = aim.visible(frame.f, frame.b[i], frame.aim[i])
        others = self.b[-1 - game.DELAY]
        goalies = others[(others[:, 0] == -frame.b[i, 0]) & (others[:, 2] == 1)]
        keeper = goalies[0] if len(goalies) else None
        menu = options.evaluate(self.passing, frame, self.y, i, u[i]) if self.y["mates"][i].any() else None
        shots, info = self.launcher.offer(visible, u[i], keeper, self.exclude)
        return (menu, shots, info)

    def shoot(self, i, motion):
        k = measures.steps(12, self.tick)
        if int(k.sum()) != len(motion.commands):
            raise ValueError("Unknown release duration")
        cmds = motion.commands[k.cumsum() - 1]
        self.swing = motion
        self.swung = self.tick
        self.release = serve.Option(
            i, -1, motion.score, motion.action.quality, motion.action.delay, cmds, np.zeros(2, "f")
        )
        self.sent = self.tick
        self.pending = None
        self.ready = self.tick + 19
        self.quick += 1
        self.skill.reset()

    def release_pass(self, option):
        self.release = option
        self.pending = option
        self.sent = self.tick
        self.ready = self.tick + 27
        self.skill.reset()
        self.swing = None

    def personal_plan(self, i, action):
        self.personal = (i, action, self.tick)
        self.last_request = self.tick
        self.handing = None
        self.packet_actor = -1

    def handlers(self, frame, u):
        if self.personal is None:
            return
        i, mode, start = self.personal
        if self.tick - start >= 12 or self.contest != i or self.plan[i, 10] != 1:
            self.personal = None
            self.handing = None
            self.packet_actor = -1
            return
        if self.tick % 4:
            return
        actor = self.skill.actor
        if len(actor.body.queue) != 3:
            self.handing = None
            return
        z = aim.visible(frame.f, frame.b[i], frame.aim[i])
        distance = length(blade(frame.b[i])[0] - frame.f[4:7])
        if distance > 1.18:
            self.handing = None
            return
        if mode not in ("hold", "handle"):
            raise ValueError("Unknown type of stick control")
        protect = mode == "hold"
        choice = actor.decisions[-1]
        if protect or "swing" in choice or choice.get("follows", False):
            hand = actor.body.hand
            keep = z[[47, 60, 61]] * np.array([hand, 1.0, hand], "f")
            u[i, :8] = through.amend(actor.body, np.broadcast_to(keep, (4, 3)))
            actor.suffix = None
        proposal = np.stack([u[i, :8], *actor.body.queue])
        rivals = np.delete(self.b[-1 - game.DELAY], i, 0)
        previous = self.handing if i == self.packet_actor else None
        name = "settle" if protect else "recover"
        plan = self.hands.choose(
            z,
            proposal,
            self.tick,
            rivals,
            "protect" if protect else "carry",
            previous=previous,
            strategy=name,
            ex=self.exclude,
        )
        self.handing = plan
        self.packet_actor = i
        if plan is not None:
            u[i, :8] = handling.amend(actor, u[i, :8], plan)
            actor.suffix = None

    def modify(self, frame, u):
        u = super().modify(frame, u)
        if self.swing is not None:
            if self.tick - self.swung < 12:
                ids = np.flatnonzero(self.plan[:, 10] == 2)
                if len(ids) != 1 or self.plan[ids[0], 9] >= 0:
                    raise ValueError("Conflicting pass and shot")
                self.plan[ids[0], 10] = 6
            else:
                self.swing = None
        self.handlers(frame, u)
        return u

    def wrists(self, frame, t, u):
        hand = {}
        active = np.flatnonzero(self.plan[:, 10] == 6)
        if self.swing is not None and len(active):
            hand[int(active[0])] = self.swing.wrist(self.swung, t - self.swung)
        person = self.packet_actor
        if (
            person >= 0
            and self.handing is not None
            and (self.plan[person, 10] == 1)
            and (0 <= t - self.handing.begin < 4)
        ):
            hand[person] = self.handing.packet(t, u[person])[:, 5:8]
        return hand

    def perform(self, action, index, i, menu, shots):
        if action == "pass":
            if menu.options[index].actor != i:
                raise ValueError("Wrong passer")
            self.release_pass(menu.options[index])
        elif action == "shoot":
            self.shoot(i, shots[index])
        elif action in ("hold", "handle"):
            self.personal_plan(i, action)
        elif action != "carry":
            raise ValueError("Unknown possession request")
        self.executed.append((self.tick, i, MODES.index(action), index))
