"""Run the learned 1v1 residual policy. No contact flags, shared memory or opponent controls."""

from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from . import mind
from research.mentor import student
from research.brain.net import encode

# Stable key combinations. Each is strafe, drive, sprint, pivot and brake.
ACTIONS = np.array(
    [
        (turn, *move)
        for move in ((1, 1, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (-1, 1, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1))
        for turn in (-1, 0, 1)
    ],
    "f",
)


def turnrate(o, one, three):
    def spin(prev):
        return prev[..., 13:14] * o[..., 14:15] - o[..., 13:14] * prev[..., 14:15]

    return (0.6 * 30 * spin(one) + 0.4 * 10 * spin(three)).clip(-5, 5)


def scene(o, one, three, belief, prior):
    """All features are deterministic functions of current and past observations and executed controls."""
    h = o[..., 10:11]
    m = np.concatenate([h, np.ones_like(h)], -1)
    v = o[..., 3:5]
    disk = o[..., 15:17]
    blade = o[..., 24:26]
    r, t, rv = mind.relative(o)
    rate = turnrate(o, one, three)
    travel = belief[..., 11:].reshape(*o.shape[:-1], -1, 2) * mind.SCALES[:, None]
    chunks = [
        o[..., [5, 6, 7, 8, 9, 10, 18, 21, 26, 40, 90]],
        o[..., 13:15] * m,
        o[..., [2, 17, 22, 23, 29, 36, 39, 41, 42, 82, 88, 89]].clip(-12, 12),
        o[..., 37:39] * m,
        o[..., 30:32] * m / 30,
        o[..., 33:35] * m / 30,
        rate * h,
        v * m,
        disk.clip(-14, 14) * m,
        blade * m,
        o[..., 19:21] * m,
        o[..., 27:29].clip(-18, 18) * m,
        r.clip(-9, 9) * m,
        t.clip(-10, 10) * m,
        rv * m,
        (disk - blade).clip(-5, 5) * m,
        (disk - t).clip(-5, 5) * m,
        (disk - r).clip(-5, 5) * m,
        (r - t).clip(-4, 4) * m,
        (o[..., 19:21] - v).clip(-12, 12) * m,
        (rv - v).clip(-12, 12) * m,
        (mind.rot(three, o, three[..., 86:88] - three[..., 15:17]) - (o[..., 86:88] - disk)).clip(-2, 2)
        * m,
        prior[..., 0:1] * h,
        prior[..., 1:5],
        prior[..., 5:8] * np.concatenate([h, m[..., 1:], h], -1),
        belief[..., :11],
    ]
    for k, delay in enumerate(mind.HORIZONS):
        dt = delay / 30
        w = disk + travel[..., k, :] - v * dt
        foe = r + (rv - v) * dt
        a = rate * 0.45 * (1.0 - np.exp(-dt / 0.45))
        x = (np.cos(a) * w[..., 0:1] - np.sin(a) * w[..., 1:2]) * h + 0.5
        z = np.cos(a) * w[..., 1:2] + np.sin(a) * w[..., 0:1] - 0.30
        angle = np.arctan2(x, z)
        radius = np.hypot(x, z)
        delta = angle - prior[..., 7:8] * h * (np.pi / 180)
        chunks.extend(
            [
                w.clip(-8, 8) * m,
                (w - foe).clip(-6, 6) * m,
                x.clip(-6, 6),
                z.clip(-6, 6),
                radius.clip(0, 8),
                (radius - 2.12).clip(-2, 2),
                angle,
                np.sin(angle),
                np.cos(angle),
                delta.clip(-0.5, 0.5),
            ]
        )
    return np.concatenate(chunks, -1).astype("f")


class Advice(nn.Module):
    def __init__(self, inputs, width=144, outputs=4):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width, outputs=outputs)
        self.stem = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.skate = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, len(ACTIONS)))
        self.wrist = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))

    def forward(self, x):
        y = self.stem(x)
        return self.skate(y), self.wrist(y)


def save(dest, read, net, mu, sd, notes):
    reader, rmu, rsd, info = read
    cfg = dict(reader=reader.cfg, motor=net.cfg, meta=notes, read=info, format="duel-press-1")
    with Path(dest).open("xb") as stream:
        np.savez_compressed(
            stream,
            settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            mu=mu,
            sd=sd,
            rmu=rmu,
            rsd=rsd,
            **mind.arrays(reader, "reader."),
            **mind.arrays(net, "motor."),
        )


def load(path):
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(f["settings"].tobytes())
        if cfg["format"] != "duel-press-1":
            raise ValueError("Expected a duel skater")
        reader = mind.Reader(**cfg["reader"])
        net = Advice(**cfg["motor"])
        for m, prefix in ((reader, "reader."), (net, "motor.")):
            m.load_state_dict({k: torch.from_numpy(f[prefix + k]) for k in m.state_dict()})
            m.eval()
        learner = (reader, f["rmu"], f["rsd"], cfg["read"]), net, f["mu"], f["sd"], cfg["meta"]
        refinement = pathfinder = None
        if "counter" in cfg:
            from .adjust import read

            refinement = read(f, cfg["counter"])
        if "paths" in cfg:
            from . import route

            pathfinder = route.read(f, cfg["paths"])
        late = None
        if "late" in cfg:
            m = Advice(**cfg["late"]["cfg"])
            m.load_state_dict({k: torch.from_numpy(f["late.motor." + k]) for k in m.state_dict()})
            late = m.eval(), f["late.mu"], f["late.sd"], cfg["late"]
        risk = None
        if "risk" in cfg:
            from . import shield

            risk = shield.read(f, cfg["risk"])
        grip = None
        if "recovery" in cfg:
            spec = cfg["recovery"]
            wrist = student.Wrist(**spec["config"])
            wrist.load_state_dict({k: torch.from_numpy(f["grip." + k]) for k in wrist.state_dict()})
            grip = wrist.eval(), f["grip.mu"], f["grip.sd"], spec["notes"]
        tactic = None
        if "tactic" in cfg:
            from . import contest

            tactic = contest.load(f, cfg["tactic"])
        situation = protection = None
        if "situation" in cfg:
            from . import situation as shape

            situation = shape.read(f, cfg["situation"])
        if "protection" in cfg:
            from . import route

            alt = {k[5:]: f[k] for k in f if k.startswith("save.")}
            protection = route.read(alt, cfg["protection"])
        chase = None
        if "chase" in cfg:
            from . import backcheck

            chase = backcheck.read(f, cfg["chase"])
        settled = None
        if "poise" in cfg:
            from . import poise

            settled = poise.read(f, cfg["poise"])
        sweep = None
        if "sweep" in cfg:
            from . import parry

            sweep = parry.read(f, cfg["sweep"])
        reaction = None
        if "response" in cfg:
            from . import response

            if sweep is None or settled is None:
                raise ValueError("A response needs the complete possession player")
            reaction = response.load(f, cfg["response"])
        ready = None
        if "ready" in cfg:
            from . import ready as standby

            if sweep is not None and settled is None:
                raise ValueError("Ambiguous readout for a partial player")
            ready = standby.read(f, cfg["ready"])
        native = None
        if "native" in cfg:
            from . import physical

            native = physical.read(f, cfg["native"])
        approach = None
        if "entry" in cfg:
            from . import angle

            approach = angle.load(f, cfg["entry"])
        outlet = None
        if "outlet" in cfg:
            from . import angle

            subset = {k[7:]: f[k] for k in f if k.startswith("outlet.")}
            outlet = angle.load(subset, cfg["outlet"], carrying=True)
        rescue = None
        if "rescue" in cfg:
            from . import lifeline

            rescue = lifeline.read(f, cfg["rescue"])
        sight = None
        if "observer" in cfg:
            from . import observer

            sight = observer.read(f, cfg["observer"])
        transfer = None
        if "transfer" in cfg:
            from . import secure

            if not sight or not sight[3].get("sticks"):
                raise ValueError("Missing opponent forecast")
            transfer = secure.read(f, cfg["transfer"])
        edge = None
        if "edge" in cfg:
            from . import tip

            if not sight or not sight[3].get("sticks") or transfer or rescue:
                raise ValueError("Need an observer and one exclusive wrist")
            edge = tip.read(f, cfg["edge"])
        lane = None
        if "lane" in cfg:
            from . import contain

            lane = contain.read(f, cfg["lane"])
        match = safe = height = None
        if "duet" in cfg:
            from . import counterplay

            if not sight or not sight[3].get("sticks") or edge or rescue or transfer:
                raise ValueError("Expected the two-blade parent")
            match = counterplay.read(f, cfg["duet"])
        if "exit" in cfg:
            from . import outletplay

            if match or edge or transfer or rescue:
                raise ValueError("Incompatible net coverage")
            safe = outletplay.read(f, cfg["exit"])
        if "pitch" in cfg:
            from . import lowstick

            if match or safe or edge or transfer or rescue:
                raise ValueError("Need an exclusive pitch experiment")
            height = lowstick.read(f, cfg["pitch"])
        return (
            *learner,
            refinement,
            pathfinder,
            late,
            risk,
            grip,
            tactic,
            situation,
            protection,
            chase,
            settled,
            sweep,
            reaction,
            ready,
            native,
            approach,
            outlet,
            rescue,
            sight,
            transfer,
            edge,
            lane,
            match,
            safe,
            height,
        )


class Defender:
    """The same player can start with or without the puck."""

    def __init__(self, base, wrist, learned):
        self.base = base
        self.motor = student.Motor(learned[9] if len(learned) > 9 and learned[9] is not None else wrist)
        self.reader, self.net, self.mu, self.sd, self.notes = learned[:5]
        self.touch = learned[5] if len(learned) > 5 else None
        self.route = learned[6] if len(learned) > 6 else None
        self.catcher = learned[7] if len(learned) > 7 else None
        self.risk = learned[8] if len(learned) > 8 else None
        self.tactic = learned[10] if len(learned) > 10 else None
        self.situation = learned[11] if len(learned) > 11 else None
        self.protect = learned[12] if len(learned) > 12 else None
        self.chase = learned[13] if len(learned) > 13 else None
        self.settled = learned[14] if len(learned) > 14 else None
        self.sweep = learned[15] if len(learned) > 15 else None
        self.reaction = learned[16] if len(learned) > 16 else None
        self.native = learned[18] if len(learned) > 18 else None
        self.ready = learned[17] if len(learned) > 17 else None
        self.pose = None
        self.approach = None
        if len(learned) > 19 and learned[19] is not None:
            from .entry import Attempt

            self.approach = Attempt(learned[19])
        self.outlet = None
        if len(learned) > 20 and learned[20] is not None:
            from .entry import Attempt

            self.outlet = Attempt(learned[20], carrying=True)
        self.rescue = None
        if len(learned) > 21 and learned[21] is not None:
            from .rescue import Reach

            self.rescue = Reach(learned[21])
        self.tracker = None
        if len(learned) > 22 and learned[22] is not None:
            from .observer import Tracker

            self.tracker = Tracker(learned[22])
        self.transfer = None
        if len(learned) > 23 and learned[23] is not None:
            from .settle import Settle

            self.transfer = Settle(learned[23])
        self.edge = None
        if len(learned) > 24 and learned[24] is not None:
            from .tip import Grip

            self.edge = Grip(learned[24])
        from . import clearance, duet

        self.height = None
        if len(learned) > 28 and learned[28] is not None:
            from . import lowstick

            self.height = lowstick.Check(learned[28])
        self.duet = duet.Contest(learned[26]) if len(learned) > 26 and learned[26] else None
        self.exit = clearance.Exit(learned[27]) if len(learned) > 27 and learned[27] else None
        self.lane = None
        if len(learned) > 25 and learned[25] is not None:
            from .contain import Pursuit

            self.lane = Pursuit(learned[25])

    def reset(self):
        self.base.reset()
        self.motor.reset()
        self.belief = mind.Memory(self.reader)
        self.pose = self.last = self.probs = None
        self.info = self.vote = self.secondary = None
        self.pressure = 0.0
        self.choice = None
        self.advantage = None
        self.front = np.zeros(2, "f")
        self.cover = None
        self.interval = None
        self.hunt = self.carry_state = None
        if self.approach is not None:
            self.approach.reset()
        if self.outlet is not None:
            self.outlet.reset()
        if self.rescue is not None:
            self.rescue.reset()
        if self.tracker is not None:
            self.tracker.reset()
        if self.transfer is not None:
            self.transfer.reset()
        if self.edge is not None:
            self.edge.reset()
        if self.lane is not None:
            self.lane.reset()
        if self.duet is not None:
            self.duet.reset()
        if self.exit is not None:
            self.exit.reset()
        if self.height is not None:
            self.height.reset()

    @torch.inference_mode()
    def step(self, obs, roles):
        seats = np.flatnonzero(roles)
        if len(seats) != 1 or seats[0] != 0 or not 0 < obs[0, 82] < 110 or obs[0, 94] < 110:
            raise ValueError("This experiment is 1v1 only")
        o = obs[seats]
        old = self.motor.old
        h = student.flip(o[:, 10])
        if old is None:
            old = student.reset_wrist(o)
            self.pose = np.column_stack([np.zeros((len(o), 5), "f"), old * h])
        one = self.belief.prev[-1] if self.belief.prev else o
        three = self.belief.prev[0] if self.belief.prev else o
        belief = self.belief.step(o)
        if self.tracker is not None:
            # Only update the three possession probabilities.
            belief[:, :3] = self.tracker.step(o)
        x = scene(o, one, three, belief, self.pose)
        foot, hand = self.net(torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6)))
        feet = foot[0].softmax(-1).numpy()
        if self.probs is not None:
            feet = 0.62 * feet + 0.38 * self.probs
        self.probs = feet
        take = ACTIONS[int(feet.argmax())].copy()
        take[0] *= h[0, 0]
        request = self.base.step(obs, roles)
        pre = request[seats, :5].copy()
        # Keep a short trace through a spill. A confident catch hands control straight back.
        p = float(belief[0, 2])
        if self.last is not None:
            p = max(p, 0.79 * self.last * (1 - float(belief[0, 1])))
        self.last = p
        use_defense = use_attack = True
        if self.tactic is not None:
            from .contest import outcome

            value, spec = outcome(self.tactic, o)
            on_attack = spec["attack"]
            active = float(belief[0, 1]) if on_attack else p
            # Remember an assessment through a contest. Once control
            # changes, consider the geometry of the next challenge afresh.
            if self.advantage is None or active < 0.26:
                self.advantage = value
                self.choice = value > spec["limit"]
            else:
                self.advantage = 0.965 * self.advantage + 0.035 * value
                if abs(self.advantage - spec["limit"]) > 0.065:
                    self.choice = self.advantage > spec["limit"]
            if on_attack:
                use_attack = self.choice
            else:
                use_defense = self.choice
        emergency = 0.0
        if self.situation is not None:
            from .situation import infer

            kind, reach, cfg = infer(self.situation, o)
            self.front = np.maximum(kind[:, 1], self.front * 0.963)
            use_attack = cfg["attack"] and self.front[0] >= cfg["level"]
            use_defense = cfg["defense"] and self.front[1] >= cfg["level"]
            if cfg["defense"]:
                # While covering, keep skating. The neural blade can still
                # intervene if the reader sees a last chance at the puck.
                arrive = max(float(reach[0]), float(belief[0, 5]))
                emergency = min(1.0, max(0.0, (arrive - 0.36) * 2.4)) * float(kind[1, 2])
        guard = use_defense and p >= self.notes.get("threshold", 0.48)
        if guard and self.notes.get("feet", True):
            request[0, :5] = take
        settled_read = None
        if self.settled is not None:
            from . import poise

            self.carry_state, ready_now, settled_read = poise.react(self.settled, x, self.carry_state)
            use_attack = use_attack and ready_now
        selected = False
        if self.route is not None:
            from .route import choose

            self.vote, confidence, meta = choose(self.route, x, self.vote)
            carry = float(belief[0, 1])
            # Soft agreement between independently trained predictions
            # for the backcheck. Separate settings let us test either skill.
            help_ok = True
            if self.risk is not None:
                from . import shield

                probability, _, cue = shield.forecast(self.risk, x)
                self.pressure = max(probability, self.pressure * 0.88)
                help_ok = self.pressure > cue["minimum"]
            if self.protect is not None:
                self.cover, quality, protection = choose(self.protect, x, self.cover)
            if guard and meta["chase"]:
                w = min(1.0, meta["chase"] * (0.68 + 0.62 * confidence))
                pick = (1 - w) * feet + w * self.vote
                if confidence < meta.get("chase_min", 0):
                    pick = None
                    request[0, :5] = pre[0]
            elif (
                self.protect is not None
                and use_attack
                and help_ok
                and carry > 0.58
                and quality >= protection.get("min_conf", 0.60)
            ):
                pick = self.cover
            elif (
                use_attack
                and help_ok
                and carry > 0.58
                and meta["attack"]
                and confidence >= meta.get("min_conf", 0.45)
            ):
                pick = self.vote
            else:
                pick = None
            if pick is not None:
                selected = not guard
                use = ACTIONS[int(pick.argmax())].copy()
                use[0] *= h[0, 0]
                request[0, :5] = use
        rush = 0.0
        if self.catcher is not None:
            m, mu, sd, tune = self.catcher
            leg, reaction = m(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
            surprise = reaction[0, 2:4].sigmoid().numpy()
            need = leg[0].softmax(-1).numpy()
            if self.secondary is not None:
                need = 0.62 * need + 0.38 * self.secondary
            self.secondary = need
            # Estimate whether we're goal-side and how quickly the attacker is coming.
            # The same skater can switch roles on every decision of a contest.
            urgency = float(surprise[0] * (0.54 + 0.46 * surprise[1]))
            rush = min(1.0, max(0.0, (urgency - 0.17) * 1.65))
            if guard and tune.get("contain") and urgency > 0.48:
                # The original policy won more recoveries in long
                # chases. Preserve it until the reader sees a chance to strike.
                request[0, :5] = pre[0]
            elif guard and urgency * tune["feet"] > 0.47:
                use = ACTIONS[int(need.argmax())].copy()
                use[0] *= h[0, 0]
                request[0, :5] = use
        chase_read = None
        if self.chase is not None:
            from . import backcheck

            self.hunt, chance, details = backcheck.choose(self.chase, x, self.hunt)
            opinion, late = self.hunt
            engage = guard and late >= details["limit"]
            if engage:
                use = backcheck.ACTIONS[int(opinion.argmax())].copy()
                use[0] *= h[0, 0]
                request[0, :5] = use
            chase_read = [late, chance, float(engage)]
        if self.lane is not None:
            self.lane.act(o, belief, request)
        if self.approach is not None:
            self.approach.act(o, belief, x, request)
        if self.outlet is not None:
            self.outlet.act(o, belief, x, request)
        aim = self.motor.step(o, request[seats, :5], request[seats, 5:8]) * h
        delta = hand[0].numpy()
        mix = max(0.0, min(1.0, (p - 0.15) / 0.64)) * self.notes.get("amount", 1.0)
        if rush:
            w = min(1.0, tune["hands"] * rush)
            delta = delta + w * (reaction[0].numpy() - delta)
            mix = mix + w * (max(0.0, min(1.0, (p - 0.15) / 0.64)) - mix)
        if self.catcher is not None and tune.get("contain"):
            chance = float(belief[0, 5] + 0.57 * belief[0, 6])
            availability = min(1.0, max(0.0, (chance - 0.055) * 3.2))
            mix *= 1 - rush * (1.0 - availability)
        if not use_defense:
            mix *= emergency
        suggested = old[0, 1:] + delta[:2] * student.SCALE[1:]
        if mix:
            aim[0, 1:] += mix * (suggested - aim[0, 1:])
            aim = np.clip(
                old + np.clip(aim - old, -student.LIMIT, student.LIMIT), student.LO, student.HI
            )
            self.motor.rate = aim - old
            self.motor.old = aim
        request[seats, 5:8] = h * aim
        if self.touch is not None:
            refinement = self.touch.move(x, o, self.pose, request[seats], belief, p)
            if np.any(refinement):
                aim[:, 1:] += refinement
                aim = np.clip(
                    old + np.clip(aim - old, -student.LIMIT, student.LIMIT), student.LO, student.HI
                )
                self.motor.old = aim
                self.motor.rate = aim - old
                request[seats, 5:8] = h * aim
        sweep_read = None
        if self.sweep is not None:
            from . import parry

            move, reach_weight, sweep_read = parry.suggest(
                self.sweep, x, old, p, float(belief[0, 1]), self.hunt[1]
            )
            if reach_weight > 0.0:
                aim[0, 1:] += reach_weight * (move - aim[0, 1:])
                aim = np.clip(
                    old + np.clip(aim - old, -student.LIMIT, student.LIMIT), student.LO, student.HI
                )
                self.motor.old = aim
                self.motor.rate = aim - old
                request[seats, 5:8] = h * aim
        tap_read = None
        if self.reaction is not None:
            from . import response

            offset, tap_read = response.infer(
                self.reaction, x, o, self.pose, request[seats], belief, settled_read, self.hunt[1]
            )
            if np.any(offset):
                aim[0, 1:] += offset
                aim = np.clip(
                    old + np.clip(aim - old, -student.LIMIT, student.LIMIT), student.LO, student.HI
                )
                self.motor.old = aim
                self.motor.rate = aim - old
                request[seats, 5:8] = h * aim
        position_read = None
        if self.ready is not None:
            from . import ready

            aim, position_read = ready.infer(self.ready, o, old, aim, belief, p)
            self.motor.old = aim
            self.motor.rate = aim - old
            request[seats, 5:8] = h * aim
        ranked = None
        if self.native is not None:
            from . import physical

            chosen, self.interval, ranked = physical.apply(
                self.native, o, self.pose, request[seats], belief, self.interval
            )
            if ranked[-1]:
                request[seats] = chosen
                aim = chosen[:, 5:8] * h
                self.motor.old = aim
                self.motor.rate = aim - old
        if self.rescue is not None:
            chosen, emergency_action = self.rescue.act(o, self.pose, request[seats], belief)
            if emergency_action is not None:
                ranked = emergency_action
                if ranked[-1]:
                    request[seats] = chosen
                    aim = chosen[:, 5:8] * h
                    self.motor.old = aim
                    self.motor.rate = aim - old
            elif ranked is None:
                ranked = [0.0] * 4
        if self.transfer is not None:
            chosen = self.transfer.act(o, self.pose, request[seats], belief, self.tracker)
            if self.transfer.output[-1]:
                request[seats] = chosen
                aim = chosen[:, 5:8] * h
                self.motor.old = aim
                self.motor.rate = aim - old
        if self.edge is not None:
            chosen = self.edge.act(o, self.pose, request[seats], belief, self.tracker)
            if self.edge.output[-1]:
                request[seats] = chosen
                aim = chosen[:, 5:8] * h
                self.motor.old = aim
                self.motor.rate = aim - old
        if self.duet is not None:
            chosen = self.duet.act(o, belief, x, self.pose, request[seats], self.tracker)
            if self.duet.output[-1]:
                request[seats] = chosen
                aim = chosen[:, 5:8] * h
                self.motor.old = aim
                self.motor.rate = aim - old
        if self.exit is not None:
            chosen = self.exit.act(o, belief, x, self.pose, request[seats])
            if self.exit.output[-1]:
                request[seats] = chosen
                aim = chosen[:, 5:8] * h
                self.motor.old = aim
                self.motor.rate = aim - old
        if self.height is not None:
            chosen = self.height.act(o, belief, self.pose, request[seats])
            if self.height.output[-1]:
                request[seats] = chosen
                self.motor.old = chosen[:, 5:8] * h
                self.motor.rate = self.motor.old - old
        self.pose = request[seats].copy()
        j = self.base.brain.cells
        self.base.memory[0, seats, j : j + 4] = (encode(torch.from_numpy(request[seats])) + 1).to(
            self.base.memory
        )
        # Read-only decision log. None of this is supplied as a new observation.
        self.info = np.r_[
            belief[0, :3],
            p,
            float(guard),
            pre[0],
            self.front,
            emergency,
            self.pressure,
            float(selected),
            mix,
            belief[0, 5:7],
            belief[0, 9:11],
        ].astype("f")
        if chase_read is not None or settled_read is not None:
            self.info = np.r_[
                self.info,
                chase_read if chase_read is not None else [0.0, 0.0, 0.0],
                settled_read if settled_read is not None else [],
            ].astype("f")
        if sweep_read is not None:
            self.info = np.r_[self.info, sweep_read].astype("f")
        if tap_read is not None:
            self.info = np.r_[self.info, tap_read].astype("f")
        if position_read is not None:
            self.info = np.r_[self.info, position_read].astype("f")
        if (
            self.approach is not None
            or self.outlet is not None
            or ranked is not None
            or (position_read is not None and len(self.info) != 22)
        ):
            self.info = np.r_[
                self.info[:20],
                chase_read or [0.0] * 3,
                settled_read if settled_read is not None else [0.0] * 7,
                sweep_read or [0.0] * 5,
                tap_read or [0.0] * 4,
                position_read or [0.0] * 2,
                ranked or [0.0] * 4,
            ].astype("f")
        if self.approach is not None or self.outlet is not None:
            self.info = np.r_[
                self.info, self.approach.output if self.approach is not None else [0.0] * 4
            ].astype("f")
        if self.outlet is not None:
            self.info = np.r_[self.info, self.outlet.output].astype("f")
        # Fixed slots keep recordings readable even when a model is omitted.
        for offset, head in (
            (53, self.transfer),
            (57, self.edge),
            (61, self.lane),
            (65, self.duet),
            (69, self.exit),
            (73, self.height),
        ):
            if head is not None:
                self.info = np.r_[self.info, np.zeros(offset - len(self.info), "f"), head.output].astype(
                    "f"
                )
        return request
