"""Practice a moving release with learned puck transfers. NumPy inference only."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np
from phl_brains.ctu import tracking
from phl_brains.runtime import Result, compile_brain
from examples import handoff
from examples.release import moving
from examples.release.skater import AXES, CARRY, SHOT, STEP, EMPTY
from . import ROOT, POWER, TIMING, power
from .release import pick
from .transfer import Transfer


@dataclass(frozen=True)
class Plan:
    timing: str
    threshold: float
    rank: int
    frontal_only: bool
    extent: int = 1


PLANS = {
    "quick": Plan("active", 0.39, 2, False),
    "front": Plan("speed", 0.39, 2, True),
    "early": Plan("active", 0.39, 1, True, 2),
    "narrow": Plan("speed", 0.48, 0, True, 0),
}


def aperture(x, dt=0.15):
    """Signed angle at the puck, degrees. Project its current velocity for dt seconds."""
    dx = x["goal.right"] - x["puck.right"] - dt * x["puck.vr"]
    dz = x["goal.ahead"] - x["puck.ahead"] - dt * x["puck.vf"]
    d = x["attack_right"] * dx + x["attack_ahead"] * dz
    lateral = x["attack_right"] * dz - x["attack_ahead"] * dx
    w = tracking.HALF
    return math.degrees(math.atan2(2 * w * d, d * d + lateral * lateral - w * w))


def loading_angle(x):
    sign = 1 if x["goal.right"] < x["puck.right"] else -1
    dx = (x["goal.right"] - x["puck.right"]) * sign
    dz = x["goal.ahead"] - x["puck.ahead"]
    a = math.atan2((x["puck.right"] + 0.5 * x["hand"]) * sign, x["puck.ahead"] - 0.30)
    return a - math.atan2(dx, dz)


def window(x, style):
    if moving.offer(x):
        return True
    if not style.extent:
        return False
    if not (
        x["close_control"]
        and not x["fallen"]
        and 4.5 < x["goal.distance"] <= 23.5
        and x["goal.ahead"] > 1.0
        and x["stick.gap"] < 0.72
        and x["puck.height"] < 0.27
    ):
        return False
    a = loading_angle(x)
    sign = 1 if x["goal.right"] < x["puck.right"] else -1
    yaw = math.atan2((x["stick.right"] + 0.5 * x["hand"]) * sign, x["stick.ahead"] - 0.30)
    turn = math.atan2((x["puck.right"] + 0.5 * x["hand"]) * sign, x["puck.ahead"] - 0.30)
    return (
        (0.61 < a < 2.24 and yaw - turn > -0.02)
        if style.extent == 2
        else (0.81 < a < 2.16 and yaw - turn > 0.018)
    ) and 1.16 < math.hypot(x["puck.right"] + 0.5 * x["hand"], x["puck.ahead"] - 0.3) < 2.52


def commit(p, s):
    fast = 0.25 if not s.extent else 0.20
    return p.on >= s.threshold or p.fast_on >= fast


def wrist(x, state, nets, style):
    """Start a motion from the current pose or continue its short follow-through.

    Positive age runs through the swing. Negative ages count down a rest.
    No access to a recording, CTU reset, future steering or score.
    """
    age = int(state[5])
    previous = np.array([state[7], state[3], state[4]])
    plan = state[8:] or EMPTY
    if x["fallen"]:
        age = -3
    if age == 0 and x["time"] > 0 and window(x, style):
        choice = pick(x, state[:2], previous, nets, style.rank)
        if commit(choice, style):
            age = 1
            plan = tuple(map(float, choice.swing.ravel()))
        else:
            age = -4 if not style.extent else -2
    request = None
    if age > 0:
        base = np.array([x["base." + k] for k in AXES])
        if age <= 8:
            target = np.array(plan[3 * (age - 1) : 3 * age])
        elif age == 9:
            target = previous
        elif age <= 12:
            target = previous + np.clip(0.56 * (base - previous), [-1, -7, -15], [1, 7, 15])
        else:
            target = base
        request = previous + np.clip(target - previous, -STEP, STEP)
        request[0] = np.rint(request[0])
        age = age + 1 if age < 14 else -5
    elif age < 0:
        age += 1
    return request, float(age), plan if age > 0 else EMPTY


class Pulse:
    """A research controller. Keep the full memory per skater, resetting it each shift."""

    name = "Pulse"

    def __init__(self, body, version="quick"):
        self.style = PLANS[version]
        self.body = compile_brain(body.canonical)
        self.tempo = compile_brain((ROOT.parent / "tempo.brain.json").read_bytes())
        self.nets = power()
        self.tools = Transfer(self.style.timing)
        source = sha256()
        for directory, names in [
            (ROOT, ["__init__", "player", "release", "transfer"]),
            (ROOT.parent / "release", ["__init__", "skater", "moving", "motion"]),
        ]:
            for stem in names:
                source.update((directory / (stem + ".py")).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.pulse.practice.1",
            version=version,
            controller=source.hexdigest(),
            skater=self.body.digest,
            tempo=self.tempo.digest,
            carry=self.tools.actors[0].digest,
            timing=TIMING,
            power=POWER,
        )
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def reset(self, a):
        return handoff.ZERO + a + (0.0,) * 10 + a + EMPTY

    def step(self, x, memory=handoff.ZERO):
        if memory == handoff.ZERO:
            memory = self.reset(handoff.ZERO)
        if len(memory) != 26 + 8 + len(EMPTY):
            raise ValueError("Missing skater, carry or shot state")
        body, palms, shot = memory[:8], memory[8:26], memory[26:]
        near = x["goal.distance"] <= 21.5
        angle = aperture(x)
        release = angle >= 5
        request, age, plan = wrist(
            x if release or shot[5] > 0 else dict(x, close_control=0), shot, self.nets, self.style
        )
        shooting = request is not None
        zone = x["goal.distance"] <= 26.5 and angle >= 4
        if self.style.frontal_only:
            zone = zone and loading_angle(x) < 0.98
        ok = (
            not shooting
            and not x["fallen"]
            and x["wall.distance"] > 0.85
            and x["goal.distance"] > 6.0
            and x["threat"] > 1.15
            and x["puck.height"] < 0.38
            and x["puck.ahead"] > -0.2
        )
        start = zone and x["vf"] > 1.7 and x["stick.gap"] <= 0.62 and abs(x["puck.closing"]) < 4.4
        taking = ok and (palms[-1] > 0 or start)
        if taking:
            drive = self.tools.step(x, palms)
            carry = bool(drive.fired)
            keep = list(drive.memory)
        else:
            drive = self.tempo.step(x, palms[:8])
            carry = len(self.tempo.rules) in drive.fired
            if not near and x["stick.gap"] > 0.52 and palms[6] < 1.5:
                carry = False
            keep = list(drive.memory) + [0.0] * 10
            if (
                shooting
                or (near and not carry)
                or (palms[6] <= 1.5 and (x["stick.gap"] > 0.52 or abs(x["puck.closing"]) > 2.7))
            ):
                keep[6] = 0.0
        active = carry or shooting
        move = self.body.step(x, body[:-1] + (float(active),))
        out = move.controls.copy()
        assigned = move.assigned
        fired = move.fired
        if active:
            if shooting:
                out.update(zip(AXES, map(float, request)))
            else:
                out.update({k: drive.controls[k] for k in AXES})
            assigned = assigned | handoff.WRIST
            fired = (*fired, SHOT if shooting else CARRY)
        if x["time"] > 0:
            for axis, i, limit in zip(AXES, (7, 3, 4), STEP):
                if abs(out[axis] - shot[i]) > limit:
                    out[axis] = float(shot[i] + np.copysign(limit, out[axis] - shot[i]))
                    assigned = assigned | {axis}
        roll, pitch, yaw = (out[k] for k in AXES)
        keep[3], keep[4], keep[7] = pitch, yaw, roll
        arm = (x["attack_right"], x["attack_ahead"], 9.0, pitch, yaw, age, 0.0, roll)
        return Result(out, move.memory + tuple(keep) + arm + plan, assigned, fired)
