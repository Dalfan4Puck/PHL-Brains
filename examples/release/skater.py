"""Combine an editable skater, Tempo and the moving shot selector in practice.

Run on fixed public tapes anywhere with NumPy. Playing new shifts requires
a local Windows CTU installation. This controller is outside the v1 league.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples import handoff, rink
from phl_brains.ctu import cli
from phl_brains.runtime import Result, compile_brain

from . import ROOT, moving

CARRY, SHOT = 33, 34
AXES = ("roll", "pitch", "yaw")
STEP = np.array([1.0, 14.0, 27.0])
EMPTY = (0.0,) * 39


def wrist(x, state, nets):
    """Start a motion from the current pose or continue its short follow-through.

    Positive age runs through the swing. Negative ages count down a rest.
    No access to a recording, CTU reset, future steering or score.
    """
    age = int(state[5])
    previous = np.array([state[7], state[3], state[4]])
    plan = state[8:] or EMPTY
    if x["fallen"]:
        age = -3
    if age == 0 and x["time"] > 0 and moving.offer(x):
        pick = moving.choose(x, state[:2], previous, nets)
        if pick.accepted:
            age = 1
            plan = tuple(map(float, pick.swing.ravel()))
        else:
            age = -4
    request = None
    if age > 0:
        base = np.array([x["base." + k] for k in AXES])
        if age <= 8:
            target = np.array(plan[3 * (age - 1):3 * age])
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


class Skater:
    """A local research player. The movement brain must reserve mem.7 for a handoff."""

    name = "Neural skater"

    def __init__(self, body, version="film"):
        self.body = compile_brain(body.canonical)
        self.tempo = compile_brain((ROOT.parent / "tempo.brain.json").read_bytes())
        self.nets = moving.weights(version)
        source = sha256()
        for file in (Path(__file__), ROOT / "moving.py", ROOT / "motion.py", ROOT / "__init__.py"):
            source.update(file.read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.moving.practice.1", controller=source.hexdigest(),
            skater=body.digest, handle=self.tempo.digest, version=version,
            weights=moving.WEIGHTS if version == "film" else moving.MIXED,
        )
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode("ascii")).hexdigest()

    def step(self, x, memory=handoff.ZERO):
        if memory == handoff.ZERO:
            memory = handoff.ZERO * 3 + EMPTY
        if len(memory) != 24 + len(EMPTY):
            raise ValueError("Expected two skater states and a release plan")
        body, palms, shot = memory[:8], memory[8:16], memory[16:]
        tempo = self.tempo.step(x, palms)
        near = x["goal.distance"] <= 21.5
        carry = len(self.tempo.rules) in tempo.fired
        if not near and x["stick.gap"] > 0.52 and palms[6] < 1.5:
            carry = False
        request, age, plan = wrist(x, shot, self.nets)
        shooting = request is not None
        active = carry or shooting
        # Same decision and same state for movement and hands. Only the
        # movement policy knows what to do with the handoff signal.
        move = self.body.step(x, body[:-1] + (float(active),))
        out = move.controls.copy()
        assigned = move.assigned
        fired = move.fired
        if active:
            if shooting:
                out.update(zip(AXES, map(float, request)))
            else:
                out.update({k: tempo.controls[k] for k in AXES})
            assigned = assigned | handoff.WRIST
            fired = (*fired, SHOT if shooting else CARRY)
        elif x["time"] > 0:
            for axis, i, limit in zip(AXES, (7, 3, 4), STEP):
                if abs(out[axis] - shot[i]) > limit:
                    out[axis] = float(shot[i] + np.copysign(limit, out[axis] - shot[i]))
                    assigned = assigned | {axis}
        roll, pitch, yaw = (out[k] for k in AXES)
        hold = list(tempo.memory)
        hold[3], hold[4], hold[7] = pitch, yaw, roll
        if (shooting or (near and not carry)
                or (palms[6] <= 1.5 and (x["stick.gap"] > 0.52 or abs(x["puck.closing"]) > 2.7))):
            hold[6] = 0.0
        arm = (x["attack_right"], x["attack_ahead"], 9.0, pitch, yaw, age, 0.0, roll)
        return Result(out, move.memory + tuple(hold) + arm + plan, assigned, fired)


def recorded(player, name, folder, fetch):
    """Locate possible releases on fixed observations from the D01–04 split."""
    from phl_brains.ctu.skater import LAG, view

    for j, leg, a in rink.readings(name, folder, fetch=fetch):
        if leg["check"]:
            continue
        slot = 5 * ((j - 1) % 2)
        b = a["b"]
        state = handoff.ZERO
        offers, handles, releases = [], 0, []
        for t, row in enumerate(a["commands"]):
            x = view(b[t], b[max(0, t - LAG)], a["f"][t, 4:10], leg["roles"], slot, row[slot], t, 900)
            if moving.offer(x):
                offers.append(t)
            action = player.step(x, state)
            state = action.memory
            handles += int(CARRY in action.fired)
            if SHOT in action.fired and state[21] == 2:
                releases.append(t)
        yield dict(shift=j, start=leg["start"], side=leg["candidate"], decisions=len(a["commands"]),
                   carry_decisions=handles, pose_frames=offers, swing_starts=releases)


def main():
    from progress.practice import MODES

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skater", default=str(ROOT.parent / "cradle.brain.json"))
    p.add_argument("--model", choices=("film", "mixed"), default="film")
    run = p.add_mutually_exclusive_group(required=True)
    run.add_argument("--tape", choices=tuple(rink.MATCHES))
    run.add_argument("--play", type=Path, help="New directory for an unranked series")
    p.add_argument("--folder", type=Path, default=rink.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--against", default=str(ROOT.parent / "gather.brain.json"))
    p.add_argument("--starts", type=int, default=4)
    p.add_argument("--mode", choices=MODES, default="1v1-g")
    p.add_argument("--build", default="B1692")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    player = Skater(cli.entry(args.skater), args.model)
    print("Practice only.", player.digest)
    if args.tape:
        print("Fixed recording. Swing starts are decisions, not measured shots.")
        for item in recorded(player, args.tape, args.folder, args.fetch):
            print(json.dumps(item))
    else:
        handoff.play(player, args)


if __name__ == "__main__":
    main()
