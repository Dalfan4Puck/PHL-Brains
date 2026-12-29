"""Play a practice series with learned routes, a wrist and a choice of release."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from examples import handoff
from examples.craft.forward import bound, carrying
from examples.drive import ROOT as DRIVE
from examples.drive.player import Drive, preparing
from examples.drive.choose import selection
from examples.pulse import player
from examples.release.skater import AXES, CARRY, SHOT, EMPTY
from phl_brains import CONTROLS
from phl_brains.ctu import cli, series
from phl_brains.runtime import Result
from . import ROOT, MODELS
from .course import Course, COLD
from .wrist import Wrist, KEEP

STEERING = 494


class Flow(Drive):
    """Use Course during control, leave recovery and off-puck assignments with the coach."""

    name = "Flow"

    def __init__(self, coach=None, *, hands="smooth", release="drive", routes=True):
        if coach is None:
            coach = cli.entry(DRIVE / "inside.brain.json")
        super().__init__(coach)
        self.route = Course() if routes else None
        self.wave = None if hands == "standard" else Wrist(hands)
        self.release = release
        shot_source = None
        if release == "finish":
            try:
                from examples.finish.player import Finish
            except ModuleNotFoundError as e:
                if e.name not in ("examples.finish", "examples.finish.player"):
                    raise
                raise ValueError(
                    "The optional Finish player is required. See research/flight/ATTACK.md."
                ) from e
            self.finish = Finish(coach, least=None)
            shot_source = self.finish.digest
        elif release == "snap":
            from examples.snap.player import Snap
            from examples.snap.release import selection as snap_choice

            snap = Snap(coach)
            self.clock = snap.clock
            self.snap_choice = snap_choice
            shot_source = snap.digest
        elif release != "drive":
            raise ValueError("Unknown release")
        digest = sha256()
        for file in ("__init__.py", "forecast.py", "wrist.py", "course.py", "player.py"):
            digest.update((ROOT / file).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.flow.practice.1",
            base=self.manifest,
            source=digest.hexdigest(),
            models={k: v[0] for k, v in MODELS.items()},
            hands=hands,
            routes=bool(routes),
            release=release,
            shot=shot_source,
        )
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def wants(self, x, old):
        if self.release == "finish":
            return self.finish.wants(x, old)
        armed = x if player.aperture(x) >= 5 else dict(x, close_control=0.0)
        if x["fallen"] or x["time"] <= 0 or not player.window(armed, self.style):
            return -1.0, None
        if self.release == "snap":
            swing = self.snap_choice(armed, old, self.base, self.strike, self.clock)
        else:
            swing = selection(armed, old, self.base, self.strike)
        return (-2.0, None) if swing is None else (1.0, swing)

    def reset(self, arm):
        return super().reset(arm) + KEEP

    def step(self, x, memory=handoff.ZERO):
        if memory == handoff.ZERO:
            h = (
                x["attack_right"],
                x["attack_ahead"],
                9.0,
                x["base.pitch"],
                x["base.yaw"],
                0.0,
                0.0,
                x["base.roll"],
            )
            memory = self.reset(h)
        if len(memory) != 34 + len(EMPTY) + len(KEEP):
            raise ValueError("Missing skater, wrist or shot state")
        sweep = memory[-len(KEEP) :]
        memory = memory[: -len(KEEP)]
        nextsweep = KEEP
        body = memory[:8]
        live = memory[8:10]
        old = memory[26:34]
        shooting = memory[26:]
        prior = np.array([old[7], old[3], old[4]])
        armed = x if player.aperture(x) >= 5 or old[5] > 0 else dict(x, close_control=0.0)
        if old[5] == 0:
            status, swing = self.wants(x, old)
            plan = EMPTY if swing is None else tuple(map(float, swing.ravel()))
            shooting = old[:5] + (status,) + old[6:] + plan
        # Continue a chosen swing with Pulse's actuator. No other code issues shots.
        request, age, plan = player.wrist(armed, shooting, self.base.nets, self.style)
        a = self.body.step(x, body[:7] + (float(request is not None),))
        out = a.controls.copy()
        fired = a.fired
        nextlive = (0.0, 0.0)
        shot = request is not None
        nav = COLD
        if not shot:
            u = np.asarray([out[c] for c in CONTROLS[:5]], "f")
            if self.route is not None:
                q, nav = self.route.step(x, old, memory[10:26], u)
                if nav[7] > 0:
                    out.update(zip(CONTROLS[:5], map(float, q)))
                    fired = (*fired, STEERING)
        if shot:
            fired = (*fired, SHOT)
        elif carrying(x):
            keys = np.array([out[j] for j in CONTROLS[:5]], "f")
            motor = self.draw if preparing(x, self.drill) else self.motor
            if self.wave and motor is self.motor:
                request, nextsweep = self.wave.step(x, old, keys, sweep)
            else:
                request, nextlive = motor.step(x, old, keys, live)
            fired = (*fired, CARRY)
        else:
            request = np.asarray([out[k] for k in AXES], float)
        roll, pitch, yaw = map(float, bound(prior, request, shot))
        out.update(zip(AXES, (roll, pitch, yaw)))
        arm = (x["attack_right"], x["attack_ahead"], 9.0, pitch, yaw, age, 0.0, roll)
        result = a.memory + tuple(map(float, nextlive)) + tuple(nav) + arm + plan + nextsweep
        assigned = a.assigned | handoff.WRIST
        if nav[7]:
            assigned = assigned | frozenset(CONTROLS[:5])
        return Result(out, result, assigned, fired)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--coach", type=Path, default=DRIVE / "inside.brain.json")
    p.add_argument("--release", choices=("drive", "finish", "snap"), default="drive")
    p.add_argument("--hands", choices=("standard", "smooth", "wide", "active"), default="smooth")
    p.add_argument("--coach-only", action="store_true", help="Use the base coach for all skating decisions")
    p.add_argument(
        "--starts",
        nargs="+",
        choices=tuple(f"D{i:02d}" for i in range(1, 7)),
        default=[f"D{i:02d}" for i in range(1, 7)],
    )
    args = p.parse_args()
    if len(set(args.starts)) != len(args.starts):
        p.error("Each start runs on both sides. Select it once.")
    cli.numerics()
    try:
        bot = Flow(cli.entry(args.coach), release=args.release, hands=args.hands, routes=not args.coach_only)
    except ValueError as e:
        p.error(str(e))
    print(bot.name, bot.digest, bot.release, args.hands)
    pair = bot, cli.entry(ROOT.parent / "gather.brain.json")
    series.play(pair, args.starts, 30, args.output, "B1692", traces=True, tapes=True, mode="1v1-g")
    series.audit(args.output, pair)


if __name__ == "__main__":
    main()
