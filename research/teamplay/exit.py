"""Free a stalled off-puck skater, then return the play to Flow."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from functools import partial
import json
from pathlib import Path

import numpy as np
from examples import handoff
from examples.flow.player import Flow, SHOT, STEERING
from phl_brains import CONTROLS
from phl_brains.ctu import cli, drills, series
from phl_brains.runtime import Result
from . import FEATURES, traffic

INITIAL = (0.0,) * 6
ESCAPE = 496


@lru_cache(1)
def plans():
    return traffic.menu()


def choose(x, old, previous):
    dt = (0.03, 0.03, 0.04)[round(30 * x["time"]) % 3]
    rate = (old[0] * x["attack_ahead"] - old[1] * x["attack_right"]) / dt
    row = np.asarray([x[k] for k in FEATURES], "f")
    scores = traffic.forecast(row, plans(), previous=previous, spin=np.clip(rate, -5.5, 5.5))["values"]
    merit = scores.mean(0) - 0.55 * scores.std(0)
    return int(merit.argmax())


def intervene(x, state, old, keys, busy):
    """Reserve the feet for up to two thirds of a second. Yield on an incoming puck."""
    eligible = not (
        busy or x["fallen"] or x["close_control"] or x["puck.distance"] < 2.65 or x["stick.gap"] < 1.68
    )
    gap = min(x[y + ".distance"] for y in ["rival1", "mate1", "our_goalie", "goalie"])
    cage = np.hypot(max(0.0, abs(x["x"]) - 1.68), max(0.0, abs(abs(x["z"]) - 40.72) - 0.86))
    hazard = cage < 0.97 or gap < 1.14 or x["wall.distance"] < 0.64
    slow = x["speed"] < 1.6
    delay = state[0] + 1 if eligible and hazard and slow else 0.0
    cooldown = max(0.0, state[3] - 1.0)
    elapsed = state[1]
    pick = int(state[2])
    active = False
    if eligible:
        if elapsed == 0 and delay >= 5 and cooldown == 0:
            pick = choose(x, old, state[4:6])
            elapsed = 1.0
        if elapsed > 0.0:
            n = int(elapsed) - 1
            keys = plans()[pick, n // 4].copy()
            active = True
            if elapsed >= 20 or (elapsed >= 12 and (not hazard or x["speed"] > 2.5)):
                elapsed = 0.0
                cooldown = 4.0
                delay = 0.0
            else:
                elapsed += 1.0
    else:
        elapsed = 0.0
    return keys, active, (float(delay), elapsed, float(pick), cooldown, float(keys[0]), float(keys[1]))


class Exit(Flow):
    """Active plus one intervention on off-puck movement. Wrist commands are unchanged."""

    name = "Exit"

    def __init__(self, release="drive", *, lanes=False, weights=None):
        super().__init__(hands="active", release=release)
        code = sha256()
        for p in (Path(__file__), Path(traffic.__file__)):
            code.update(p.read_bytes().replace(b"\r\n", b"\n"))
        self.recovery = intervene
        self.initial = INITIAL
        route = None
        if lanes or weights is not None:
            from . import lanes as learned

            self.name = "Lanes"
            self.recovery = learned.intervene
            self.initial = learned.INITIAL
            route = learned.DIGEST
            if weights is not None:
                route = learned.digest(weights)
                self.recovery = partial(learned.intervene, network=learned.load(weights, route))
            code.update(Path(learned.__file__).read_bytes().replace(b"\r\n", b"\n"))
        self.manifest = dict(
            format="phl.teamplay.exit.1",
            base=self.manifest,
            source=code.hexdigest(),
            traffic=traffic.DIGEST,
            lanes=route,
        )
        self.digest = sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def step(self, x, memory=handoff.ZERO):
        if memory == handoff.ZERO:
            base, state = memory, self.initial
            old = x["attack_right"], x["attack_ahead"]
        else:
            base, state = memory[: -len(self.initial)], memory[-len(self.initial) :]
            old = base[26:28]
        r = super().step(x, base)
        keys = np.array([r.controls[k] for k in CONTROLS[:5]], "f")
        busy = SHOT in r.fired or STEERING in r.fired
        keys, active, extra = self.recovery(x, state, old, keys, busy)
        out, assigned, fired = r.controls.copy(), r.assigned, r.fired
        if active:
            out.update(zip(CONTROLS[:5], map(float, keys), strict=True))
            assigned = assigned | frozenset(CONTROLS[:5])
            fired = (*fired, ESCAPE)
        return Result(out, r.memory + extra, assigned, fired)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, help="Use a local .npz from the Lanes trainer")
    parser.add_argument(
        "--format", choices=[m for m in drills.MODES if not m.startswith("1v0")], default="1v1-g"
    )
    parser.add_argument(
        "--against",
        default=str(Path(__file__).resolve().parents[2] / "examples" / "gather.brain.json"),
        help="Opponent brain path, or house",
    )
    parser.add_argument("--lanes", action="store_true", help="Use the replay-trained network for the return")
    parser.add_argument("--release", choices=("drive", "finish", "snap"), default="drive")
    parser.add_argument(
        "--starts",
        nargs="+",
        choices=tuple(f"D{i:02d}" for i in range(1, 7)),
        default=[f"D{i:02d}" for i in range(1, 7)],
    )
    args = parser.parse_args()
    if len(set(args.starts)) != len(args.starts):
        parser.error("Each start runs on both sides. Select it once.")
    cli.numerics()
    try:
        bot = Exit(release=args.release, lanes=args.lanes, weights=args.weights)
    except ValueError as e:
        parser.error(str(e))
    print(bot.name, bot.digest, bot.release)
    if bot.manifest["lanes"]:
        print("Proposal weights", bot.manifest["lanes"])
    pair = bot, cli.entry(args.against)
    series.play(pair, args.starts, 30, args.output, "B1692", traces=True, tapes=True, mode=args.format)
    series.audit(args.output, pair)


if __name__ == "__main__":
    main()
