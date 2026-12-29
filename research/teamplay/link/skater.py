"""Reserve a possession for a team play or a solo rush, using only observations."""

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from examples import handoff
from examples.flow.player import SHOT
from phl_brains import CONTROLS, FIELDS
from phl_brains.runtime import Result
from research.teamplay.exit import ESCAPE, Exit

from . import options


def choose(x, w, state):
    hold, solo, loose = state
    r = x["stick.gap"]
    if x["mate1.distance"] > 110.0:
        return 0.0, 1.0, 0.0
    if x["fallen"] > 0.5 or r > 2.8 or x["puck.height"] > 0.9:
        return 0.0, 0.0, 0.0
    if x["close_control"] > 0.5 or r < 1.1:
        loose = 0.0
    else:
        loose += 1.0
    if loose >= 6:
        return 0.0, 0.0, 0.0
    if hold > 0:
        return hold - 1.0, solo, loose
    if r >= 1.5:
        return 0.0, 0.0, loose
    p = options.prob(w, np.array([[x[k] for k in FIELDS[:152]]], "f"))[0]
    touch, retain, pas, shot, loss, rival, mate, keep, quick_pass, quick_shot, target = p[:11]
    channel = max(pas, 0.5 * pas + max(p[11:]))
    finish = 0.6 * shot + 0.7 * quick_shot + 0.7 * target
    # Preserve entire wrist trajectories including sub-ticks during a team play.
    team = channel * 1.85 + quick_pass + 0.22 * loss + 0.29 * mate
    separate = 0.014 + 0.032 * retain + 0.06 * keep + 0.93 * finish
    if touch < 0.50 and not x["close_control"]:
        return 0.0, 0.0, loose
    if team >= separate:
        return 20.0, 0.0, loose
    return 12.0, 1.0, loose


class Link:
    name = "Link"

    def __init__(self, release="drive", weights=None):
        self.single = Exit(release=release, lanes=True)
        self.w = options.load(weights)

        def digest(s):
            return hashlib.sha256(Path(s).read_bytes().replace(b"\r\n", b"\n")).hexdigest()

        self.manifest = dict(
            format="phl.link.practice.1",
            base=self.single.manifest,
            policy=digest(__file__),
            options=digest(options.__file__),
            weights=options.DIGEST
            if weights is None
            else hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
        )
        self.digest = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def step(self, x, memory=handoff.ZERO):
        initial = memory == handoff.ZERO
        body, state = (memory, (0.0, 0.0, 0.0)) if initial else (memory[:-3], memory[-3:])
        nextstate = choose(x, self.w, state)
        solo = nextstate[1] > 0.5
        r = self.single.step(x, body)
        if solo or ESCAPE in r.fired or (state[1] > 0.5 and SHOT in r.fired and body[31] > 0):
            if SHOT in r.fired:
                nextstate = (max(nextstate[0], 2.0), 1.0, nextstate[2])
            return Result(r.controls, r.memory + nextstate, r.assigned, r.fired)
        out = {k: x["base." + k] for k in CONTROLS}
        # Re-anchor the motion generator to actual wrist aim before the next choice.
        mem = list(r.memory)
        mem[8:26] = [0.0] * 18
        mem[29:34] = [out["pitch"], out["yaw"], 0.0, 0.0, out["roll"]]
        mem[34 : -len(self.single.initial)] = [0.0] * (len(mem) - 34 - len(self.single.initial))
        return Result(out, tuple(mem) + nextstate, frozenset(), ())


class Feet(Exit):
    """Expose the Lanes skating controls and leave every Outlet wrist command intact."""

    name = "Feet"

    def __init__(self, release):
        super().__init__(release, lanes=True)
        self.name = "Feet"
        self.manifest = dict(
            format="phl.link.feet.1",
            base=self.manifest,
            policy=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        )
        self.digest = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()

    def step(self, x, memory=handoff.ZERO):
        r = super().step(x, memory)
        out = r.controls.copy()
        for k in CONTROLS[5:]:
            out[k] = x["base." + k]
        return Result(out, r.memory, r.assigned.difference(handoff.WRIST), r.fired)


def player(kind, release="drive", weights=None):
    if kind == "Link":
        return Link(release, weights)
    if weights is not None:
        raise ValueError("Only Link uses the option network")
    if kind == "Feet":
        return Feet(release)
    if kind == "Lanes":
        return Exit(release, lanes=True)
    raise ValueError("Unknown forward")


def main():
    from phl_brains.ctu import cli, openings, series

    from . import ordinary

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--player", choices=("Link", "Feet", "Lanes"), default="Link")
    parser.add_argument("--against", default="house")
    parser.add_argument("--format", choices=("1v1-g", "2v2-g", "5v5"), default="5v5")
    parser.add_argument("--release", choices=("drive", "snap", "finish"), default="drive")
    parser.add_argument("--weights", type=Path, help="Local .npz from the Link trainer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--starts", nargs="+", choices=openings.DEV, default=list(openings.DEV))
    mode.add_argument(
        "--ordinary", type=Path, metavar="REPLAYS", help="Use the ten starts from replay pack 11"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cli.numerics()
    pair = (player(args.player, args.release, args.weights), cli.entry(args.against))
    if args.ordinary is not None:
        ordinary.run(pair, args.output, args.ordinary, args.format, resume=args.resume)
    else:
        series.play(
            pair,
            args.starts,
            30,
            args.output,
            "B1692",
            traces=True,
            tapes=True,
            resume=args.resume,
            mode=args.format,
        )
        series.audit(args.output, pair)


if __name__ == "__main__":
    main()
