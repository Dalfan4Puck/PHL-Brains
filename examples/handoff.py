"""Test a handoff between independently validated skaters in private practice.

The two v1 brains read the same 160 public fields and retain separate state.
The result is a research controller. It cannot enter a v1 competition.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from phl_brains.ctu import cli, series
from phl_brains.runtime import Result, compile_brain
from phl_brains.sensors import MEMORY

WRIST = frozenset(("pitch", "yaw", "roll"))
ZERO = (0.0,) * MEMORY
WRIST_RULE = 32


class Handoff:
    """The last rule of the specialist offers all three wrist axes together.

    The skater owns the movement controls. With handoff enabled, mem.7
    signals the specialist's request before the skater runs on this frame.
    No shared mutable state. A replay of public observations suffices to audit.
    """

    name = "Practice pair"

    def __init__(self, skater, specialist, *, switch=True):
        self.skater = compile_brain(skater.canonical)
        self.specialist = compile_brain(specialist.canonical)
        if not self.specialist.rules or set(dict(self.specialist.rules[-1][1])) != WRIST:
            raise ValueError("The specialist must end with a rule setting only pitch, yaw and roll.")
        self.switch = switch
        digest = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.manifest = dict(
            format="phl.handoff.practice.1",
            controller=digest,
            skater=self.skater.digest,
            specialist=self.specialist.digest,
            switch=switch,
        )
        serial = json.dumps(self.manifest, sort_keys=True, separators=(",", ":")).encode()
        self.digest = sha256(serial).hexdigest()

    def step(self, obs, memory=ZERO):
        if memory == ZERO:
            memory = ZERO + ZERO
        if len(memory) != 2 * MEMORY:
            raise ValueError("Use one skater and one specialist memory.")
        body, hand = memory[:MEMORY], memory[MEMORY:]
        proposed = self.specialist.step(obs, hand)
        active = len(self.specialist.rules) in proposed.fired
        if self.switch:
            body = body[:-1] + (float(active),)
        move = self.skater.step(obs, body)
        controls = move.controls.copy()
        assigned, fired = move.assigned, move.fired
        if active:
            for axis in WRIST:
                controls[axis] = proposed.controls[axis]
            assigned = assigned | WRIST
            fired = (*fired, WRIST_RULE + len(self.specialist.rules))
        # The specialist expects the wrist actually sent on the previous decision.
        # A different skater can retain control during the rest of the shift.
        hand = list(proposed.memory)
        hand[3], hand[4], hand[7] = (controls[k] for k in ("pitch", "yaw", "roll"))
        return Result(controls, move.memory + tuple(hand), assigned, fired)


def trace(pair, observations):
    """Where would the switch go high along the given, fixed state sequence?"""
    memory = ZERO
    for t, obs in enumerate(observations):
        action = pair.step(obs, memory)
        memory = action.memory
        yield t, any(rule > WRIST_RULE for rule in action.fired), action


def recorded(name, folder, pair, fetch=False):
    """No game required. Recorded inputs stand in for the original base command."""
    from examples.rink import readings
    from phl_brains.ctu.skater import LAG, view

    for j, leg, a in readings(name, folder, fetch=fetch):
        if leg["check"]:
            continue
        slot = 5 * ((j - 1) % 2)
        b = a["b"]
        values = (
            view(b[t], b[max(0, t - LAG)], a["f"][t, 4:10], leg["roles"], slot, row[slot], t, 900)
            for t, row in enumerate(a["commands"])
        )
        on = [t for t, active, _ in trace(pair, values) if active]
        starts = [t for i, t in enumerate(on) if not i or t > on[i - 1] + 1]
        yield dict(start=leg["start"], slot=slot, frames=len(a["commands"]), active=len(on), begins=starts)


def play(pair, args):
    from progress.practice import schedule

    if os.name != "nt":
        raise ValueError("Live practice requires Windows with Puck and CTU. Use --tape to inspect a switch.")
    cli.numerics()
    opponent = cli.entry(args.against)
    ids, seconds = schedule(args.mode)
    if not 1 <= args.starts <= 6:
        raise ValueError("Choose one to six practice starts.")
    folder = args.play.resolve()
    if folder.is_relative_to(series.install.CACHE) or folder.is_relative_to(series.ROOT):
        raise ValueError("Keep practice outside the game cache and runner.")
    setup = dict(pair=pair.manifest, opponent=opponent.digest, mode=args.mode,
                 starts=ids[:args.starts], seconds=seconds, build=args.build)
    marker = folder / "handoff.json"
    if args.resume:
        if json.loads(marker.read_bytes()) != setup:
            raise ValueError("Practice changed. Use the original arguments or a fresh output directory.")
    else:
        folder.mkdir(exist_ok=False, parents=True)
        marker.write_text(json.dumps(setup, indent=2) + "\n", encoding="ascii")
    where = folder / "run"
    series.play((pair, opponent), setup["starts"], seconds, where, args.build,
                traces=True, tapes=True, mode=args.mode, resume=args.resume and where.exists())
    series.audit(where, (pair, opponent))


def main():
    from examples import rink
    from progress.practice import MODES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skater")
    parser.add_argument("specialist")
    parser.add_argument("--keep-memory", action="store_true", help="Leave the skater's mem.7 alone.")
    runs = parser.add_mutually_exclusive_group(required=True)
    runs.add_argument("--tape", choices=(*rink.PACKS, *rink.LINES))
    runs.add_argument("--play", type=Path, help="New directory for experimental CTU practice")
    parser.add_argument("--folder", type=Path, default=rink.DEFAULT)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--against", default="examples/gather.brain.json")
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--mode", choices=MODES, default="1v1-g")
    parser.add_argument("--build", default="B1692")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    pair = Handoff(cli.entry(args.skater), cli.entry(args.specialist), switch=not args.keep_memory)
    print("Practice only. Pair", pair.digest)
    if args.tape:
        print("Switch timing on recorded motion. The puck and other players are fixed.")
        for row in recorded(args.tape, args.folder, pair, args.fetch):
            print(json.dumps(row))
    else:
        play(pair, args)


if __name__ == "__main__":
    main()
