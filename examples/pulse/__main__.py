"""Run Pulse on a fixed practice tape or in your own CTU sandbox."""

import argparse
import json
from pathlib import Path
from examples import handoff, rink
from examples.release.skater import SHOT, CARRY
from phl_brains.ctu import cli
from . import ROOT
from .player import Pulse, PLANS, window, aperture


def recorded(player, name, folder, fetch):
    """Locate possible releases on fixed observations from the D01–04 split."""
    from phl_brains.ctu.skater import LAG, view

    for j, leg, a in rink.readings(name, folder, fetch=fetch):
        if leg["check"]:
            continue
        slot = 5 * ((j - 1) % 2)
        b = a["b"]
        state = handoff.ZERO
        raw, offers, handles, releases = [], [], 0, []
        for t, row in enumerate(a["commands"]):
            x = view(b[t], b[max(0, t - LAG)], a["f"][t, 4:10], leg["roles"], slot, row[slot], t, 900)
            if window(x, player.style):
                raw.append(t)
                if aperture(x) >= 5:
                    offers.append(t)
            action = player.step(x, state)
            state = action.memory
            handles += int(CARRY in action.fired)
            if SHOT in action.fired and state[31] == 2:
                releases.append(t)
        yield dict(
            shift=j,
            start=leg["start"],
            side=leg["candidate"],
            decisions=len(a["commands"]),
            carry_decisions=handles,
            raw_pose_frames=raw,
            pose_frames=offers,
            swing_starts=releases,
        )


def main():
    from progress.practice import MODES

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skater", default=str(ROOT.parent / "cradle.brain.json"))
    p.add_argument("--model", choices=tuple(PLANS), default="quick")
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
    player = Pulse(cli.entry(args.skater), args.model)
    print("Practice only.", player.digest)
    if args.tape:
        print("Fixed recording. A swing start is a decision. Play a fresh match to measure its outcome.")
        for item in recorded(player, args.tape, args.folder, args.fetch):
            print(json.dumps(item))
    else:
        handoff.play(player, args)


if __name__ == "__main__":
    main()
