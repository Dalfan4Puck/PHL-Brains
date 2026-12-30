"""Does he bring the puck up the ice, or does he skate in circles? Needs numpy and the training packs 1 to 4.

    python -m examples.craft.shifts all --fetch
    python -m research.approach.trips

Half a minute. Bots: the recorded 1v1 shifts of research/entries, D01 to D04 from both sides. People: every second game
of packs 1 to 4. A carry goes on while the puck is away from the stick for less than half a second. We count those of a
second or more. The numbers go to trips.json.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.approach.practice import holder
from research.approach.run import HZ, LINE, NET, SKATERS, from_tape
from research.replays import games, load

SHIFTS = "none-touch", "short-touch", "inside-touch"
ZONES = (0, LINE), (LINE, 45), (45, 99)     # metres to the net
BRIDGE = 15                                 # decisions


def carries(puck, body, me, own):
    """The carries of one skater. Each row: metres to the net, speed toward it, and how far off his nose it is."""
    touch = np.flatnonzero(own == me)
    if not len(touch):
        return []
    to = np.stack([-body[:, me, 0], (1 if me < 5 else -1) * NET - body[:, me, 1]], 1)
    far, nose = np.linalg.norm(to, axis=1), body[:, me, 4:6]
    speed = (body[:, me, 2:4] * to).sum(1) / far
    off = np.degrees(np.arctan2(abs(to[:, 0] * nose[:, 1] - to[:, 1] * nose[:, 0]), (to * nose).sum(1)))
    rows = np.stack([far, speed, off], 1)
    return [rows[part[0]:part[-1] + 1] for part in np.split(touch, np.flatnonzero(np.diff(touch) > BRIDGE) + 1)]


def summary(found):
    rows, long = np.concatenate(found), [r[:, 0] for r in found if len(r) > HZ]
    outside = [far for far in long if far[0] > LINE]
    zones = {}
    for low, high in ZONES:
        z = rows[(rows[:, 0] >= low) & (rows[:, 0] < high)]
        zones[f"{low} to {high} m"] = {"seconds": round(len(z) / HZ, 1), "m/s closer to the net": round(float(z[:, 1].mean()), 1),
                                       "degrees off the nose": round(float(z[:, 2].mean()))}
    return {"seconds with the puck": round(len(rows) / HZ, 1), "carries that start outside": len(outside),
            "of them come inside": int(sum(far.min() < LINE for far in outside)), "zones": zones}


def bots(name, folder):
    from examples.craft.shifts import readings
    for j, leg, tape in readings(name, folder):
        roles = np.array(leg["roles"])
        shift = from_tape(tape, roles)
        puck, body = shift.puck.astype(float), shift.body.astype(float)
        yield from carries(puck, body, 0 if j % 2 else 5, holder(puck, body, roles > 0))


def people():
    for name in games("train")[:40:2]:
        game = load(name)
        for part in game.stretches():
            puck, body = game.puck[part].astype(float), game.body[part].astype(float)
            own = holder(puck, body)
            for me in np.flatnonzero(SKATERS):
                yield from carries(puck, body, me, own)


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--folder", type=Path, default=Path("local/entries"))
    args = ask.parse_args()
    out = {name: summary(list(bots(name, args.folder))) for name in SHIFTS}
    out["people"] = summary(list(people()))
    Path(__file__).with_name("trips.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, r in out.items():
        print(name, json.dumps(r))


if __name__ == "__main__":
    main()
