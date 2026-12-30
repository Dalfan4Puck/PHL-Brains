"""The nasty starts in the fast rink: does a brain get out of them?

    python -m research.weak_spots.drill brain.npz                       # against itself. About a minute on one processor
    python -m research.weak_spots.drill brain.npz --against older.npz

    from research.weak_spots import drill
    drill.play(brain, other, copies=4)                                  # {question: {line-up: [yes, asked]}}, as in results.json

The side that is asked is played by the brain, the other side by the opponent. Every start is played `copies` times, because the rink has
noise and the brain has dice. The questions are those of starts.py. An answer from the rink is worth as much as the rink is like the game.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from research.brain import exam, see
from research.weak_spots import starts

SIDES = [0, 1, 2, 3], [5, 6, 7, 8]


@torch.no_grad()
def film(brain, other, book, copies=4, seconds=4.2, device="cpu", seed=0, make=None):
    """Play every start `copies` times. Returns puck, body, flag with the time first: T, R, ..."""
    if make is None:
        from research.brain.rink import Rink as make
    n = len(book["side"]) * copies
    again = lambda k: np.concatenate([book[k]] * copies)
    rink = make(n, device=device, seed=seed)
    rink.reset(torch.ones(n, dtype=torch.bool, device=device), {k: torch.as_tensor(again(k), device=device) for k in starts.FIELDS})
    side, dice = torch.as_tensor(again("side"), device=device).long(), torch.Generator(device).manual_seed(seed)
    rows, out = torch.arange(n, device=device), []
    players = (brain, side), (other, 1 - side)
    memory = [p.start(n, device) for p, _ in players]
    keep = lambda: out.append([a.float().cpu().numpy().copy() for a in (rink.puck, rink.body, rink.flag)])
    keep()
    for t in range(round(seconds * 30)):
        obs = see.look(rink.puck, rink.body, rink.flag, rink.hand, rink.roles, rink.body3, rink.flag3, 10 + t / 30, 20 - t / 30)
        roles, orders = torch.stack([rink.roles[:, s] for s in SIDES], 1).long(), torch.zeros(n, 2, 4, 8, device=device)
        for k, (player, at) in enumerate(players):
            c, _, _, _, memory[k] = player.act(obs[rows, at], roles[rows, at], memory[k], generator=dice)
            orders[rows, at] = c
        rink.step(orders)
        keep()
    return [np.stack(a) for a in zip(*out)]


def play(brain, other, book=None, copies=4, **more):
    book = book or starts.load()
    puck, body, flag = film(brain, other, book, copies, **more)
    out, n = defaultdict(lambda: defaultdict(lambda: [0, 0])), len(book["side"])
    for r in range(puck.shape[1]):
        j = r % n
        s = exam.Shift(str(book["lineup"][j]), "", 0, puck[:, r], body[:, r], flag[:, r], book["roles"][j], 0)
        yes = starts.answer(str(book["question"][j]), s, int(book["side"][j]), 0, int(book["slot"][j]))
        if yes is not None:
            cell = out[str(book["question"][j])][str(book["lineup"][j])]
            cell[0], cell[1] = cell[0] + int(yes), cell[1] + 1
    return json.loads(json.dumps(out))


def main():
    from research.brain import net
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("brain")
    p.add_argument("--against")
    p.add_argument("--copies", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    brain = net.load(a.brain, a.device)
    told = play(brain, net.load(a.against, a.device) if a.against else brain, copies=a.copies, device=a.device)
    starts.show({"in the rink": told})
    if a.out:
        a.out.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
