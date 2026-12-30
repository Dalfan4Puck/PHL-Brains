"""The brain in the game: one object for a whole line, through the hook in research/teamplay.

    from research.brain.player import factory
    from research.teamplay.play import play
    play("local/first", factory("local/brain-1/brain.npz"), mode="2v1-g", starts=("D01",), seconds=30)

Without a file it is a brain that has learned nothing, for a test of the wires. The same seed gives the same shift.
PyTorch on the processor, one thread. python -m research.brain.player brain.npz measures the time of a decision.
"""

import argparse
import time

import numpy as np
import torch

from . import net
from .shooter import Hands


class Player:
    def __init__(self, path=None, *, seed=0, style=None, heat=(1., .5, .5, .5), hide=False, fine=True, stay=1, numb=False):
        """style: whose way to play, a number of net.WHO, plus 64 * luck (net.LUCK). Nothing means the one stored in the file.
        heat: how freely it picks feet, yaw, pitch and roll. 1 as learned, 0 always the likeliest.
        hide: it does not look at its last order. fine: stick angles between the steps. stay: it throws new dice only every so many
        decisions. The choice of a moment is as free as before, but it does not change its mind thirty times a second (CLAUDE-BREAKER).
        numb: on the way to the puck it does not feel its own stick, so it cannot just keep the pose that it has. Best for a brain that has learned
        with --numb. It feels the stick while it has the puck and for 0.4 s after that, "always" hides it then too."""
        if isinstance(path, net.Brain):
            self.brain = path
        elif path is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                self.brain = net.Brain().eval()
        else:
            self.brain = net.load(path)
        self.seed, self.style, self.heat, self.hide, self.fine, self.stay, self.numb = seed, style, heat, hide, fine, stay, numb
        self.shifts = 0
        self.reset()

    def reset(self):
        """A new shift: nothing remembered, the dice from the start."""
        self.memory, self.n = self.brain.start(1), 0
        self.dice = torch.Generator().manual_seed(self.seed + 1000 * self.shifts)
        self.hands = Hands(self.brain.shooter, self.seed + 1000 * self.shifts) if self.brain.shooter is not None else None
        self.shifts += 1

    def step(self, obs, roles):
        """obs 4, 152 and roles 4 of one side. Returns the eight controls of each skater, 4, 8."""
        if self.stay > 1:
            self.dice.manual_seed(self.seed + 1000 * self.shifts + 7919 * (self.n // self.stay))
        self.n += 1
        with torch.inference_mode():
            seen = torch.from_numpy(np.asarray(obs, "f4"))[None]
            who = torch.from_numpy(np.asarray(roles, "i8"))[None]
            c, _, _, value, self.memory = self.brain.act(seen, who, self.memory, self.style, self.heat, self.dice, hide=self.hide, fine=self.fine, numb=self.numb)
            out = c[0].numpy()
            out[~np.isfinite(out)] = 0
            if self.hands and self.hands.step(seen[0], roles, out):      # his stick goes the way of a shot, and he remembers what it really did
                last = slice(self.brain.cells, self.brain.cells + 4)
                self.memory[0, who[0] > 0, last] = (net.encode(torch.from_numpy(out)) + 1).to(self.memory)[who[0] > 0]
        self.good = value[0].numpy()                   # how good the moment is, for films
        return np.where(np.asarray(roles)[:, None] > 0, out, 0).astype("f4")


def factory(path=None, hands=None, **options):
    """For play(): a fresh object for each shift. The file is read once. hands: "read" gives the man of ours at the puck to CODEX's planner, see planner.py."""
    if hands:
        from . import planner
        return planner.factory(path, **options)
    brain = Player(path).brain
    return lambda: Player(brain, **options)


def main():
    p = argparse.ArgumentParser(description="How long does one decision take?")
    p.add_argument("path", nargs="?", help="brain.npz. Without it a brain that has learned nothing")
    p.add_argument("--smoke", action="store_true", help="the same without a file")
    torch.set_num_threads(1)
    line = Player(p.parse_args().path)
    rng, spent = np.random.default_rng(0), []
    for k in range(200):
        obs = rng.normal(size=(4, 152)).astype("f4")
        begin = time.perf_counter()
        line.step(obs, np.ones(4, "i4"))
        spent.append(1000 * (time.perf_counter() - begin))
    print(f"{sum(p.numel() for p in line.brain.parameters()):,} weights, one decision for four skaters: "
          f"{np.median(spent):.1f} ms in the middle, {np.quantile(spent, .95):.1f} ms in the slowest twentieth")


if __name__ == "__main__":
    main()
