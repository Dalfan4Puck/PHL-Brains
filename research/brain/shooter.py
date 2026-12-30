"""A small part beside the brain that decides when to shoot and how the stick goes. Everything else stays the brain's.

    python -m research.brain.shooter local/night-2-brain.npz local/night-2-shoots.npz    # one file with both. player.py plays it like every other brain

Why: our brain brings the puck to the net and never shoots. In 56 shifts of the real game it shot 0 times. When the house player finished from the same
places it was 21 (duet.py). It plays its likeliest angle, and beginning a shot is never the likeliest thing in one single moment. So the begin has a chance and a die
of its own here, and what follows is one whole swing.

It reads only what the brain reads, the 152 numbers of a skater, without his own stick. It never asks the house player anything while it plays.
    which   how good each of 128 shots would be from here. The shots are real ones out of the house player's search, and his own launch model
            (phl_brains/ctu/roster/team) was the teacher, asked in 22,689 moments of games of people, G001 to G112 without the check games
    begin   the chance that he begins a shot now, learned from his comments on the same games (581 begins). Divided by four, because he thinks
            about a shot only in every fourth decision
Then the stick follows the best of the 128 for twelve decisions, 0.4 s, mirrored for a left hand, and nothing new begins in the 19 decisions after a begin.
His feet stay the brain's in every moment.

    HOW GOOD IT IS (check games G085 to G089, never used to learn): 55% of the begins that it draws lie within half a second of a true one of the same
    skater, blind luck gives 12%. The swing that it picks has 36% of the score that the house player's own search finds.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import zlib

import numpy as np
import torch
from torch import nn

FILE = Path(__file__).with_name("shooter.npz")
SWING, WAIT, REACH = 12, 19, 1.5          # decisions of a swing, decisions from one begin to the next, metres from the puck to the blade


class Shooter(nn.Module):
    def __init__(self, swings=128, wide=256, narrow=64):
        from . import net
        super().__init__()
        self.config = dict(swings=swings, wide=wide, narrow=narrow)
        self.which = nn.Sequential(nn.Linear(152, wide), nn.GELU(), nn.Linear(wide, wide), nn.GELU(), nn.Linear(wide, swings))
        self.begin = nn.Sequential(nn.Linear(152 + 4, narrow), nn.GELU(), nn.Linear(narrow, 3))        # nothing, a pass, a shot
        self.register_buffer("book", torch.zeros(swings, SWING, 3))        # roll, pitch and yaw of a right-handed skater
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("far", torch.tensor((*net._ME, *net._ONE * 9), dtype=torch.float32), persistent=False)
        self.requires_grad_(False)

    def score(self, obs):
        """N, 152 -> N, 128. How good every shot of the book would be from here, all skaters seen as right-handed ones."""
        from . import net
        other = net.mirror(obs, torch.zeros(len(obs), 8))[0]
        return self.which((torch.where(obs[:, 10:11] < 0, other, obs) / self.far).clamp(-4, 4)) * self.scale

    def forward(self, obs):
        """N, 152 -> the chance that he begins a shot in this decision, and the scores."""
        score, eyes = self.score(obs), (obs / self.far).clamp(-4, 4)
        eyes[:, 24:29] = 0                                                 # not his own stick
        best = torch.cat((3 * score.topk(3, 1).values.clamp(0, 1.2), torch.log(score.max(1, keepdim=True).values.clamp(min=.003))), 1)
        return self.begin(torch.cat((eyes, best), 1)).softmax(-1)[:, 2] / 4, score


class Hands:
    """The shooter at work for the four skaters of one side in one shift."""

    def __init__(self, shooter, seed=0):
        self.shooter, self.seed, self.coin, self.n = shooter, seed, None, 0
        self.beat, self.pick, self.wait = np.zeros((3, 4), int)            # where he is in his swing (0: in none), which swing, how long he waits
        self.began = []                                                    # what it did, for the tables of shoots.py

    def step(self, obs, roles, out):
        """obs 4, 152 and the brain's orders 4, 8. Changes the orders of the stick where a swing goes on. True when it did."""
        if self.coin is None:                                              # every shift has its own coin, and the same start throws the same one again
            self.coin = torch.Generator().manual_seed(self.seed + zlib.crc32((np.round(obs.numpy(), 1) + 0.).tobytes()))
        self.beat = np.where((self.beat > 0) & (self.beat < SWING), self.beat + 1, 0)
        self.wait = np.maximum(self.wait - 1, 0)
        ask = [i for i in range(4) if roles[i] > 0 and obs[i, 29] < REACH and obs[i, 9] == 0 and not self.beat[i] and not self.wait[i]]
        if ask:
            (chance, score), luck = self.shooter(obs[ask]), torch.rand(4, generator=self.coin)
            for k, i in enumerate(ask):
                if luck[i] < chance[k]:
                    self.beat[i], self.pick[i], self.wait[i] = 1, int(score[k].argmax()), WAIT
                    self.began.append(dict(t=self.n, who=i, chance=round(float(chance[k]), 4), score=round(float(score[k].max()), 3), swing=int(self.pick[i]), gap=[]))
        for b in self.began[-4:]:                                          # how far the puck is from his blade from the begin on
            if len(b["gap"]) <= WAIT:
                b["gap"].append(round(float(obs[b["who"], 29]), 2))
        for i in np.flatnonzero(self.beat):
            roll, pitch, yaw = self.shooter.book[self.pick[i], self.beat[i] - 1].tolist()
            side = -1 if obs[i, 10] < 0 else 1
            out[i, 5:8] = roll * side, pitch, yaw * side
        self.n += 1
        return bool(self.beat.any())


def save(shooter, path=FILE, **notes):
    """Half as many digits as he learned with. It changes one pick in a few hundred."""
    numbers = {k: v.numpy().astype("f2") for k, v in shooter.state_dict().items()}
    np.savez_compressed(path, settings=np.array(json.dumps(dict(format="phl.brain.shooter.v1", config=shooter.config, notes=notes))), **numbers)


def load(path=FILE):
    with np.load(path, allow_pickle=False) as z:
        told = json.loads(str(z["settings"]))
        if told["format"] != "phl.brain.shooter.v1":
            raise ValueError("Not a shooter")
        shooter = Shooter(**told["config"])
        shooter.load_state_dict({k: torch.from_numpy(z[k].astype("f4")) for k in z.files if k != "settings"})
    return shooter.eval()


def join(brain, out, shooter=FILE):
    """A brain that shoots: one file with the brain, not one of its numbers changed, and the shooter. Returns the SHA-256 of the file."""
    from . import net
    b = net.load(brain)
    b.shooter = load(shooter)
    return net.save(b, out, **{**b.notes, "shooter": Path(shooter).name})


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(f"{args.out} SHA-256 {join(args.brain, args.out)}")


if __name__ == "__main__":
    main()
