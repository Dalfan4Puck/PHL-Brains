"""Two small networks that play a man in the tries of imagine.py: one is the house player, one is Link. They are learned from recorded shifts.

    python -m research.brain.minds FOLDER ... --out research/brain/minds.npz         learn them from shifts of level.py (about ten minutes on one processor)

A try is only as good as the men in it. In the first planner everybody kept his last keys, so nobody came for the puck. Here everybody near the puck decides
anew every 1/30 s, in the compiled code, for a microsecond each. A man feels 86 numbers of the moment (feel() in imagine.cpp): himself, the puck, the net,
the boards, two mates, two rivals, and who has had the puck for how long. Two layers of 96 cells say his keys, the roll and how far his aim goes on.
"""
from argparse import ArgumentParser
from pathlib import Path
import ctypes
import time

import numpy as np
import torch

from .imagine import SKATERS, Loose, place
from .rink import Rink

FEEL, MIND, SAYS = 86, 96, 12
FILE = Path(__file__).with_name("minds.npz")
NEAR = 12.                                      # metres from the puck. Who is farther away is not in the tries


def rows_of(s):
    """The states of a shift of level.py as rows of a rink, as far as feel() reads them."""
    T, t = len(s["puck"]), lambda a: torch.as_tensor(np.array(a, "f4"))
    r = Rink(T, "cpu")
    here, flag = t(s["roles"] != 0), t(s["flag"])
    r.row.zero_()
    now = torch.cat((t(s["body"]), flag[..., 3:4]), -1) * here[None, :, None]
    r.s["now"][:], r.s["here"][:], r.s["who"][:], r.s["hand"][:] = now, here, t(s["roles"]), t(s["hand"])
    r.s["film"][:, 2] = torch.cat((now[:1], now[:-1]))
    r.s["keys"][:] = torch.stack([flag[..., i] for i in (4, 5, 0, 1, 2, 6)], 1)
    r.s["aim"][:], r.s["x"][:], r.s["v"][:] = t(s["aim"]), t(s["puck"][:, :3]), t(s["puck"][:, 3:])
    r.s["touch"][1:] = t(s["hit"])
    # where his stick is held: point() reads the axes of his body and its height. A recording of 13 numbers has no lean, so he stands upright
    f = r.s["frame"]
    f[..., 0, 0], f[..., 0, 2], f[..., 1, 1], f[..., 2, 0], f[..., 2, 2] = now[..., 5], -now[..., 4], 1., now[..., 4], now[..., 5]
    r.s["place"][:, 0], r.s["place"][:, 1] = now[..., 0], now[..., 1]
    r.s["height"][:] = r._rest(flag[..., 1] > 0)
    return r


def felt(s, engine):
    """T, 8, 86: what every skater feels in every state, and T, 24: Held."""
    r = rows_of(s)
    out = np.zeros((len(r.row), 8 * FEEL + 24), "f4")
    f = engine.lib.trace
    f.restype = None
    f(ctypes.c_void_p(r.row.data_ptr()), out.ctypes.data_as(ctypes.c_void_p), 0, len(out))
    return out[:, :8 * FEEL].reshape(-1, 8, FEEL), out[:, 8 * FEEL:]


def lessons(folders, player, share=1., seed=0, say=print):
    """What this player (a number of level.BOX) felt and did in these shifts: X n, 86. Y n, 8 as the network says it. shift n. weight n."""
    from .fast import engine
    from .level import load
    eng, rng, out, number = engine(Rink(1, "cpu"), Path(__file__).with_name("imagine.cpp")), np.random.default_rng(seed), [], 0
    for folder in folders:
        for facts, s in load(folder):
            number += 1
            T = len(s["who"])
            x, _ = felt(s, eng)
            u, hand = s["commands"][:, SKATERS], np.where(s["hand"][SKATERS] < 0, -1., 1.)
            far = np.hypot(*(s["body"][:T, SKATERS, :2] - s["puck"][:T, None, [0, 2]]).transpose(2, 0, 1))
            pick = (s["who"][:, SKATERS] == player) & (s["roles"][SKATERS] != 0) & (far < NEAR) & (rng.random(far.shape) < share)
            t, k = np.nonzero(pick)
            c, aim = u[t, k], s["aim"][t, np.array(SKATERS)[k]]
            y = np.stack((c[:, 0] * hand[k], c[:, 1], c[:, 2], c[:, 3], c[:, 4], c[:, 5] * hand[k] / 4, (c[:, 6] - aim[:, 0]) / 10, (c[:, 7] - aim[:, 1]) * hand[k] / 10), 1)
            out.append((x[t, k], y.astype("f4"), np.full(len(t), number), 1 / (1 + far[t, k] / 4)))
        say(f"{folder}: {number} shifts, {sum(len(o[0]) for o in out)} decisions", flush=True)
    return [np.concatenate(v) for v in zip(*out)]


class Mind(torch.nn.Module):
    def __init__(self):
        super().__init__()
        L = torch.nn.Linear
        self.one, self.two, self.out, self.skip = L(FEEL, MIND), L(MIND, MIND), L(MIND, SAYS), L(FEEL, SAYS, bias=False)
        torch.nn.init.zeros_(self.skip.weight)
        self.register_buffer("mean", torch.zeros(FEEL))
        self.register_buffer("scale", torch.ones(FEEL))

    def forward(self, x):
        x = (x - self.mean) * self.scale
        return self.out(torch.relu(self.two(torch.relu(self.one(x))))) + self.skip(x)

    def row(self):
        """The weights as imagine.cpp reads them, for numbers that are not scaled before."""
        with torch.no_grad():
            w1, skip = self.one.weight * self.scale, self.skip.weight * self.scale
            b1, b3 = self.one.bias - w1 @ self.mean, self.out.bias - skip @ self.mean
            return torch.cat([w1.T.flatten(), b1, self.two.weight.T.flatten(), self.two.bias, self.out.weight.flatten(), b3, skip.flatten()]).numpy().astype("f4")


def loss(y, want, weight):
    ce = torch.nn.functional.cross_entropy
    side, way = ce(y[:, :3], want[:, 0].long() + 1, reduction="none"), ce(y[:, 3:6], want[:, 1].long() + 1, reduction="none")
    keys = torch.nn.functional.binary_cross_entropy_with_logits(y[:, 6:9], want[:, 2:5], reduction="none").sum(1)
    huber = lambda a, b, d: torch.nn.functional.huber_loss(a, b, reduction="none", delta=d)
    stick = huber(y[:, 9], want[:, 5], .5) + 2 * huber(y[:, 10], want[:, 6].clamp(-6, 6), .3) + 2 * huber(y[:, 11], want[:, 7].clamp(-6, 6), .3)
    return ((side + way + keys + 2 * stick) * weight).sum() / weight.sum()


def said(y, want):
    """How often he has the same key, and how far his aim is away, in the middle and for 9 of 10."""
    same = [(y[:, :3].argmax(1) - 1 == want[:, 0]).float().mean(), (y[:, 3:6].argmax(1) - 1 == want[:, 1]).float().mean(), *((y[:, 6 + k] > 0).float() == want[:, 2 + k]).float().mean(0, keepdim=True)] if False else \
        [float((y[:, :3].argmax(1) - 1 == want[:, 0]).float().mean()), float((y[:, 3:6].argmax(1) - 1 == want[:, 1]).float().mean()), *[float(((y[:, 6 + k] > 0).float() == want[:, 2 + k]).float().mean()) for k in range(3)]]
    off = 10 * (y[:, 10:12] - want[:, 6:8]).abs()
    return " ".join(f"{100 * v:.0f}" for v in same) + f" of 100 for side, way, sprint, slide, stop. Aim off by {off[:, 0].median():.1f} and {off[:, 1].median():.1f} degrees, 9 of 10 under {off[:, 0].quantile(.9):.1f} and {off[:, 1].quantile(.9):.1f}"


def learn(x, y, shift, weight, minutes=4., seed=0, say=print):
    torch.manual_seed(seed)
    test = shift % 10 == 0
    X, Y, W = (torch.as_tensor(a) for a in (x, y, weight.astype("f4")))
    train, test = torch.as_tensor(np.flatnonzero(~test)), torch.as_tensor(np.flatnonzero(test))[:60000]
    net = Mind()
    net.mean[:], net.scale[:] = X[train[:200000]].mean(0), 1 / X[train[:200000]].std(0).clamp(min=.05)
    opt, begin, step, B = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3), time.monotonic(), 0, 1024
    while (part := (time.monotonic() - begin) / 60 / minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, step / 300) * .5 * (1 + np.cos(np.pi * part)) + 1e-5
        i = train[torch.randint(len(train), (B,))]
        opt.zero_grad()
        L = loss(net(X[i]), Y[i], W[i])
        L.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        step += 1
    with torch.no_grad():
        v = net(X[test])
        say(f"{len(train)} lessons, {step} steps. On {len(test)} decisions of other shifts: loss {float(loss(v, Y[test], W[test])):.3f} (at the lessons {float(L):.3f}), the same key in {said(v, Y[test])}", flush=True)
    return net


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folders", nargs="+")
    p.add_argument("--out", type=Path, default=FILE)
    p.add_argument("--minutes", type=float, default=4.)
    p.add_argument("--house", type=float, default=.35, help="share of the house player's decisions")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = {}
    for name, player, share in (("link", 1, 1.), ("house", 0, a.house)):
        data = lessons(a.folders, player, share)
        net = learn(*data, a.minutes)
        out[name] = net.row()
        np.savez(a.out, **out)
        torch.save(net.state_dict(), a.out.with_suffix(f".{name}.pt"))


if __name__ == "__main__":
    main()
