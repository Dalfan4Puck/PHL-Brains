"""How feet.json and copy.json were learned. The drill does not need this file.

    python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
    python benchmarks/v2/train.py feet local/feet.json          the skater
    python benchmarks/v2/train.py copy local/copy.json          the copy of the house player
    python benchmarks/v2/train.py check local/feet.json         how far a skater is off on real intervals it never saw

Needs PyTorch and, for the copy, the house weights from `python -m phl_brains match verify`. README.md says how close a rebuild comes.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import drill                                                            # noqa: E402
import make_starts                                                      # noqa: E402
from examples.retrieval import model as retrieval                       # noqa: E402
from phl_brains import compile_brain                                    # noqa: E402


# ---------------------------------------------------------------- the skater

SIZE = torch.tensor([3., 6., 2.])               # speed to the right, speed ahead, turning speed
MOST = 43                                       # real intervals of 0.1 s in the longest stretch


def stretches(name, mirror):
    """The real intervals joined where one follows the other. State n,44,7, keys n,43,5 and which entries are there."""
    x, y = (v[:len(v)//2].double().numpy() for v in retrieval.samples(name))
    before, after = x[:, :3]*[3, 6, 2], x[:, :3]*[3, 6, 2] + y*[1, .5, .5]
    cut = np.flatnonzero(np.abs(after[:-1] - before[1:]).max(1) > 2e-3) + 1
    state, keys, there = [], [], []
    for a, b, k in zip(np.split(before, cut), np.split(after, cut), np.split(x, cut)):
        n, s, q, m = len(a), np.zeros((MOST + 1, 7)), np.zeros((MOST, 5)), np.zeros(MOST + 1)
        s[:n, :3], s[:n, 3:], q[:n], m[:n + 1] = a, k[:, 3:7], k[:, 7:12], 1
        s[n] = [*b[-1], k[-1, 3], 0, *k[-1, 10:12]]
        for out, v in zip((state, keys, there), (s, q, m)):
            out.append(v)
    s, q, m = (torch.tensor(np.array(v, "f4")) for v in (state, keys, there))
    if mirror:
        s, q, m = torch.cat([s, s*torch.tensor([-1., 1, -1, 1, 1, 1, 1])]), torch.cat([q, q*torch.tensor([-1., 1, 1, 1, 1])]), torch.cat([m, m])
    return s, q, m


def skate(net, start, keys, sprint):
    """Three ticks of 1/30 s per interval. sprint is the sprint in force, not the wish."""
    v, last, path, bar = start[:, :3], start[:, 4:7], [start[:, :3]], torch.full((len(start), 1), .6)
    for k in range(keys.shape[1]):
        now = torch.stack([keys[:, k, 0], keys[:, k, 1], sprint[:, k], keys[:, k, 3], keys[:, k, 4]], 1)
        for _ in range(3):
            v, last = v + net(torch.cat([v/SIZE, bar, last, now], 1))*torch.tensor([1., .5, .5])/3, now[:, 2:]
        path.append(v)
    return torch.stack(path, 1)


def places(v):
    """Heading and place from the three speeds."""
    add = lambda q: torch.cat([torch.zeros_like(q[:, :1]), torch.cumsum((q[:, 1:] + q[:, :-1])/20, 1)], 1)
    h = add(v[..., 2])
    return h, add(v[..., 0]*torch.cos(h) + v[..., 1]*torch.sin(h)), add(v[..., 1]*torch.cos(h) - v[..., 0]*torch.sin(h))


def feet(steps=8200, span=14, rate=2e-3):
    """Start from the network for 0.1 s in examples/retrieval. Tune it to 30 Hz on 1.4 s of skating at a time."""
    net = retrieval.fit()
    torch.manual_seed(2)
    s, q, m = stretches("fit", True)
    tune, began = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-4), time.time()
    for i in range(steps):
        tune.param_groups[0]["lr"] = rate*min(1, i/50 + .02)*(.02 + .98*(1 - i/steps)**1.5)
        e, at = torch.randint(len(s), (256,)), torch.randint(0, MOST - span, (256,))
        at = at[:, None] + torch.arange(span + 1)
        ok = m[e[:, None], at].all(1)
        e, at = e[ok][:, None], at[ok]
        real = s[e, at]
        ours = skate(net, real[:, 0], q[e, at[:, :-1]], real[:, 1:, 4])
        d = (ours - real[..., :3])/torch.tensor([1., 1., .5])
        (h, x, z), (rh, rx, rz) = places(ours), places(real[..., :3])
        loss = (d**2 + .1*d.abs()).mean() + 2*((x - rx)**2 + (z - rz)**2 + .05*((x - rx).abs() + (z - rz).abs())).mean() + ((h - rh)**2).mean()
        tune.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        tune.step()
        if i % 1000 == 0:
            print(i, round(float(loss.detach()), 4), f"{time.time() - began:.0f} s", flush=True)
    short = lambda a: [round(v, 5) for v in a.tolist()]
    return [[[short(r) for r in part.weight.detach()], short(part.bias.detach())] for part in net if isinstance(part, nn.Linear)]


def check(layers):
    s, q, m = stretches("check", False)

    def net(x):
        for w, b in layers[:-1]:
            x = torch.tanh(x @ torch.tensor(w).T + torch.tensor(b))
        return x @ torch.tensor(layers[-1][0]).T + torch.tensor(layers[-1][1])
    for n in (1, 5, 10):
        e, at = np.array([(e, k) for e in range(len(s)) for k in range(0, MOST - n + 1, 3) if m[e, k:k + n + 1].all()]).T
        e, at = torch.tensor(e)[:, None], torch.tensor(at)[:, None] + torch.arange(n + 1)
        real = s[e, at]
        (_, x, z), (_, rx, rz) = places(skate(net, real[:, 0], q[e, at[:, :-1]], real[:, 1:, 4])), places(real[..., :3])
        off = torch.hypot(x[:, -1] - rx[:, -1], z[:, -1] - rz[:, -1])
        print(f"after {n/10} s: {off.mean():.3f} m off, nine in ten under {off.quantile(.9):.2f} m, {len(off)} windows")


# ---------------------------------------------------------------- the copy of the house player

SEEN = """speed vr vf stamina sprinting sliding stopping hand x z attack_right attack_ahead stick.right stick.ahead stick.height stick.vr
stick.vf stick.gap wall.distance wall.right wall.ahead wall.closing puck.right puck.ahead puck.distance puck.vr puck.vf puck.height
puck.closing turn roll strafe drive pitch yaw t""".split()
FLIP = "vr x attack_right stick.right stick.vr wall.right puck.right puck.vr turn roll strafe yaw".split()


def practice():
    """638 starts of every third training game. None of them is a scored start."""
    names = [g["id"] for p in make_starts.catalog()["packs"] if p["pack"] < 13 for g in p["games"]]
    scored, rng, out = {s.past[-1].tobytes() for s in drill.starts("train")}, np.random.default_rng(777), []
    for name in names[::3]:
        g = make_starts.Game(name)
        for name, pool, hand, own, puck, _ in [*make_starts.race(g, 6, rng), *make_starts.slow(g, 10, rng)]:
            past = own/1000.
            past[:, 13:] = own[:, 13:]
            if past[-1].tobytes() not in scored:
                out.append(drill.Start(name, pool, int(hand), past, puck/1000.))
    return out, rng


class Teacher(drill.House):
    """Writes down what the house player sees and wants. If there is a pupil, the pupil plays."""

    def __init__(self):
        super().__init__()
        self.seen, self.wants, self.group, self.now, self.pupil = [], [], [], 0, None

    def begin(self, play):
        super().begin(play)
        if self.pupil:
            self.pupil.begin(play)

    def step(self, frame, t, view):
        command, wrists = super().step(frame, t, view)
        s, want = view(command[0, :8]), command[0, :8].copy()
        if 0 in wrists:
            want[5:8] = wrists[0][-1]
        self.seen.append([*(s[k] for k in SEEN[:29]), float(frame.b[0, 15]), *map(float, frame.b[0, 35:38]), *map(float, frame.extra[0, :2]), t])
        self.wants.append(want)
        self.group.append(self.now)
        return self.pupil.step(frame, t, view) if self.pupil else (command, wrists)


def imitate(seen, wants, group, width=48, rounds=25):
    torch.manual_seed(0)
    x, y, col = np.array(seen, "f4"), np.array(wants, "f4"), {k: i for i, k in enumerate(SEEN)}
    hand = x[:, col["hand"]].copy()
    for k in FLIP:
        x[:, col[k]] *= hand
    y[:, [0, 5, 7]] *= hand[:, None]
    x[:, col["hand"]], x[:, col["t"]] = 1, np.minimum(x[:, col["t"]], 10)
    mean, scale = x.mean(0), x.std(0) + 1e-3
    u = torch.tensor(np.clip((x - mean)/scale, -6, 6))
    way = torch.tensor(np.stack([np.rint(y[:, 0]) + 1, np.rint(y[:, 1]) + 1], 1)).long()
    flags, aim = torch.tensor(y[:, 2:5]), torch.tensor(np.stack([y[:, 5]/2, y[:, 6]/20, y[:, 7]/50], 1))
    rows = torch.nonzero(torch.tensor(np.array(group) % 8 != 0))[:, 0]                  # every eighth start was kept out to watch progress
    net = nn.Sequential(nn.Linear(len(SEEN), width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 12))
    tune = torch.optim.Adam(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(tune, 4e-3, total_steps=rounds*(len(rows)//256 + 1))
    f = nn.functional
    for _ in range(rounds):
        for q in rows[torch.randperm(len(rows))].split(256):
            tune.zero_grad()
            o = net(u[q] + torch.randn(len(q), len(SEEN))*.03)
            loss = (f.cross_entropy(o[:, :3], way[q, 0]) + f.cross_entropy(o[:, 3:6], way[q, 1])
                    + f.binary_cross_entropy_with_logits(o[:, 6:9], flags[q])*3
                    + (f.smooth_l1_loss(o[:, 9:], aim[q], beta=.2, reduction="none")*torch.tensor([.3, 1.5, 1.5])).sum(1).mean())
            loss.backward()
            tune.step()
            plan.step()
    short = lambda a: [round(v, 4) for v in a.tolist()]
    return dict(inputs=SEEN, flip=FLIP, mean=short(mean), scale=short(scale),
                layers=[[[short(r) for r in net[k].weight.detach()], short(net[k].bias.detach())] for k in (0, 2, 4)])


def copy(path):
    """First watch the house player under four brains. Then twice let the copy play and write down what the house player wanted there."""
    root, began = HERE.parents[1], time.time()
    brains = [compile_brain(b) for b in (json.dumps(dict(format="phl.skater.v1", name="n", rules=[])).encode(), (root / "examples/gather.brain.json").read_bytes(),
                                         (root / "examples/glide.brain.json").read_bytes(), (HERE / "probes/chaser.brain.json").read_bytes())]
    starts, rng = practice()
    teacher = Teacher()
    drill.base = lambda name: teacher
    first = 0
    for turn, (count, under) in enumerate(((len(starts), (0, 0, 0, 1, 1, 2, 3)), (162, (0, 0, 0, 0, 1, 2)), (144, (0, 0, 0, 0, 1, 2)))):
        order = (np.random.default_rng(turn) if turn else rng).permutation(len(starts))
        with torch.inference_mode():
            for i, k in enumerate(order[:count]):
                teacher.now = first + i
                drill.run(starts[k], brains[under[i % len(under)]])
        first += count
        path.write_text(json.dumps(imitate(teacher.seen, teacher.wants, teacher.group), separators=(",", ":")), encoding="utf-8")
        teacher.pupil = drill.Copy(path)
        print(f"round {turn}: {first} starts, {len(teacher.seen)} ticks, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    what, where = sys.argv[1], Path(sys.argv[2])
    if what == "feet":
        where.write_text(json.dumps(feet(), separators=(",", ":")) + "\n", encoding="utf-8")
    if what == "copy":
        copy(where)
    else:
        check(json.loads(where.read_text(encoding="utf-8")))
