"""Teach the hands from what happens, not from what a teacher would do. NumPy, SciPy and PyTorch, no graphics card, no game.

    python -m phl_brains data --pack 1 2 3 4 5 6 7 8
    python -m research.pocket_two.learn --start research/pocket_wrist/weights.json --out local/pocket-two/one.json
    python -m research.pocket_two.learn --start local/pocket-two/one.json --feet none --out local/pocket-two/none.json
    python -m research.pocket_two.learn --start local/pocket-two/one.json --feet inside --stick .7 --out local/pocket-two/inside.json

One round is 600 steps, 8 to 10 minutes on one processor. He skates in the world of foresee.py, 320 rinks at once. The contact model
says where the puck goes, and it is a smooth function of the arm. So we can ask how each weight of the small network changes his
control over the next 20 decisions, and change it a little. A second small network, only used here, guesses what comes after that.
Meanwhile the first ten outputs must stay what they were for a loose puck. The fifth contact net and G089 are never used, they are
for checks.
"""
from argparse import ArgumentParser
from pathlib import Path
import inspect
import json
import time

import numpy as np
import torch

from examples.craft import contact, hands, weights
from research.approach import make_feet
from research.pocket_two import foresee, make_pocket_two
from research.pocket_two.foresee import MOVED, Rinks
from research.pocket_wrist import make_pocket, rink, train

FOLDER = Path("local/pocket-two")
F = torch.float32
LIMIT = torch.tensor([1., 11.5, 17.])
BLADE, PUCK = ("right", "ahead", "height", "vr", "vf"), ("right", "ahead", "height", "vr", "vf", "rise")


# ---------------------------------------------------------------- the contact model in torch

class Torch:
    """The few NumPy functions that hands.inputs and contact.inputs use."""
    arctan2, sin, cos, degrees, rad2deg, deg2rad, rint = (staticmethod(f) for f in (
        torch.atan2, torch.sin, torch.cos, torch.rad2deg, torch.rad2deg, torch.deg2rad, torch.round))
    hypot = staticmethod(lambda a, b: torch.sqrt(a * a + b * b + 1e-10))
    arccos = staticmethod(lambda x: torch.acos(x.clamp(-1 + 1e-5, 1 - 1e-5)))
    clip = staticmethod(lambda x, a, b: x.clamp(a, b))
    where = staticmethod(lambda c, a, b: torch.where(c, torch.as_tensor(a, dtype=F), torch.as_tensor(b, dtype=F)))
    maximum = staticmethod(lambda a, b: a.clamp(min=b) if not torch.is_tensor(b) else b.clamp(min=a) if not torch.is_tensor(a) else torch.maximum(a, b))
    minimum = staticmethod(lambda a, b: a.clamp(max=b) if not torch.is_tensor(b) else b.clamp(max=a) if not torch.is_tensor(a) else torch.minimum(a, b))
    stack = staticmethod(lambda v, axis=0: torch.stack(v, axis))
    column_stack = staticmethod(lambda v: torch.cat([a[:, None] if a.dim() == 1 else a for a in v], 1))


def port(function, **more):
    """The same source with torch in place of NumPy."""
    space = dict(np=Torch, **more)
    exec(inspect.getsource(function).replace('.astype("f")', "").replace('.astype("i8")', ".long()"), space)
    return space[function.__name__]


inputs = port(contact.inputs, present=port(hands.inputs))


def nets(members):
    return [{k: torch.tensor(v, dtype=F) for k, v in weights("contact")[i].items()} for i in members]


def forecast(members, x):
    out = []
    for d in members:
        a = ((x - d["mu"]) / d["sd"]).clamp(-5, 5)
        for j in (0, 2, 4, 6):
            a = torch.addmm(d[f"{j}.bias"], a, d[f"{j}.weight"].T)
            a = a if j == 6 else torch.nn.functional.silu(a)
        out.append(torch.cat([torch.sigmoid(a[:, :8]), a[:, 8:]], 1))
    return torch.stack(out)


# ---------------------------------------------------------------- the small network

yes = lambda c: c.to(F)
OPS = {"+": torch.add, "-": torch.sub, "*": torch.mul, "min": torch.minimum, "sin": torch.sin, "cos": torch.cos, "atan2": torch.atan2,
       "hypot": Torch.hypot, "if": lambda x, y, z: torch.where(x > 0, y, z)}


def read(e, env, n):
    if isinstance(e, str):
        return env[e]
    return OPS[e[0]](*(read(q, env, n) for q in e[1:])) if isinstance(e, list) else torch.full((n,), float(e))


class Hands(torch.nn.Module):
    """The layers of a brain file, with scaled inputs."""

    def __init__(self, layers, middle, spread, seed):
        super().__init__()
        rng, layers = np.random.default_rng(seed), json.loads(json.dumps(layers))
        if len(layers[2]["weights"]) == 10:                     # the first Pocket: give it a number of its own
            for row in layers[0]["weights"]:
                row[make_pocket_two.OWN] = float(rng.normal(0, .15))
            layers[2]["weights"].append(rng.normal(0, .12, 32).tolist())
            layers[2]["bias"].append(0.)
        self.middle, self.spread = middle, spread
        self.scale = [torch.tensor(v, dtype=F) for v in (middle, spread)]
        self.w, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        for k, q in enumerate(layers):
            w, b = np.array(q["weights"]), np.array(q["bias"])
            w, b = (w * spread, b + w @ middle) if k == 0 else (w, b)
            self.w.append(torch.tensor(w, dtype=F))
            self.b.append(torch.tensor(b, dtype=F))

    def forward(self, x):
        x = (x - self.scale[0]) / self.scale[1]
        for k in range(3):
            x = torch.addmm(self.b[k], x, self.w[k].T)
            x = torch.tanh(x) if k < 2 else x
        return x

    def layers(self, parameters=None):
        out, short = [], lambda v: float(f"{v:.7g}")
        p = [q.detach().numpy().astype(float) for q in (parameters or self.parameters())]
        for k in range(3):
            w, b = p[k], p[3 + k]
            w, b = (w / self.spread, b - w @ (self.middle / self.spread)) if k == 0 else (w, b)
            out.append(dict(weights=[[short(v) for v in r] for r in w], bias=[short(v) for v in b], activation="tanh" if k < 2 else "linear"))
        return out


def whole(x):
    """Rounds like the game's roll, but the slope goes through."""
    return x + (torch.sign(x) * torch.floor(x.abs() + .5) - x).detach()


# ---------------------------------------------------------------- 320 rinks

class World:
    def __init__(self, errors, seed):
        self.errors, self.rng, self.members = errors, np.random.default_rng(seed), nets(range(4))
        starts, before, turns = foresee.codex()
        self.mine = [i for i in range(len(starts)) if turns["game"][i] < 89]
        self.drill, self.before = starts, before
        self.found = [s for s in train.starts()["carry"][0] if s.game != "G089"]
        self.off = np.concatenate([foresee.net(rink_view(s)) for s in (self.found[k:k + 500] for k in range(0, len(self.found), 500))])
        self.drill_off = foresee.net(turns["obs"][:, 0, 0])


def rink_view(starts):
    return Rinks(starts, range(len(starts))).table()


class Group:
    """n carries that go on until everybody has skated for two seconds."""

    def __init__(self, world, n, feet, stick):
        self.world, self.n, rng, k = world, n, world.rng, int(.4 * n)
        some = lambda all_, off, size: np.where(rng.random(size) < stick, rng.choice([i for i in all_ if off[i] >= 18], size), rng.choice(all_, size))
        i, j = some(world.mine, world.drill_off, k), some(np.arange(len(world.found)), world.off, n - k)
        self.r = r = Rinks([world.drill[q] for q in i] + [world.found[q] for q in j], rng.integers(1 << 30, size=n))
        own, nobody = r.puck.step, np.zeros(n, bool)
        r.puck.step = lambda D, pose, past, here: own(D, pose, past, here, nobody)          # the pond's puck stays out of it
        self.z = self.look()
        self.before = np.column_stack([self.z["attack_right"], self.z["attack_ahead"]]).astype(float)
        self.before[:k] = world.before[i]
        self.arm = torch.tensor(r.arm(), dtype=F)
        self.last, self.had, self.own = self.arm.clone(), torch.full((n,), 72.), torch.zeros(n)
        self.last[:k], self.had[:k] = 0, 0                      # Codex's drill starts with empty memory
        self.touched = [yes(torch.arange(n) >= k)] + [torch.zeros(n)] * 8
        self.feet, self.t, self.log = rink.Brains(make_feet.named(rng.choice(feet), "alone"), n), 0, []
        self.feet.memory[0] = np.arctan2(*self.before.T)

    def look(self):
        return {k: torch.tensor(np.asarray(v, "f4")) for k, v in self.r.view().items()}

    def reads(self):
        """The 32 inputs, and whether he has touched the puck in the last nine decisions."""
        env = {**self.z, "mem.0": torch.tensor(np.arctan2(*self.before.T), dtype=F), "mem.1": self.own, "mem.2": self.had,
               **{f"mem.{c}": self.last[:, k] for k, c in enumerate((3, 4, 6))}, "mem.5": torch.zeros(self.n)}
        return torch.stack([read(e, env, self.n) for e in READS], 1), 1 - torch.stack([1 - h for h in self.touched]).prod(0)

    def cut(self):
        """Forget the slopes of the decisions before."""
        self.z = {k: v.detach() for k, v in self.z.items()}
        self.arm, self.last, self.own, self.had = (v.detach() for v in (self.arm, self.last, self.own, self.had))
        self.touched = [h.detach() for h in self.touched]

    def play(self, hands_, decisions, use):
        """Control per decision between 0 and 1, and three things that we do not like."""
        n, out, dislike, near0 = self.n, [], torch.zeros(3), None
        for _ in range(decisions):
            z, A, h = self.z, self.arm, self.z["hand"]
            x, recent = self.reads()
            y = hands_(x)
            base = np.zeros((n, 8))
            base[:, 5:] = A.detach().numpy()
            seen = {k: v.detach().numpy() for k, v in z.items()}
            seen["time"] = seen["time"] + 1
            keys = self.feet.step(seen, base)[:, :5]
            # the rule "carry" of make_pocket.py. Beyond the limits a small slope is left, so that he finds back
            on = (self.had > 0) & (z["fallen"] < .5) & (z["goal.distance"] > make_pocket.CARRY)
            on = on & (z["puck.height"] < make_pocket.LOW) & (z["stick.gap"] < make_pocket.CLOSE)
            u = y[:, 5:8].clamp(-1, 1) + .02 * (y[:, 5:8] - y[:, 5:8].clamp(-1, 1))
            arm = torch.stack([whole(A[:, 0] + h * u[:, 0]).clamp(-4, 4), (A[:, 1] + 11.5 * u[:, 1]).clamp(-12, 70),
                               (A[:, 2] + 17 * h * u[:, 2]).clamp(-92.5, 92.5)], 1)
            arm = torch.where(on[:, None], arm, A)
            arm = arm + (A + (arm - A).clamp(-LIMIT, LIMIT) - arm).detach()
            f = inputs(torch.stack([z[k] for k in rink.SEEN], 1), torch.tensor(self.before, dtype=F), A, torch.cat([torch.tensor(keys, dtype=F), arm], 1))
            each = forecast([self.world.members[i] for i in use], f)
            q = each.mean(0)
            said = q.detach().numpy()
            hit = self.world.rng.random(n) < said[:, 0]
            error = .5 * self.world.errors.error[self.world.errors.draw(said, hit, self.t, self.world.rng, 4)]
            self.before = np.column_stack([seen["attack_right"], seen["attack_ahead"]]).astype(float)
            self.r.puck.x[:, 0] += 500
            self.r.step(keys, arm.detach().numpy().astype(float), at_once=True)
            new, slip = self.advance(z, self.look(), q, q[:, MOVED] + torch.tensor(error, dtype=F))
            near = torch.sigmoid((.88 - new["stick.gap"]) / .07) * torch.sigmoid((8 - slip) / .7) * torch.sigmoid((.5 - new["puck.height"]) / .05)
            self.touched = [q[:, 0] + (torch.tensor(hit.astype("f4")) - q[:, 0]).detach()] + self.touched[:8]
            control = (near + (near if near0 is None else near0)) / 2 * (1 - torch.stack([1 - t for t in self.touched]).prod(0))
            near0 = near
            out.append(control)
            self.log.append((x.detach(), recent.detach(), control.detach()))
            shoulder = Torch.hypot(new["stick.right"] * h + .5, new["stick.ahead"] - .3)
            dislike = dislike + torch.stack([each[:, :, [0, 13, 14, 16, 17]].std(0).sum(1).mean(),          # the four nets disagree
                                             torch.relu(new["stick.gap"] - .35).clamp(max=1.2).mean(),       # the blade is far from the puck
                                             (torch.relu(shoulder - 2.1) * near.detach()).mean()])           # the puck is far from the body
            had, self.had = self.had, torch.where(z["close_control"] > 0, torch.full((n,), 72.), (self.had - 9).clamp(min=0))
            self.own, self.arm, self.last, self.z, self.t = torch.where(had > 0, y[:, 10], torch.zeros(n)), arm, arm, new, self.t + 1
        return torch.stack(out, 1), dislike / decisions

    def advance(self, z, new, q, y):
        """Puck and blade one decision later, in the new axes of the body. The blade is where the pond's stick puts it, its slope is the model's."""
        h, r = z["hand"], self.r
        c = z["attack_right"] * new["attack_right"] + z["attack_ahead"] * new["attack_ahead"]
        s = z["attack_right"] * new["attack_ahead"] - z["attack_ahead"] * new["attack_right"]
        right, ahead = z["stick.right"] + q[:, 10] * h / 4, z["stick.ahead"] + q[:, 11] / 4
        dt = .01 * foresee.TICKS[self.t]
        vr, vf = (right * c + ahead * s - z["stick.right"]) / dt + z["vr"], (ahead * c - right * s - z["stick.ahead"]) / dt + z["vf"]
        blade = right, ahead, z["stick.height"] + q[:, 12] / 12, vr * c - vf * s, vr * s + vf * c
        vr, vf = z["puck.vr"] + y[:, 3] * h / .44, z["puck.vf"] + y[:, 4] / .44
        puck = (z["puck.right"] + y[:, 0] * h / 5, z["puck.ahead"] + y[:, 1] / 5, (z["puck.height"] + y[:, 2] / 14).clamp(min=.0762),
                vr * c - vf * s, vr * s + vf * c, 2 * y[:, 5])
        new = dict(new)
        for name, v in zip(BLADE, blade):
            new["stick." + name] = v + (new["stick." + name] - v).detach()
        for name, v in zip(PUCK, puck):
            new["puck." + name] = torch.nan_to_num(v).clamp(-60, 60)
        R, A, H, vr, vf, up = (new["puck." + name].detach().numpy().astype(float) for name in PUCK)
        fz, fx = new["attack_ahead"].numpy() * r.side, -new["attack_right"].numpy() * r.side
        r.puck.x[:] = np.column_stack([r.x + R * fz + A * fx, H, r.z - R * fx + A * fz])
        r.puck.v[:] = np.column_stack([vr * fz + vf * fx, up, -vr * fx + vf * fz])
        d = [new["puck." + k] - new["stick." + k] for k in ("right", "ahead", "height")]
        away, slip = Torch.hypot(new["puck.right"], new["puck.ahead"]), Torch.hypot(new["vr"] - new["puck.vr"], new["vf"] - new["puck.vf"])
        new["stick.gap"] = torch.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 1e-8)
        new["puck.distance"], new["puck.speed"] = away, Torch.hypot(new["puck.vr"], new["puck.vf"])
        new["puck.closing"] = (new["puck.right"] * (new["vr"] - new["puck.vr"]) + new["puck.ahead"] * (new["vf"] - new["puck.vf"])) / away.clamp(min=.05)
        new["close_control"] = yes((new["stick.gap"] < .88) & (slip < 8) & (new["puck.height"] < .5))
        return new, slip


READS = make_pocket_two.build("alone", "none", [dict(weights=[[0.] * 32] * 32, bias=[0.] * 32, activation="tanh")] * 2 + [
    dict(weights=[[0.] * 32] * 11, bias=[0.] * 11, activation="linear")])["network"]["inputs"]


# ---------------------------------------------------------------- learning

def loose():
    """Decisions with a loose puck, played by the first Pocket: 32 inputs, what Gather's own network says, the arm of Cradle Lines."""
    path = FOLDER / "loose.npy"
    if not path.exists():
        found = [s for s in train.starts()["loose"][0] if s.game != "G089"]
        layers = json.loads(Path(make_pocket.__file__).with_name("weights.json").read_text(encoding="utf-8"))
        rows = np.concatenate([train.practice(("loose", j, 77, found, layers)) for j in range(12)])
        np.save(path, rows[(rows[:, 36] > 0) | (rows[:, 37] > 0)])
    rows = np.load(path)
    return [torch.tensor(v) for v in (rows[:, :32], train.gather(rows[:, :17].astype(float)).clip(-1.6, 1.6).astype("f4"), rows[:, 33:35], rows[:, 36])]


def pickup(hands_, x, keys, arm, way):
    """The same loss as in pocket_wrist/train.py."""
    p, near = hands_(x), torch.nn.functional.smooth_l1_loss
    edges = torch.tensor([[.5] * 5, [-.5, -.5, .5, .5, .5]])[:, None]
    close = 1 + 4 * torch.exp(-((keys[None] - edges).abs().amin(0) / .15) ** 2)
    there = (near(p[:, 8:10], arm, reduction="none", beta=.02).sum(1) * way).sum() / way.sum().clamp(min=1)
    return 14 * (close * near(p[:, :5].clamp(-1.6, 1.6), keys, reduction="none", beta=.1)).mean() + 2 * there


def scales(world, rows):
    """Middle and spread of the 32 inputs, half with a loose puck and half with the puck at the stick."""
    group, x = Group(world, 1000, ["none", "inside", "short"], 0), []
    still = Hands([dict(weights=[[0.] * 32] * k, bias=[0.] * k, activation="") for k in (32, 32, 11)], np.zeros(32), np.ones(32), 0)
    with torch.no_grad():
        group.play(still, 30, [0, 1])
    x = torch.cat([r[0] for r in group.log[2:]])
    x = torch.cat([x, rows[torch.randint(len(rows), (len(x),))]]).numpy()
    middle, spread = x.mean(0), np.maximum(x.std(0), 1e-3)
    middle[make_pocket_two.OWN], spread[make_pocket_two.OWN] = 0, 1
    return middle, spread


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--start", type=Path, default=Path(make_pocket.__file__).with_name("weights.json"))
    ask.add_argument("--out", type=Path, default=FOLDER / "one.json")
    ask.add_argument("--feet", nargs="+", default=["none", "inside", "short"])
    ask.add_argument("--stick", type=float, default=0., help="Share of starts with the net on the stick side for sure")
    ask.add_argument("--steps", type=int, default=600)
    ask.add_argument("--rate", type=float, default=2e-3)
    ask.add_argument("--pickup", type=float, default=.35, help="Weight of the loose puck. 1.2 in the last round")
    ask.add_argument("--seed", type=int, default=0)
    args = ask.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    FOLDER.mkdir(parents=True, exist_ok=True)
    began, errors = time.time(), foresee.Errors(foresee.codex()[2], weights("contact")[:4], (85, 86, 87, 88))
    world, rows = World(errors, args.seed), loose()
    hands_ = Hands(json.loads(args.start.read_text(encoding="utf-8")), *scales(world, rows[0]), args.seed)
    optimizer = torch.optim.Adam(hands_.parameters(), args.rate, betas=(.8, .98))
    later = torch.nn.Sequential(torch.nn.Linear(33, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1), torch.nn.Sigmoid())
    guess = lambda x, recent: later(torch.cat([((x - hands_.scale[0]) / hands_.scale[1]).clamp(-5, 5), recent[:, None]], 1))[:, 0]
    teacher, bank, group, history = torch.optim.Adam(later.parameters(), 2e-3), [], None, []
    mean = [p.detach().clone() for p in hands_.parameters()]
    for step in range(args.steps):
        part = step / args.steps
        optimizer.param_groups[0]["lr"] = args.rate * min(1, (step + 1) / 30) * (1 if part < .5 else max(.05, 2 * (1 - part)))
        if group is None or group.t >= 60:
            if group:                                           # what came in the 15 decisions after each moment?
                control = torch.stack([r[2] for r in group.log], 1)
                total = torch.cat([torch.zeros(group.n, 1), control.cumsum(1)], 1)
                bank = (bank + [(*group.log[t][:2], (total[:, t + 15] - total[:, t]) / 15) for t in range(0, 45, 3)])[-200:]
                for _ in range(40):
                    x, recent, y = (torch.cat(v) for v in zip(*(bank[world.rng.integers(len(bank))] for _ in range(2))))
                    loss = ((guess(x, recent) - y) ** 2).mean()
                    teacher.zero_grad()
                    loss.backward()
                    teacher.step()
            group = Group(world, 320, args.feet, args.stick)
        group.cut()
        control, dislike = group.play(hands_, 20, world.rng.choice(4, 2, replace=False))
        after = guess(*group.reads()).mean() if len(bank) > 40 else torch.tensor(0.)
        i = torch.randint(len(rows[0]), (3072,))
        same = pickup(hands_, *(v[i] for v in rows))
        loss = -control.mean() - after + (dislike * torch.tensor([.12, .15, .03])).sum() + args.pickup * same
        optimizer.zero_grad()
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(hands_.parameters(), 1.)):
            optimizer.step()
        keep = min(.98, (step + 1) / (step + 10))
        for m, p in zip(mean, hands_.parameters()):
            m.mul_(keep).add_(p.detach(), alpha=1 - keep)
        history.append((control.mean().item(), same.item()))
        if step % 60 == 59:
            print(f"{time.time() - began:4.0f} s, step {step + 1}: control %.3f, loose puck %.3f" % tuple(np.mean(history[-60:], 0)), flush=True)
            args.out.write_text(json.dumps(hands_.layers(mean), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    args.out.write_text(json.dumps(hands_.layers(mean), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
