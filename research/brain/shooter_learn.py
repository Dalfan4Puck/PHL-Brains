"""Makes the shooter: what 128 swings do to the puck, and when the house player begins one. On the processor, about 25 minutes. No game and no card.

    python -m research.brain.shooter_learn states OUT 1/4 --lessons FOLDER ...     every moment near the puck in the sheets of people's games (comments.py), in parts side by side
    python -m research.brain.shooter_learn states OUT check --lessons FOLDER ...   the same from the check games G085 to G089. Nothing learns from them
    python -m research.brain.shooter_learn strokes OUT 1                           a network for the strokes, the number is its seed. Of several the mean counts
    python -m research.brain.shooter_learn begin OUT                               the begin, and the finished OUT/shooter.npz

The teacher of the strokes is the house player's launch model. It is asked what each swing of the book would do in every second moment (and at every begin of a shot): 16 ms for
a moment. The network learns its eleven numbers in the frame of the body, and with a part of the loss the choice that follows from them (shooter.points).
The teacher of the begin are the house player's comments: he thinks about a shot at every fourth decision, so a begin counts for the three decisions before it too, and the
decisions in which he waits after a begin are left out.

How good is it? On 4,771 moments of the check games the chosen swing is worth 63% of what the house player's own search finds there. The first form had 36%, the best swing of
the book has 88%. shooter.npz comes from 19,329 moments. Four times as many with a wider network chose no better (63%), and the mean of two of these hardly (65%).
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shooter as Z, starts

LEARN, CHECK = starts.LEARN, starts.EXAM       # games to learn from, and games that only judge
HELD = 7, 3                                    # one file in seven stops the learning in time


def launcher():
    from benchmarks.pond.pond import teams
    return teams(1)[0].skating.benches[0].launcher


def told(model, z, keys, book):
    """The launch model about m moments and K swings: m, K, 11. z: aim.visible, 76 numbers. keys: the orders of that decision, only the feet count."""
    from phl_brains.ctu.roster.mechanics import launch, measures
    steps, out = measures.steps(12, 0), np.zeros((len(z), len(book), Z.NUMBERS), "f4")
    for a in range(0, len(z), 24):
        w = np.arange(a, min(len(z), a + 24))
        stick, hand = np.repeat(book[None], len(w), 0).copy(), z[w, 13][:, None, None]
        stick[..., 0] *= hand
        stick[..., 2] *= hand
        stick = stick.reshape(-1, 12, 3)
        u, old, t = np.zeros((len(stick), 40, 8), "f4"), stick[:, 0], 0    # 100 steps a second, from order to order in a straight line, as the game does it
        u[:, :, :5] = np.repeat(keys[w, :5], len(book), 0)[:, None]
        for k in range(12):
            for j in range(steps[k]):
                u[:, t, 5:8] = old + (stick[:, k] - old) * (j + 1) / steps[k]
                u[:, t, 5], t = stick[:, k, 0], t + 1
            old = stick[:, k]
        p, weight, mu, sd = (x.numpy() for x in launch.predict(model.models, *launch.prepare(np.repeat(z[w], len(book), 0), u)))
        mean = (weight[..., None] * mu).sum(1)
        spread = np.sqrt((weight[..., None] * ((mu - mean[:, None]) ** 2 + sd ** 2)).sum(1))
        out[w] = np.concatenate((.12 * p[:, :1] + .88 * p[:, 1:2], mean[:, :6], spread[:, 3:6], mean[:, 6:7]), 1).reshape(len(w), len(book), -1)
    return out


def moments(path, number):
    """One sheet: senses, last order, feet and label (1 a pass begins, 2 a shot) of every decision with the puck within 1.5 m of the blade, and what the launch model wants to see."""
    from phl_brains.ctu.protocol import angles
    from phl_brains.ctu.roster.mechanics import aim
    from . import house, see
    with np.load(path, allow_pickle=False) as f:
        s = {k: f[k] for k in f.files}
    T, body, flag = len(s["puck"]), np.concatenate((s["body_past"], s["body"])), np.concatenate((s["flag_past"], s["flag"]))
    t_ = lambda a: torch.from_numpy(np.array(a))
    wide = lambda a: t_(np.broadcast_to(a, (T, 10)))
    obs = see.look(t_(s["puck"]).float(), t_(body[3:]).float(), t_(flag[3:]).float(), wide(s["hand"]).float(), wide(s["roles"]), t_(body[:-3]).float(), t_(flag[:-3]).float(),
                   t_(s["time"]).float(), t_(s["remaining"]).float())
    busy = t_(s["busy"]).long()
    swing, first = (busy == 2) | (busy == 6), busy != torch.cat((busy[:1], busy[:-1]))
    ok = (t_(s["roles"])[list(see.SEATS)].view(2, 4) > 0) & t_(s["mask"]) & (obs[..., 29] < Z.REACH) & ~(swing & ~first)
    ok[:12] = False
    for side in json.loads(str(s["facts"])).get("link", []) if "facts" in s else []:
        ok[:, side] = False                    # somebody else commented there
    if not ok.any():
        return None
    t, side, who = ok.nonzero().T.numpy()
    puck, slot = np.concatenate((np.repeat(s["puck"][:1], 3, 0), s["puck"])), 5 * side + who
    b = house.rows(puck, body, flag, s["hand"], s["roles"])[0][3:]
    turn, ice = np.stack([angles(x) for x in b])[t, slot], np.zeros((len(t), 12), "f4")
    ice[:, 4:10] = s["puck"][t]
    z = np.stack([aim.visible(f_, b_, a_) for f_, b_, a_ in zip(ice, b[t, slot], turn)]).astype("f4")
    label = torch.where(swing & first, torch.where(busy == 2, 1, 2), 0)[ok]
    near = dict(obs=obs[ok].half(), last=t_(z[:, [47, 60, 61]]).half(), feet=t_(s["controls"][t, side, who, :5]).half(), y=label, t=t_(t), seat=t_(4 * side + who), file=torch.full((len(t),), number))
    return near, z, s["controls"][t, side, who].astype("f4"), (np.abs(z[:, 13]) == 1) & (np.abs(z[:, 12]) == 1) & (near["obs"][:, 29].numpy() < 1.2) & (near["obs"][:, 9].numpy() == 0)


def game(path):
    """The number of the game that a sheet comes from."""
    with np.load(path, allow_pickle=False) as f:
        return int(json.loads(str(f["facts"]))["game"][1:])


def states(out, part, lessons):
    paths, games = sorted(p for folder in lessons for p in Path(folder).glob("**/*.npz")), CHECK if part == "check" else LEARN
    k, n = (1, 1) if part == "check" else map(int, part.split("/"))
    mine = [(j, p) for j, p in enumerate(paths) if game(p) in games][k - 1::n]
    rows, dice, book, model = [r for j, p in mine if (r := moments(p, j))], np.random.default_rng(k), Z.load().book.numpy(), launcher()
    near = {name: torch.cat([r[0][name] for r in rows]) for name in rows[0][0]}
    ask = np.flatnonzero(np.concatenate([r[3] & ((np.arange(len(r[1])) % 2 == dice.integers(2)) | (r[0]["y"].numpy() == 2)) for r in rows]))
    s = told(model, np.concatenate([r[1] for r in rows])[ask], np.concatenate([r[2] for r in rows])[ask], book)
    torch.save(near | dict(asked=torch.from_numpy(ask), s=torch.from_numpy(s).half()), out / f"states-{part.replace('/', 'of')}.pt")
    print(f"{part}: {len(mine)} sheets, {len(near['y'])} moments near the puck, {int((near['y'] == 2).sum())} shots begin, {len(ask)} moments asked", flush=True)


def pile(out, what):
    """All parts in one."""
    parts = [torch.load(p, weights_only=True) for p in sorted(out.glob("states-check.pt" if what == "check" else "states-*of*.pt"))]
    if not parts:
        raise SystemExit(f"No states of {what} in {out} yet")
    at = np.cumsum([0] + [len(p["y"]) for p in parts])
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "asked"} | dict(asked=torch.cat([p["asked"] + int(a) for p, a in zip(parts, at)]))


def asked(n):
    """What the strokes learn from: senses and orders of right-handed skaters, the launch model's numbers and the points that follow from them."""
    i = n["asked"]
    obs, orders = Z.right_handed(n["obs"][i].float(), torch.cat((n["feet"][i], n["last"][i]), 1).float())
    s = n["s"].float()
    with torch.no_grad():
        return obs, orders, s, torch.cat([Z.points(a, b) for a, b in zip(s.split(3000), obs.split(3000))]), n["file"][i]


def share(score, truth):
    """How much of the best possible choice this one gets."""
    return float(truth.gather(1, score.argmax(1, keepdim=True)).sum() / truth.max(1).values.sum())


def strokes(out, seed, steps=6000, wide=256, rank=48):
    torch.set_num_threads(1)
    obs, orders, s, truth, film = asked(pile(out, "learn"))
    cobs, corders, _, ctruth, _ = asked(pile(out, "check"))
    held, top = film % HELD[0] == HELD[1], truth.max(1).values
    learn, begin = (~held).nonzero()[:, 0], time.time()
    torch.manual_seed(seed)
    f, g = Z.Strokes(truth.shape[1], wide, rank, .05), torch.Generator().manual_seed(seed)
    y = torch.cat((torch.logit(s[..., :1].clamp(.002, .998)), s[..., 1:7], s[..., 7:10].clamp(min=.05).log(), s[..., 10:]), -1)
    weight, some = 4 * s[..., :1] + .1, learn[::4]                                                                  # where the puck stays, its way does not matter
    mean = lambda v: (v[some] * weight[some]).sum((0, 1)) / weight[some].sum()
    f.base[1:] = mean(y)[1:]
    f.unit[1:] = mean((y - f.base) ** 2).sqrt()[1:]
    y[..., 1:] = (y[..., 1:] - f.base[1:]) / f.unit[1:]
    f.mean.data.copy_(y[some].mean(0).clamp(-4, 4))
    matters, x, chance = y.new_tensor([1, .2, .2, .2, 3, 3, 3, .3, .3, .3, .1]), Z.close(obs, orders), (top[learn] / top[learn].mean()).clamp(.15, 3)
    opt, slow = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=.02), None
    for step in range(steps + 1):
        for q in opt.param_groups:
            q["lr"] = 2e-3 * min(1, (step + 1) / 100) * (1 - .98 * step / steps)
        i = learn[torch.multinomial(chance, 128, replacement=True, generator=g)]
        p = f(x[i])
        loss = 2 * F.binary_cross_entropy_with_logits(p[..., 0], s[i][..., 0]) + (F.smooth_l1_loss(p, y[i], reduction="none") * matters * weight[i])[..., 1:].mean()
        units = torch.cat((p[..., :1], p[..., 1:] * f.unit[1:] + f.base[1:]), -1)
        score = Z.points(torch.cat((units[..., :1].sigmoid(), units[..., 1:7], units[..., 7:10].clamp(-3, 3).exp(), units[..., 10:]), -1), obs[i])
        loss = loss + 4 * F.smooth_l1_loss(score, truth[i], beta=.1) - (1.5 if step > steps / 4 else 0) * ((12 * score).softmax(1) * truth[i]).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(f.parameters(), 1.)
        opt.step()
        if step >= .7 * steps:                 # the mean of the last third
            slow = {k: v.clone() for k, v in f.state_dict().items()} if slow is None else {k: .998 * slow[k] + .002 * v for k, v in f.state_dict().items()}
    f.load_state_dict(slow)
    f.eval()
    with torch.no_grad():
        a, b = (share(torch.cat([Z.points(f.numbers(Z.close(o, c)), o) for o, c in zip(o_.split(3000), c_.split(3000))]), t)
                for o_, c_, t in ((obs[held], orders[held], truth[held]), (cobs, corders, ctruth)))
    torch.save(dict(state=f.state_dict(), wide=wide, rank=rank, seed=seed), out / f"strokes-{seed}.pt")
    print(f"strokes {seed}: its choice gets {a:.0%} of the best one in held sheets, {b:.0%} in the check games | {len(learn)} moments, {time.time() - begin:.0f} s", flush=True)


def around(n):
    """For every moment: the label with the three decisions before a begin in it, whether he may not begin, and whether a begin of the same kind lies within half a second."""
    y, t = n["y"].long(), n["t"].long()
    key, team = (n["file"].long() * 8 + n["seat"].long()) * 10000 + t, n["file"].long() * 2 + n["seat"].long() // 4
    order, soon, wait, near = key.argsort(), y.clone(), torch.zeros(len(y), dtype=torch.bool), torch.zeros(len(y), 3, dtype=torch.bool)
    line = key[order]
    for i in y.nonzero()[:, 0].tolist():
        w = order[int(torch.searchsorted(line, key[i] - 15)):int(torch.searchsorted(line, key[i] + 16))]
        near[w, y[i]] = True
        dt = t[w] - t[i]
        soon[w[(dt < 0) & (dt >= -3)]] = y[i]
        wait |= (team == team[i]) & (t > t[i]) & (t < t[i] + (27 if y[i] == 1 else Z.WAIT))
    return soon, wait & (y == 0), near


def begin(out, steps=3000):
    torch.set_num_threads(1)
    nets = [torch.load(p, weights_only=True) for p in sorted(out.glob("strokes-*.pt"))]
    s = Z.Shooter(form=2, wide=nets[0]["wide"], rank=nets[0]["rank"], nets=len(nets))
    for one, w in zip(s.strokes, nets):
        one.load_state_dict(w["state"])
    s.book.copy_(Z.load().book)
    sets = {}
    for what in ("learn", "check"):
        n = pile(out, what)
        o, c = n["obs"].float(), torch.cat((n["feet"], n["last"]), 1).float()
        with torch.no_grad():
            score = torch.cat([s.score(a, b) for a, b in zip(o.split(3000), c.split(3000))])
        eyes = (o / s.far).clamp(-4, 4)
        eyes[:, 24:29] = 0
        sets[what] = torch.cat((eyes, Z.best(score)), 1), n["file"] % HELD[0] == HELD[1], *around(n)
    x, held, soon, wait, _ = sets["learn"]
    learn, stop = (~wait & ~held).nonzero()[:, 0], (~wait & held).nonzero()[:, 0]
    torch.manual_seed(1)
    drop = nn.Sequential(nn.Dropout(.15), s.begin[0], s.begin[1], nn.Dropout(.3), s.begin[2]).requires_grad_(True)
    nn.init.zeros_(s.begin[2].weight)
    s.begin[2].bias.data.copy_(torch.log(torch.bincount(soon[learn], minlength=3) / len(learn)))
    opt, g, least = torch.optim.AdamW(drop.parameters(), 1e-3, weight_decay=.05), torch.Generator().manual_seed(0), (9e9, None)
    for step in range(steps + 1):
        if step % 200 == 0:
            drop.eval()
            with torch.no_grad():
                e = float(F.cross_entropy(drop(x[stop]), soon[stop]))
            least = min(least, (e, {k: v.clone() for k, v in s.begin.state_dict().items()}), key=lambda q: q[0])
            drop.train()
        i = learn[torch.randint(len(learn), (1024,), generator=g)]
        opt.zero_grad()
        F.cross_entropy(drop(x[i]), soon[i]).backward()
        opt.step()
        for q in opt.param_groups:
            q["lr"] = 1e-3 * min(1, (step + 1) / 100) * (1 - step / (steps + 100))
    s.begin.load_state_dict(least[1])
    s.requires_grad_(False)
    x, _, _, _, near = sets["check"]
    p = s.begin(x).softmax(-1)
    for k, name in (2, "shots"), (1, "passes"):
        hit, luck = float((p[:, k] * near[:, k]).sum() / p[:, k].sum()), float(near[:, k].float().mean())
        print(f"check games, {name}: {hit:.0%} of the begins that it draws lie within half a second of a true one, blind luck gives {luck:.0%}: {hit / luck:.1f} times", flush=True)
    Z.save(s.eval(), out / "shooter.npz", learned="people's games G001 to G104 without G085 to G089")
    print(out / "shooter.npz", flush=True)


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("states", "strokes", "begin"))
    p.add_argument("out", type=Path)
    p.add_argument("part", nargs="?", help="states: 1/4 or check. strokes: the seed")
    p.add_argument("--lessons", nargs="+", type=Path, default=[], help="folders with the sheets of house.py")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "states":
        states(a.out, a.part, a.lessons)
    elif a.what == "strokes":
        strokes(a.out, int(a.part))
    else:
        begin(a.out)


if __name__ == "__main__":
    main()
