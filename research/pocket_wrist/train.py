"""Teach one small network the pickup of Gather and the wrist of Touch. About 17 minutes with two processes.

    python -m phl_brains data --pack 1 2 3 4 5 6 7 8
    python -m research.pocket_wrist.train                 writes local/pocket/weights.json

It needs NumPy and PyTorch, no graphics card and no game. The network plays, its teachers say what they would have done, and it
learns from that, three times over. With the puck the teacher is Touch (examples/craft). On the way to the puck the feet are
Gather's network and the arm is that of Cradle Lines. The rinks are those of the pond, and Touch also answers once for every
decision that Codex recorded in the game (examples/craft/pairs.npz).
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from phl_brains import CONTROLS
from research.approach import make_feet
from research.pocket_wrist import make_pocket, rink
from research.pocket_wrist.touch import LIMIT, Touch, limited

FOLDER = Path("local/pocket")
ROUNDS = (12, 18, 8_000), (24, 12, 10_000), (24, 16, 40_000)    # batches with the puck, batches with a loose puck, training steps
BATCH, DECISIONS = 480, 75
FEET = "none", "inside", "short"                                # the feet that skate while the hands learn
REACH, SKATERS = .88, np.arange(10) % 5 != 4
CTU = 85, 86, 87, 88, 89                                        # the games behind examples/craft/pairs.npz. The last one is for checks


# ---------------------------------------------------------------- where people were

MOMENTS = {"carry": (21, 30), "loose": (22, 20), "turn": (11, 0)}    # where its random numbers start, ticks between two moments of a player


def cut(games, kind, per):
    """Moments of recorded games, rebuilt as in research/more_starts. "carry": he has had the puck for 0.2 s, 22 to 45 m from the net.
    "turn": the first such tick with the net 25 to 100 degrees off his nose, for the drill. "loose": nobody has had the puck for
    0.2 s, it is low and slower than 9 m/s, and he is within 14 m."""
    from phl_brains.ctu import openings
    from research.more_starts import rebuild
    from research.replays import ARRAYS, load
    rules, out = rebuild.learn(sum(rebuild.six(), [])), []
    roles, still = np.array([1, 1, 2, 2, 3] * 2, "i1"), np.array([0, 0, 0, 1, 0, 0, 0], "f4")
    first, apart = MOMENTS[kind]
    for name in games:
        g, found = load(name), []
        with np.load(ARRAYS / f"{name}.npz", allow_pickle=False) as z:
            rows = np.cumsum(z["skaters"], -1).transpose(2, 0, 1).astype(float)
        rows[..., :16] /= 1000
        for part in g.stretches():
            puck, body, flag = g.puck[part].astype(float), g.body[part].astype(float), g.flag[part]
            gap = np.linalg.norm(body[..., 7:10] - puck[:, None, :3], axis=2)
            if kind != "loose":
                gap[:, ~SKATERS] = 99
            owner = np.where(gap.min(1) < REACH, gap.argmin(1), -1)
            for me in np.flatnonzero(SKATERS):
                ok = np.convolve(owner == (-1 if kind == "loose" else me), np.ones(7))[:len(puck)] > 6.5
                ok &= flag[:, me, 3] == 0
                if kind == "loose":
                    near = np.hypot(body[:, me, 0] - puck[:, 0], body[:, me, 1] - puck[:, 2])
                    ok &= (near < 14) & (puck[:, 1] < .5) & (np.hypot(puck[:, 3], puck[:, 5]) < 9)
                else:
                    to = np.stack([-body[:, me, 0], (1 if me < 5 else -1) * rink.NET - body[:, me, 1]], 1)
                    far, nose = np.linalg.norm(to, axis=1), body[:, me, 4:6]
                    ok &= (far > 22) & (far < 45) & (puck[:, 1] < .3)
                if kind == "turn":
                    nose = nose / np.maximum(np.linalg.norm(nose, axis=1)[:, None], 1e-6)
                    off = np.degrees(np.arccos(np.clip((to * nose).sum(1) / far, -1, 1)))
                    ok &= (off > 25) & (off < 100)
                    ok &= ~np.r_[False, ok[:-1]]
                last = -99
                for t in np.flatnonzero(ok):
                    if 34 <= t < len(puck) - 3 and t - last >= apart:
                        found.append((part.start + t, int(me)))
                        last = t
        for k in np.random.default_rng([first, int(name[1:])]).permutation(len(found))[:per]:
            t, me = found[k]
            ticks, seat = slice(t - 33, t + 1), seats(rows[t - 3, :, 1], me)
            hand = g.hand[np.searchsorted(g.start, t, "right") - 1][seat].astype(float)
            b, f = rebuild.rebuild(rows[ticks][:, seat], np.tile(hand, (34, 1)), rules).astype("f4"), np.zeros((34, 12), "f4")
            f[:, 0], f[:, 4:10] = np.arange(-33, 1), g.puck[ticks]
            o = openings.adapt(openings.Opening(f"{name}-{t}", "loose", 0 if me < 5 else 5, f, b, roles, still), "1v0")
            out.append(SimpleNamespace(id=o.id, game=name, b=o.b[-1:].copy(), f=o.f[-1:].copy(), focus=o.focus))
    return out


def seats(ahead, me):
    """The ten places of the match runner: he comes first in his team, then the skaters who are farther up the ice."""
    first, second = (sorted(range(a, a + 4), key=lambda j: (j != me, -way * ahead[j])) for a, way in ((0, 1), (5, -1)))
    return [*first, 4, *second, 9]


def starts():
    """Moments of packs 1 to 8, for learning and for checks. Every fifth game is only for checks."""
    from research.replays import games
    names, out = games("train")[:80], {}
    for kind, per in (("carry", 60), ("loose", 40)):
        path = FOLDER / f"{kind}.npz"
        if not path.exists():
            with ProcessPoolExecutor(2) as pool:
                found = sum(pool.map(cut, [names[:40], names[40:]], [kind] * 2, [per] * 2), [])
            save(path, found)
        found = read(path)
        out[kind] = [s for s in found if s.game not in names[::5]], [s for s in found if s.game in names[::5]]
    return out


def save(path, found):
    np.savez_compressed(path, id=[s.id for s in found], game=[s.game for s in found], focus=[s.focus for s in found],
                        row=np.array([s.b[-1, s.focus] for s in found], "f4"), puck=np.array([s.f[-1, 4:10] for s in found], "f4"))


def read(path):
    """Starts from a file with one row per skater and puck."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    out = []
    for id, game, focus, row, puck in zip(*(d[k] for k in ("id", "game", "focus", "row", "puck"))):
        b, f = np.zeros((1, 10, 48), "f4"), np.zeros((1, 12), "f4")
        b[0, focus], f[0, 4:10] = row, puck
        out.append(SimpleNamespace(id=str(id), game=str(game), b=b, f=f, focus=int(focus)))
    return out


# ---------------------------------------------------------------- what the teachers say

def moves(arm, last, hand):
    """A step of the arm as the network gives it: shares of the limits, + toward the stick side."""
    d = (arm - last) / LIMIT
    d[:, [0, 2]] *= hand[:, None]
    return np.clip(d, -1, 1)


def empty():
    dense = lambda n, act: dict(weights=[[0.] * 32] * n, bias=[0.] * n, activation=act)
    return [dense(32, "tanh"), dense(32, "tanh"), dense(10, "linear")]


def practice(job):
    """One batch of rinks for 2.5 seconds. Without a network the teachers play. With one, Touch still has the stick in a third of
    the rinks. In some rinks the arm is shaken or the keys are pressed at random, so that he learns to recover."""
    kind, number, seed, found, network = job
    rng, n = np.random.default_rng([seed, number, kind == "carry"]), BATCH
    players, feet = ("alone", "teams")[number % 2] if kind == "loose" else "alone", FEET[rng.integers(3)]
    pick = rng.choice(len(found), n, replace=False)
    r = rink.Rinks([found[i] for i in pick], rng.integers(1 << 30, size=n))
    waiting = make_feet.named("none", "teams")                  # the arm of Cradle Lines, before its limit of 7 degrees
    waiting["rules"] = [rule for rule, name in zip(waiting["rules"], make_feet.RULES) if name != "ease"]
    small = rink.Brains(make_pocket.build(players, "none", network or empty()), n)
    skater, lines, touch = rink.Brains(make_feet.named(feet, "alone"), n), rink.Brains(waiting, n), Touch()
    memory, was, jump = touch.fresh(n), np.zeros(n, bool), bool(rng.random() < .5)
    seen, last = r.view(), r.arm()
    hand, before = seen["hand"].astype(float), np.column_stack([seen["attack_right"], seen["attack_ahead"]])
    for b in (small, skater, lines):
        b.memory[0] = np.arctan2(*before.T)
        b.memory[2] = 72. * (kind == "carry")
    if kind == "carry":
        lines.memory[5] = 1
    leads = rng.random(n) < (.35 if network else 1)
    shaken, astray, shake, left, key = rng.random(n) < .25, rng.random(n) < .25, 0, np.zeros(n, int), np.zeros((n, 2))
    out = []
    for t in range(DECISIONS):
        small.memory[[3, 4, 6]], lines.memory[6] = last.T, last[:, 2]
        seen, base, had, ours = r.view(), np.zeros((n, 8)), small.memory[2] > 0, lines.memory[5] > 0
        base[:, 5:] = last
        own, a, b = small.step(seen, base), skater.step(seen, base), lines.step(seen, base)
        keys = a[:, :5].copy()
        if kind == "loose":
            keys = np.where(had[:, None], keys, (own if network else b)[:, :5])
        new = astray & (left <= 0)
        key[new] = np.column_stack([rng.integers(-1, 2, new.sum()), rng.random(new.sum()) < .8])
        left = np.where(new, rng.integers(8, 25, n), left - 1)
        keys[astray, :2] = key[astray]

        up, low, free = seen["fallen"] < .5, seen["puck.height"] < make_pocket.LOW, ~had & ~(seen["close_control"] > 0)
        carry = had & up & low & (seen["stick.gap"] < make_pocket.CLOSE)
        way, chase = free & up & low & ours & (seen["puck.speed"] < 8.5), free & up & (seen["puck.speed"] < 9)
        says, i = np.zeros((n, 3)), np.flatnonzero(carry)
        memory[carry & ~was], was = 0, carry
        if len(i):
            z = np.stack([seen[k][i] for k in rink.SEEN], 1)
            says[i], memory[i] = touch.step(z, before[i], last[i], keys[i], memory[i])
        y = np.where(carry[:, None], moves(says, last, hand), b[:, 5:] / 50 * np.column_stack([0 * hand, 0 * hand + 1, hand]))
        row = np.concatenate([small.inputs, y, np.column_stack([carry, way, chase, [int(found[k].game[1:]) for k in pick]])], 1).astype("f4")
        out.append(row[carry | way | chase])

        easy = np.where(way[:, None], b[:, 5:], last)
        easy[:, 2] = np.clip(easy[:, 2], last[:, 2] - make_pocket.EASY, last[:, 2] + make_pocket.EASY)
        want = own[:, 5:] if network else easy
        want = np.where((carry & leads)[:, None], says, want)
        if t % 6 == 0:
            shake = rng.normal(0, 1, (n, 3)) * [.5, 5, 7]
        want = want + np.where(shaken[:, None], shake, 0)
        want[:, 0] = np.rint(want[:, 0])
        last, before = limited(last, want), np.column_stack([seen["attack_right"], seen["attack_ahead"]])
        r.step(keys, last, at_once=jump)
    return np.concatenate(out)


def recorded():
    """The same rows for every decision of examples/craft/pairs.npz, in the real game. Touch answers along the path that was played."""
    from examples.craft import pairs
    d, touch = pairs.data(), Touch()
    n = d["obs"].shape[0] * d["obs"].shape[1]
    seen, move = d["obs"].reshape(n, 24, 41), d["move"].reshape(n, 24, 8).astype(float)
    last, before = d["arm"].reshape(n, 3).astype(float), np.repeat(d["pre"], 32, 0).astype(float)
    game, memory, was, had, out = np.repeat(d["game"], 32), touch.fresh(n), np.zeros(n, bool), np.full(n, 72.), []
    reads = make_pocket.build("alone", "none", empty())["network"]["inputs"]
    for k in range(24):
        v = {f: seen[:, k, i].astype(float) for i, f in enumerate(rink.SEEN)}
        env = {**v, **{f"mem.{i}": np.zeros(n) for i in range(8)}, "mem.0": np.arctan2(*before.T), "mem.2": had,
               "mem.3": last[:, 0], "mem.4": last[:, 1], "mem.6": last[:, 2]}
        carry = (had > 0) & (v["stick.gap"] < make_pocket.CLOSE) & (v["puck.height"] < make_pocket.LOW)
        memory[carry & ~was], was, i = 0, carry, np.flatnonzero(carry)
        x = np.stack([np.broadcast_to(rink.read(e, env), n) for e in reads], 1)[i]
        says, memory[i] = touch.step(seen[i, k], before[i], last[i], move[i, k, :5], memory[i])
        out.append(np.concatenate([x, moves(says, last[i], v["hand"][i]), np.tile([1, 0, 0], (len(i), 1)), game[i, None]], 1).astype("f4"))
        had = np.where(v["close_control"] > 0, 72, np.maximum(0, had - 9))
        last, before = move[:, k, 5:], seen[:, k, 13:15].astype(float)
    return np.concatenate(out)


def gather(x):
    """What Gather's own network says to the first 17 inputs."""
    for layer in make_feet.named("none", "teams")["network"]["layers"]:
        x = x @ np.array(layer["weights"]).T + layer["bias"]
        x = np.tanh(x) if layer["activation"] == "tanh" else x
    return x


# ---------------------------------------------------------------- learning

def fit(rink_rows, game_rows, steps, seed=0):
    """Imitate all teachers at once. Returns the layers for a brain file."""
    import torch
    from torch.nn.functional import logsigmoid, smooth_l1_loss
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng, rows = np.random.default_rng(seed), np.concatenate([rink_rows, game_rows])
    x, y, carry, way, chase = rows[:, :32], rows[:, 32:35], *(rows[:, k] > 0 for k in (35, 36, 37))
    real = np.arange(len(rows)) >= len(rink_rows)
    feet = gather(x[:, :17].astype(float)).clip(-1.6, 1.6).astype("f4")
    middle, spread = x.mean(0), np.maximum(x.std(0), 1e-3)
    pools = [(np.flatnonzero(k), int(4096 * share)) for k, share in ((carry & ~real, .33), (carry & real, .12), (way, .15), (chase, .40))]
    X, Y, F, CARRY, WAY, CHASE = (torch.tensor(v) for v in ((x - middle) / spread, y, feet, carry, way, chase))
    net = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 10))
    optimizer = torch.optim.Adam(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps, pct_start=.1)
    turning = torch.tensor([[.5, .5, .5, .5, .5], [-.5, -.5, .5, .5, .5]])           # where a key changes
    for _ in range(steps):
        b = torch.tensor(np.concatenate([p[rng.integers(len(p), size=size)] for p, size in pools]))
        p, y, f = net(X[b]), Y[b], F[b]
        mean = lambda loss, on: (loss * on).sum() / on.sum().clamp(min=1)
        # The arm with the puck. A step beyond the limit is no mistake where the teacher is at the limit too
        far = torch.where(y > 0, torch.minimum(p[:, 5:8], y), torch.maximum(p[:, 5:8], y))
        arm = smooth_l1_loss(torch.where(y.abs() > .995, far, p[:, 5:8]), y, reduction="none", beta=.3)[:, 1:].sum(1)
        roll, change = p[:, 5], y[:, 0].round()
        sign = lambda on, z: torch.where(on, logsigmoid(z), logsigmoid(-z))
        turn = -sign(change > 0, 8 * (roll - .5)) - sign(change < 0, 8 * (-roll - .5))
        # The arm on the way to the puck, then the feet, most of all where a key is about to change
        there = smooth_l1_loss(p[:, 8:10], y[:, 1:], reduction="none", beta=.02).sum(1)
        close = 1 + 4 * torch.exp(-((f[None] - turning[:, None]).abs().amin(0) / .15) ** 2)
        keys = (close * smooth_l1_loss(p[:, :5].clamp(-1.6, 1.6), f, reduction="none", beta=.1)).mean(1)
        loss = mean(.12 * turn + 3 * arm, CARRY[b]) + 2 * mean(there, WAY[b]) + 14 * mean(keys, CHASE[b])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        plan.step()
    out = []
    for k, layer in enumerate(net[::2]):
        w, b = (v.detach().numpy().astype(float) for v in (layer.weight, layer.bias))
        if not k:                                               # the scales of the inputs go into the weights
            b, w = b - w @ (middle / spread), w / spread
        short = lambda v: float(f"{v:.7g}")
        out.append(dict(weights=[[short(v) for v in row] for row in w], bias=[short(v) for v in b], activation="linear" if k == 2 else "tanh"))
    return out


def answers(layers, x):
    for layer in layers:
        x = x @ np.array(layer["weights"]).T + layer["bias"]
        x = np.tanh(x) if layer["activation"] == "tanh" else x
    return x


def pressed(f):
    """The keys that the outputs press: strafe and drive -1, 0 or 1, the other three 0 or 1."""
    return np.column_stack([np.sign(f[:, :2]) * (np.abs(f[:, :2]) >= .5), f[:, 2:5] >= .5])


def compare(layers, rows):
    """How far is it from its teachers on rows that it did not learn from?"""
    x, y, carry, way, chase = rows[:, :32].astype(float), rows[:, 32:35], *(rows[:, k] > 0 for k in (35, 36, 37))
    p, out = answers(layers, x), {}
    if chase.any():
        differ = pressed(p[chase]) != pressed(gather(x[chase, :17]))
        out["pickup keys that differ, %"] = dict(zip(CONTROLS, (100 * differ.mean(0)).round(2).tolist()))
        out["all pickup keys, %"], out["pickup decisions"] = round(100 * float(differ.mean()), 2), int(chase.sum())
        out["arm on the way, degrees"] = np.abs(50 * (p[way, 8:10] - y[way, 1:])).mean(0).round(2).tolist()
    step = np.abs(np.clip(p[carry, 6:8], -1, 1) - y[carry, 1:]) * LIMIT[1:]
    out["arm with the puck, degrees"], out["carry decisions"] = step.mean(0).round(2).tolist(), int(carry.sum())
    roll = np.sign(p[carry, 5]) * (np.abs(p[carry, 5]) >= .5)
    out["roll steps that differ, %"] = round(100 * float((roll != np.rint(y[carry, 0])).mean()), 1)
    return out


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("--processes", type=int, default=3)
    ask.add_argument("--seed", type=int, default=0)
    args = ask.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    began, found = time.time(), starts()
    say = lambda *x: print(f"{time.time() - began:5.0f} s", *x, flush=True)
    game = recorded()
    say("starts", {k: [len(v) for v in pair] for k, pair in found.items()}, "recorded decisions", len(game))
    kept, layers, rows = game[:, 38] == CTU[-1], None, []
    with ProcessPoolExecutor(args.processes) as pool:
        for number, (carry, loose, steps) in enumerate(ROUNDS):
            jobs = [(kind, k, 100 * args.seed + number, found[kind][0], layers)
                    for kind, n in (("carry", carry), ("loose", loose)) for k in range(n)]
            rows += pool.map(practice, jobs)
            layers = fit(np.concatenate(rows), game[~kept], steps, args.seed)
            say("round", number + 1, sum(map(len, rows)), "rows, trained")
        fresh = np.concatenate(list(pool.map(practice, [(kind, k, 900, found[kind][1], layers) for kind in found for k in range(2)])))
    report = {"in the rinks, games it did not learn from": compare(layers, fresh), "recorded in the game, G089": compare(layers, game[kept])}
    say(json.dumps(report, indent=1))
    (FOLDER / "weights.json").write_text(json.dumps(layers, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    (FOLDER / "learned.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
