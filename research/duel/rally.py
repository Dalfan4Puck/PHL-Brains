"""Train both sides of an interrupted carry in the same Puck session. No new observations at play."""

import argparse
import json
from pathlib import Path
from contextlib import ExitStack
from time import monotonic
import numpy as np
import torch
from torch import nn
from phl_brains.ctu import geometry as g, score
from research.brain import openings
from . import layout, pool, run, review, scrimmage, spar


def duration(a):
    i = np.arange(len(a))
    return i - np.maximum.accumulate(np.where(a, -1, i))


def earned(b, h, puck, owner, side, step, keys, credit="poke"):
    """One skater's gains per 10 ms. The other skater also gets the cost of this play."""
    me = side * 5
    enemy = 5 - me
    sign = 1 - 2 * side
    ours = owner == me
    theirs = owner == enemy
    touch = (h[:, me, 0] > 0.5) & (h[:, me, 1] > 0.003)
    blocked = (h[:, :, 6:8] > 0).any((1, 2))
    position = g.flat(b[:, me, 4:7])
    opponent = g.flat(b[:, enemy, 4:7])
    home = np.array([0, -sign * g.NET])
    attack = -home
    line = home - g.flat(puck[:, :3])
    depth = g.length(line)
    puckvel = g.flat(puck[:, 3:6])
    velocity = g.flat(b[:, me, 11:14])
    speed = g.length(velocity)
    danger = (g.unit(line) * puckvel).sum(-1)
    passed = ((opponent - position) * g.unit(home - opponent)).sum(-1) > 0.65
    ahead = ((position - opponent) * g.unit(attack - position)).sum(-1) > 0.65
    gap = g.length(g.blade(b[:, me])[0] - puck[:, :3])
    other = g.length(g.blade(b[:, enemy])[0] - puck[:, :3])
    goalward = (g.unit(attack - position) * velocity).sum(-1)
    pins = duration(touch & ours) > 42
    jam = (speed < 1.2) & ((g.length(position - opponent) < 1.55) | (g.board(position)[0] < 0.72))
    pushing = goalward.clip(-5, 9) / 9
    exit_lane = (other > 1.6) & (speed > 4) & (g.length(position - opponent) > 2.2)
    fast = (speed / 7.5).clip(max=1)
    free = ours & exit_lane
    # Time, sustained possession and getting free at speed count continuously.
    earned = ours * (
        1
        + 0.25 * fast
        + 0.32 * pushing
        + 0.19 * exit_lane
        + 0.22 * (ahead & (goalward > 3))
        + 0.12 * (duration(ours) >= 26)
    )
    earned += 0.20 * np.exp(-gap * 0.9) * ~theirs + 0.16 * np.exp(-gap * 0.7) * theirs
    earned -= 0.34 * pins + 0.25 * jam + 0.16 * (speed < 0.8)
    earned = (earned * 0.01).astype("f")
    direct = review.disruptions(theirs, ours, touch, blocked, depth, danger, passed)
    clears = 0
    held = 0
    for hit in direct:
        k = hit["tick"]
        j = k + 29
        clear = bool(
            hit["beaten"]
            and hit["safe"]
            and j < len(ours)
            and other[j] > 1.25
            and not theirs[k : j + 1].any()
            and (danger[j] <= 0 or depth[j] >= depth[k - 1] + 0.45)
        )
        controlled = bool(hit["held"])
        # Encourage a real clearance when beaten, otherwise earn most for keeping it.
        if credit == "finish":
            from .finish import moments

            for tick, value in moments(hit, clear, ours, theirs, depth, danger):
                earned[tick] += value
        else:
            earned[k] += 0.04 + 0.09 * hit["safe"] + 0.30 * controlled + 0.29 * clear
        held += int(controlled)
        clears += int(clear)
    impact = np.diff(keys[:, me, 6:8], axis=0)
    jitter = ((impact[1:] * impact[:-1] < 0) & (np.minimum(abs(impact[1:]), abs(impact[:-1])) > 3)).any(
        -1
    )
    earned[step[2:-1]] -= 0.038 * jitter
    stats = [
        len(earned),
        ours.sum(),
        theirs.sum(),
        free.sum(),
        pins.sum(),
        jam.sum(),
        len(direct),
        held,
        clears,
        jitter.sum(),
        (theirs & passed).sum(),
        (ours & (speed >= 4)).sum(),
    ]
    return earned, np.asarray(stats, "f")


# A whole episode has two clocks. Overshoot at the last tick always belongs to the
# last adjustment in play. Log the ordinary and the current player separately.
METRICS = (
    "ticks us them escape push jam checks strips clears flicks beaten moving scored against".split()
)
OUT = ["x", "scores", "act", "mask", "reward", "discount", "end", "result", "who"]


def measure(ice, credit="poke"):
    if credit not in ("poke", "finish"):
        raise ValueError("Unknown defensive clock")
    raw = np.concatenate(ice.raw)
    step = np.cumsum([0] + [len(f) for f in ice.raw])
    keys = np.stack(ice.commands)
    b, h = score.samples(ice.frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    a, x = earned(b, h, puck, owner, 0, step, keys, credit)
    b, y = earned(b, h, puck, owner, 1, step, keys, credit)
    delta = a - b
    goal = int(raw[-1, 11])
    delta[-1] += 3 * goal
    if not np.isfinite(delta).all():
        raise FloatingPointError("Nonfinite outcome")
    return delta, step, np.stack([np.r_[x, goal == 1, goal == -1], np.r_[y, goal == -1, goal == 1]])


def trajectory(log, delta, step, discount):
    t, x, scores, actions, mask = map(np.array, zip(*log))
    j = step[t]
    width = np.diff(np.r_[j, len(delta)])
    if width.min() < 1 or len(delta) != step[-1] or j[-1] >= len(delta):
        raise ValueError("Invalid controller clock")
    reward = np.add.reduceat(delta, j)
    end = np.zeros(len(j), bool)
    end[-1] = 1
    return [x, scores, actions, mask, reward, (discount ** (width / 20)).astype("f"), end]


def index(q, hold):
    good = np.isin(q["game"], pool.GROUPS["learn"])
    if not good.all():
        raise ValueError("Practice only")
    return np.flatnonzero((q["game"] % 7 == 0) == hold)


def select(sources, batch, rng, hold=False):
    # Draw full, independent shifts. Include the current learner in both roles.
    chosen = []
    for k in range(batch):
        i = rng.integers(len(sources))
        src = sources[i]
        j = rng.choice(src[hold])
        whom = (k // 2) % 2
        flip = k % 2
        seed = rng.integers(23000000, 93000000)
        # 1/2 bidirectional. 1/4 frozen Switch and 1/4 recent policy.
        partner = (k // 4) % 4
        chosen.append([int(i), int(j), flip, whom, partner, int(seed)])
    return chosen


def record(path, stage, reads, row, players, stats, source):
    """Optional local training film, written after play. Keep the actual final physics tick."""
    game, tick = source
    if game not in pool.GROUPS["learn"] or game % 7 == 0:
        raise ValueError("Not a training opening")
    path.parent.mkdir(exist_ok=True)
    arrays = dict(
        opening=np.asarray([game, tick, stage.op.focus], dtype="i8"),
        route=np.asarray(row, dtype="i8"),
        roles=stage.op.roles,
        results=stats,
        f=np.stack([frame.f for frame in stage.frames]),
        b=np.stack([frame.b for frame in stage.frames]),
        spin=np.stack([frame.spin for frame in stage.frames]),
        ticks=np.concatenate(stage.raw),
        commands=np.stack(stage.commands),
    )
    for seat, person in enumerate(players):
        arrays[f"read_{seat}"] = np.stack(reads[seat])
        draws = getattr(person.spar, "log", ())
        arrays[f"decision_{seat}"] = np.asarray([s[0] for s in draws], dtype="i4")
    temp = path.with_suffix(".recording")
    if path.exists():
        raise FileExistsError(path)
    with temp.open("xb") as f:
        np.savez(f, **arrays)
    temp.rename(path)


def match(ice, team, base, source, row, policy, history, steps, discount, tape=None, credit="poke"):
    i, j, rev, defend, rival, seed = row
    d = source[i][2]
    start, at = layout.frame(d, j, rev)
    op = openings.built(start, at)
    carrier = int(op.focus) // 5
    main = carrier ^ defend
    controlled = []
    people = []
    for k in range(2):
        user = team.new(base, seed + k)
        if k == main or rival >= 2:
            user.spar = spar.Player(policy, np.random.default_rng(seed + 4 + k))
            controlled.append(k)
        elif rival == 1:
            user.spar = spar.Player(history)
        user.reset()
        people.append(user)
    stage = scrimmage.Ice(ice, op, 180)
    reads = [[], []]
    for t in range(steps):
        done = stage.step(people)
        if tape is not None:
            for seat, player in enumerate(people):
                reads[seat].append(player.info.copy())
        if done:
            break
    delta, step, stats = measure(stage, "finish" if credit == "hunt" else credit)
    costs = None
    if credit == "hunt":
        from . import hunt

        costs = hunt.penalties(stage)
    trials = []
    for k in controlled:
        log = people[k].spar.log
        if not log:
            continue
        payoff = delta * (1 - 2 * k)
        if costs is not None:
            payoff = payoff - costs[k]
        entries = trajectory(log, payoff, step, discount)
        meta = np.array([*row, int(d["game"][j]), int(d["tick"][j]), carrier, k])
        trials.append([*entries, stats[k, None], meta[None]])
    if tape is not None:
        record(tape, stage, reads, row, people, stats, (int(d["game"][j]), int(d["tick"][j])))
    return trials


def batch(data):
    if not data:
        raise ValueError("No turns to learn from")
    return {k: np.concatenate(z, 0) for k, z in zip(OUT, zip(*data))}


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return spar.read(f, json.loads(f["meta"].tobytes()))[0]


def save(path, policy, settings):
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            **spar.weights(policy),
            meta=np.frombuffer(json.dumps(settings, sort_keys=True, allow_nan=False).encode(), "u1"),
        )


def worker(config):
    import sys
    from research.flight.local import open_ice

    torch.set_num_threads(1)
    c = json.loads(config.read_text())
    folder = config.parent
    team = run.Team(Path(c["brain"]), Path(c["wrist"]))
    base = c["base"]
    games = layout.games(c["sources"], folder / "poses")
    source = [(index(q, False), index(q, True), q) for q in games]
    with ExitStack() as stack, torch.inference_mode():
        path = folder / c["name"]
        path.mkdir()
        count = 0

        def new():
            nonlocal count
            count += 1
            return stack.enter_context(open_ice(path / f"ice-{count:04d}"))

        host = new()
        previous = previous2 = -1
        for line in sys.stdin:
            a = json.loads(line)
            if a is None:
                break
            turn = a["turn"]
            if previous != turn:
                agent = read(folder / f"policy-{turn:04d}.npz")
                previous = turn
            if previous2 != a["older"]:
                old = read(folder / f"policy-{a['older']:04d}.npz")
                previous2 = a["older"]
            logs = []
            misses = 0
            capture = (folder / "record").is_file()
            for pos, row in enumerate(a["rows"]):
                if row[1] not in source[row[0]][0]:
                    raise ValueError("An assessment game entered training")
                try:
                    tape = (
                        path / "samples" / f"{turn:04d}-{a['part'] + pos:04d}.npz" if capture else None
                    )
                    cases = match(
                        host,
                        team,
                        base,
                        source,
                        row,
                        agent,
                        old,
                        c["steps"],
                        c["discount"],
                        tape,
                        c.get("credit", "poke"),
                    )
                except FloatingPointError:
                    stack.close()
                    host = new()
                    misses += 1
                    continue
                logs.extend(cases)
            target = path / f"turn-{turn:04d}-{a['part']:04d}.npz"
            with target.open("xb") as f:
                np.savez(f, misses=np.int32(misses), **(batch(logs) if logs else {}))
            print("done", target.name, flush=True)


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(spar.INPUT, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 1)
        )

    def forward(self, x):
        return self.body(x).squeeze(-1)


def likelihood(scores, choice, mask):
    logs = entropy = 0
    for k, v in enumerate(torch.split(scores, spar.SIZES, dim=-1)):
        p = v.log_softmax(-1)
        logs = logs + mask[:, k] * p.gather(1, choice[:, k : k + 1]).squeeze(-1)
        entropy = entropy - mask[:, k] * (p.exp() * p).sum(-1)
    return logs, entropy


def expected(reward, discount, end, value, trace):
    """Generalized advantage with variable time intervals. No link between seats."""
    if not end[-1]:
        raise ValueError("Open possession")
    advantage = np.zeros_like(value)
    after = 0.0
    follow = 0.0
    for i in range(len(value) - 1, -1, -1):
        if end[i]:
            after = follow = 0.0
        error = reward[i] + discount[i] * after - value[i]
        follow = error + discount[i] * trace * follow
        advantage[i] = follow
        after = value[i]
    return advantage


class Trainer:
    def __init__(self, device):
        self.device = device
        self.net = spar.Policy().to(device)
        self.value = Value().to(device)
        self.actor = torch.optim.Adam(self.net.parameters(), lr=0.00175, eps=1e-5)
        self.critic = torch.optim.Adam(self.value.parameters(), lr=0.0024, eps=1e-5)
        self.buffer = []

    def update(self, z):
        device = self.device
        x = torch.as_tensor(z["x"], device=device, dtype=torch.float32)
        mask = torch.as_tensor(z["mask"], device=device, dtype=torch.float32)
        actions = torch.as_tensor(z["act"], device=device, dtype=torch.long)
        logits = torch.as_tensor(z["scores"], device=device)
        old = likelihood(logits, actions, mask)[0].detach()
        if not np.all(z["who"][:, 6] % 7) or len(z["who"]) != z["end"].sum():
            raise ValueError("Wrong practice partition")
        with torch.no_grad():
            prediction = self.value(x)
            current = self.net(x)
            if (current - logits).abs().max().item() > 0.001:
                raise ValueError("Old policy did not generate this experience")
        baseline = prediction.cpu().numpy()
        a = expected(z["reward"], z["discount"], z["end"], baseline, 0.83)
        y = expected(z["reward"], z["discount"], z["end"], baseline, 0.95) + baseline
        scale = max(0.14, a.std())
        adv = torch.as_tensor(((a - a.mean()) / scale).clip(-3, 3), device=device)
        target = torch.as_tensor(y, device=device)
        self.buffer.append((x, target))
        self.buffer = self.buffer[-10:]
        states, labels = map(torch.cat, zip(*self.buffer))
        for _ in range(18):
            ids = torch.randint(len(states), (min(768, len(states)),), device=device)
            loss = nn.functional.smooth_l1_loss(self.value(states[ids]), labels[ids], beta=0.65)
            self.critic.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
            self.critic.step()
        for epoch in range(5):
            for ids in torch.randperm(len(x), device=device).split(512):
                if len(ids) < 32 and len(x) > 64:
                    continue
                outputs = self.net(x[ids])
                selected, h = likelihood(outputs, actions[ids], mask[ids])
                ratio = (selected - old[ids]).exp()
                earn = torch.minimum(ratio * adv[ids], ratio.clamp(0.82, 1.18) * adv[ids])
                # A small bias against discarding the regular controller in every situation.
                offset = outputs - self.net.baseline
                loss = -earn.mean() - 0.004 * h.mean() + 0.0015 * offset.square().mean()
                self.actor.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.65)
                self.actor.step()
            with torch.no_grad():
                p, entropy = likelihood(self.net(x), actions, mask)
                d = p - old
                kl = (d.exp() - 1 - d).mean().item()
                if kl > 0.020:
                    break
        with torch.no_grad():
            yhat = self.net(x)
            conf = [(s.argmax(1) > 0).float() for s in yhat.split(spar.SIZES, dim=1)]
            changes = ((torch.stack(conf, dim=1) * mask).sum(0) / mask.sum(0).clamp_min(1)).cpu().numpy()
        return dict(
            n=len(x),
            shifts=int(z["end"].sum()),
            std=float(scale),
            kl=kl,
            epoch=epoch + 1,
            entropy=entropy.mean().item(),
            act=changes.tolist(),
            explained=float(1.0 - a.var() / max((a + baseline).var(), 0.005)),
        )


class Rink:
    """One certified practice session, using a CPU-only interpreter when available."""

    def __init__(self, a, i):
        import subprocess
        import sys

        self.path = a.dest / f"worker-{i:02d}"
        config = self.path.with_suffix(".json")
        settings = dict(
            brain=str(a.brain),
            wrist=str(a.wrist),
            base=str(a.parent),
            sources=[str(p) for p in a.source],
            name=self.path.name,
            steps=a.steps,
            discount=a.discount,
            credit=a.credit,
        )
        with config.open("x") as f:
            json.dump(settings, f)
        self.proc = subprocess.Popen(
            [
                str(a.python or sys.executable),
                "-B",
                "-u",
                "-m",
                "research.duel.rally",
                "worker",
                str(config),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def play(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        while line and not line.startswith("done "):
            print(self.path.name, line.rstrip(), flush=True)
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Rink closed before returning {self.path}")
        name = line.strip().split()[1]
        if name != f"turn-{message['turn']:04d}-{message['part']:04d}.npz":
            raise RuntimeError("Mismatched practice clock")
        with np.load(self.path / name, allow_pickle=False) as f:
            return dict(f)

    def close(self):
        if self.proc.stdin.closed:
            return
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        if self.proc.wait():
            raise RuntimeError(f"Practice did not certify {self.path}")


def learn(a):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(a.seed)
    trainer = Trainer(a.device)
    if not 1 <= a.workers <= 14 or not (
        5 <= a.steps <= 180 and 0.5 <= a.discount <= 1 and a.batch >= 4 and a.turns > 0
    ):
        raise ValueError("Invalid practice size")
    inputs = (pool.load(f, "learn") for f in a.source)
    source = [(index(d, False), index(d, True)) for d in inputs]
    if min(len(fit) for fit, held in source) < 1:
        raise ValueError("No fitting examples")
    if a.resume:
        start = len(list(a.dest.glob("policy-*.npz"))) - 1
        if start < 0:
            raise ValueError("No trained player")
    else:
        start = 0
        a.dest.mkdir(exist_ok=False, parents=True)
    settings = dict(
        stride=spar.SPAN,
        inputs=spar.INPUT,
        sizes=list(spar.SIZES),
        mode="both",
        width=trainer.net.width,
        parent=run.digest(a.parent),
        seeds=a.seed,
        source=[run.digest(f) for f in a.source],
        steps=a.steps,
        discount=a.discount,
        batch=a.batch,
        trained=0,
    )
    if a.credit != "poke":
        settings["credit"] = a.credit
    if a.warm:
        with np.load(a.warm, allow_pickle=False) as prev:
            meta = json.loads(prev["meta"].tobytes())
            if meta["parent"] != settings["parent"] or "algorithm" in meta:
                raise ValueError("Mismatched sparring controls")
            teacher = spar.read(prev, meta)[0]
            trainer.net.load_state_dict(teacher.state_dict())
        settings["warm"] = run.digest(a.warm)
    if a.resume:
        with np.load(a.dest / f"policy-{start:04d}.npz", allow_pickle=False) as f:
            cfg = json.loads(f["meta"].tobytes())
            if cfg != {**settings, "trained": start}:
                raise ValueError("Changed player or source")
            trainer.net.load_state_dict(spar.read(f, cfg)[0].state_dict())
        rng = np.random.default_rng(a.seed + start * 110351)
    else:
        save(a.dest / "policy-0000.npz", trainer.net, settings)
    timer = monotonic()
    # Every new turn is immutable, including a restart after an interrupted cycle.
    with ExitStack() as stack:
        idle = Queue()
        limit = a.limit or a.workers
        if not a.workers <= limit <= 14:
            raise ValueError("Invalid limit")
        index_offset = len(list(a.dest.glob("worker-*.json")))
        workers = stack.enter_context(ThreadPoolExecutor(max_workers=limit))
        active = 0

        def resize():
            nonlocal index_offset, active
            count = a.dest / "rinks"
            total = int(count.read_text().strip()) if count.is_file() else a.workers
            if not 1 <= total <= limit:
                raise ValueError("Invalid number of rinks")
            while active > total:
                idle.get().close()
                active -= 1
            while active < total:
                # Keep every session after a warm restart. Changes apply
                # between complete training updates only.
                rink = Rink(a, index_offset)
                index_offset += 1
                idle.put(rink)
                stack.callback(rink.close)
                active += 1

        def execute(job):
            rink = idle.get()
            try:
                return rink.play(job)
            finally:
                idle.put(rink)

        for turn in range(start, a.turns):
            if (a.dest / "stop").exists():
                break
            resize()
            rows = select(source, a.batch, rng)
            older = max(0, turn - int(rng.integers(5, 28)))
            jobs = [
                dict(turn=turn, part=j, older=older, rows=rows[j : j + 2])
                for j in range(0, len(rows), 2)
            ]
            results = list(workers.map(execute, jobs))
            z = {k: np.concatenate([r[k] for r in results if k in r]) for k in OUT}
            stats = trainer.update(z)
            n = turn + 1
            stats.update(
                turn=n,
                active=active,
                older=older,
                elapsed=round(monotonic() - timer, 3),
                totals=z["result"].sum(0).tolist(),
                misses=sum(int(r["misses"]) for r in results),
            )
            if not np.isfinite(stats["kl"]) or not np.isfinite(stats["std"]):
                raise ValueError("Nonfinite update")
            print(
                n,
                stats["elapsed"],
                stats["n"],
                stats["misses"],
                round(stats["kl"], 4),
                np.round(stats["act"], 2),
                round(stats["explained"], 3),
                flush=True,
            )
            path = a.dest / f"policy-{n:04d}.npz"
            with (a.dest / f"metrics-{n:04d}-{index_offset:02d}.json").open("x") as f:
                json.dump(stats, f, allow_nan=False)
            save(path, trainer.net, {**settings, "trained": n})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="mode", required=True)
    sub = s.add_parser("worker")
    sub.add_argument("config", type=Path)
    u = s.add_parser("train")
    for name in ("brain", "wrist", "parent", "dest"):
        u.add_argument(name, type=Path)
    u.add_argument("source", nargs="+", type=Path)
    for k, v in (("workers", 4), ("steps", 72), ("batch", 96), ("turns", 200), ("seed", 908021)):
        u.add_argument("--" + k, type=int, default=v)
    u.add_argument("--discount", type=float, default=0.91)
    u.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    u.add_argument("--python", type=Path)
    u.add_argument(
        "--warm", type=Path, help="Initial policy only. Both optimizers and critic start fresh."
    )
    u.add_argument("--credit", choices=("poke", "finish", "hunt"), default="poke")
    u.add_argument(
        "--limit",
        type=int,
        help="Allow resizing between updates using a 'rinks' count in the output directory.",
    )
    u.add_argument(
        "--resume", action="store_true", help="Warm restart policy with a fresh critic and optimizer."
    )
    a = p.parse_args()
    if a.mode == "worker":
        worker(a.config)
    else:
        learn(a)
