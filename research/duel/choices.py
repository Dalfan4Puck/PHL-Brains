"""Ask the fitted rink what a different touch from the same position might buy us.
Only practice frames are accepted. Actual matches never import or run this code.
"""

from pathlib import Path
import argparse
import time
import numpy as np
import torch
from . import actor, mind, data, arcs
from research.mentor import student

from .adjust import OPTIONS, features


def load_batch(path, reader, device, horizon, skate=False, previous=False, *, open_ice=False):
    with np.load(path, allow_pickle=False) as z:
        q = data.collate(z)
        b, f, aim = z["rig"], z["disk"], z["aim"]
        ids = z["cuts"][::2] // 2
    if np.any(q["row"][:, 0] % 8 == 0):
        raise ValueError("No held games")
    if not (
        np.isfinite(b).all()
        and np.isfinite(f).all()
        and np.isfinite(aim).all()
        and abs(f[:, 4:10]).max() < 2e3
        and abs(b[:, :, :17]).max() < 2e3
    ):
        raise ValueError("Invalid simulation input")
    o = data.expand(q["view"])
    one, three = mind.past(o, 1), mind.past(o, 3)
    model, mu, sd, _ = reader
    x = mind.perception(o, one, three)
    y = model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device))[0]
    pred = mind.summary(y).cpu().numpy()
    actual = q["controls"][:, :, 1]
    prior = mind.past(actual, 1)
    prior[:, 0, :5] = 0
    prior[:, 0, 5:] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
    # Include the loose fraction after a challenge and places where neither
    # player has got a clean first touch. Keep both skaters when in range.
    ready = (o[:, :, 17] < 6.3) & (o[:, :, 89] < 7.8)
    if skate:
        ready = (
            (o[:, :, 17] < 11)
            & (o[:, :, 82] < 12)
            & ((q["owner"] > 0) | (pred[..., 1:3].max(-1) > 0.72))
        )
    if open_ice:
        # Keep skating carries after opening up a gap to the other blade.
        ready = o[:, :, 17] < 3.4
    ready &= np.arange(o.shape[1]) + horizon < q["valid"].sum(1)[:, None]
    rows, t = np.nonzero(ready)
    seat = rows % 2
    ix = ids[rows // 2] + t
    me = o[rows, t]
    a = actor.scene(me, one[rows, t], three[rows, t], pred[rows, t], prior[rows, t])
    request = actual[rows, t]
    current = a if skate else features(a, me, prior[rows, t], request)
    k = t[:, None] + np.arange(horizon)
    alts = actual[(rows[:, None] // 2 * 2)[:, :, None] + np.arange(2), k[:, :, None]]
    truth = q["owner"][rows[:, None], k + 1]
    # At these frames no teams or camera frames have been mirrored yet.
    if not np.allclose(f[ix, 4:7][:, 1], me[:, 18], atol=1.0e-5):
        raise ValueError("Missing frame")
    targets = f[ix[:, None] + np.arange(1, horizon + 1), 4:7]
    return dict(
        rig=b[ix],
        disk=f[ix],
        aim=aim[ix],
        keys=alts,
        tick=t,
        seat=seat,
        who=q["owner"][rows, t],
        x=current,
        truth=truth,
        truthX=targets,
        raw=me,
        **({"prior": prior[rows, t, 5:8]} if previous else {}),
        route=q["row"][rows],
        pred=pred[rows, t],
    )


def expand(t, n):
    return t.repeat_interleave(n, dim=0)


def branch(machine, d, clock, horizon):
    device = d["x"].device
    choice = torch.as_tensor(OPTIONS, device=device)
    n = len(choice)
    count = len(d["rig"])

    def ext(k):
        return expand(d[k], n)

    source = ext("rig")
    disk = ext("disk")
    aim = ext("aim")
    keys = ext("keys")
    machine.reset(source, disk, aim)
    ids = torch.arange(len(source), device=device)
    seat = ext("seat")
    own = seat * 5
    opp = 5 - own
    mirror = source[ids, own, 1]
    side = 1 - 2 * seat
    move = choice.repeat(count, 1).clone()
    move[:, 1] *= mirror
    old = aim[ids, own]
    low = move.new_tensor([-25.0, -92.5])
    high = move.new_tensor([80.0, 92.5])
    limit = move.new_tensor([11.5, 17.0])
    last = ext("who")
    has = last == 1
    had = last == 2
    # True initial ownership is used by the training judge only.
    age = torch.where(last > 0, 4, 100)
    us = source[ids, own, 4:7:2]
    them = source[ids, opp, 4:7:2]
    net = torch.stack((torch.zeros_like(mirror), -side * 40.0), -1)
    direction = torch.nn.functional.normalize(net - them, dim=-1)
    behind = (((them - us) * direction).sum(-1) - 0.2).clamp(0, 1)
    toward = (source[ids, opp, 11:14:2] * direction).sum(-1)
    danger = behind * (0.28 + toward / 6).clamp(0.25, 1)
    contact = torch.zeros_like(has)
    results = []
    for k in range(horizon):
        order = keys[:, k].clone()
        w = min(1.0, (k + 1) / 3.0, max(0.0, (horizon - k - 1) / 4.0))
        target = order[ids, seat, 6:8] + w * move
        wish = torch.clamp(old + (target - old).clamp(-limit, limit), low, high)
        order[ids, seat, 6:8] = wish
        old = wish
        env = machine.run(order, clock + k)
        puck = env.x
        gap = (env.tip[ids, own] - puck).norm(dim=1)
        far = (env.tip[ids, opp] - puck).norm(dim=1)
        du = (env.place[ids, 2:4, own] - env.v[:, ::2]).norm(dim=1)
        dv = (env.place[ids, 2:4, opp] - env.v[:, ::2]).norm(dim=1)
        mine = env.touch[ids, own] > 0.003
        rival = env.touch[ids, opp] > 0.003
        other = (env.touch[:, 4] > 0.003) | (env.touch[:, 9] > 0.003)
        new = mine | rival | other
        has = torch.where(new, mine & ~(rival | other), has)
        had = torch.where(new, rival & ~(mine | other), had)
        age = torch.where(new, 0, age + arcs.TIMING[(clock + k) % 3])
        held = (age <= 30) & (puck[:, 1] < 0.50)
        kept = held & has & (gap < 0.88) & (du < 8)
        lost = held & had & (far < 0.88) & (dv < 8)
        contact = contact | mine
        travel = ((puck[:, ::2] - disk[:, 4:7:2]) * (-direction)).sum(-1)
        detach = (far - 0.52).clamp(0, 1)
        # A backcheck needs a genuine interruption. Carrying it out earns
        # more than a clear, and a deflection toward our net is less valuable.
        secure = kept * (0.86 + 0.18 * detach + 0.10 * (1 - du / 6).clamp(0, 1))
        protect = (gap / 0.64).square().neg().exp() * (1 - du / 10).clamp(0, 1)
        attack = (
            secure - 0.96 * lost + 0.22 * protect - 0.17 * (1 - detach) + 0.05 * travel.clamp(-1.0, 1.0)
        )
        outlet = (0.64 - 0.4 * ((env.v[:, ::2] * direction).sum(-1) / 6).clamp(-1.0, 1.0)).clamp(0, 1)
        clear = contact * detach * ~lost * (0.32 + 0.45 * danger) * outlet
        deny = (1 - detach) * (1 - dv / 11).clamp(0, 1)
        guard = (
            1.24 * secure
            + clear
            + 0.17 * protect
            - 0.74 * lost
            - 0.28 * deny
            + 0.10 * mine
            + 0.07 * travel.clamp(-1, 1)
        )
        value = torch.where(last == 1, attack, guard) + 2.1 * env.goal * side
        # An aim that avoids a dangerous loose puck still has to be playable.
        value = value - 0.02 * (puck[:, 1] > 0.8)
        results.append(
            (
                value.reshape(count, n),
                kept[::n].long() + 2 * lost[::n].long(),
                (puck[::n] - d["truthX"][:, k]).norm(dim=1),
            )
        )
    y = torch.stack([q[0] for q in results], 1)
    proxy = torch.stack([q[1] for q in results], 1)
    error = torch.stack([q[2] for q in results], 1)
    return y, proxy, error


@torch.inference_mode()
def build(args):
    t0 = time.perf_counter()
    files = sorted(args.source.glob("ice-*/link-*.npz"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise ValueError("No captured training shifts")
    reader = mind.load(args.reader)
    reader[0].to(args.device)
    samples = [load_batch(p, reader, args.device, args.horizon) for p in files]
    q = {k: np.concatenate([b[k] for b in samples]) for k in samples[0]}
    del samples
    print("starts", len(files), "decisions", len(q["x"]), flush=True)
    take = args.batch
    machine = arcs.Steps(take * len(OPTIONS), args.device, not args.no_graph)
    out = []
    for clk in range(3):
        idx = np.flatnonzero(q["tick"] % 3 == clk)
        for i in range(0, len(idx), take):
            used = idx[i : i + take]
            pad = np.resize(used, take)
            b = {
                k: torch.as_tensor(q[k][pad], device=args.device)
                for k in ("rig", "disk", "aim", "keys", "seat", "who", "x", "truthX")
            }
            preds = branch(machine, b, clk, args.horizon)
            values = [v[: len(used)].cpu().numpy() for v in preds]
            if any(not np.isfinite(v).all() for v in values):
                raise ValueError("Bad counterfactual")
            out.append((used, *values))
            if (len(out) - 1) % 20 == 0:
                print(clk, i, round(time.perf_counter() - t0, 2), flush=True)
    indices, reward, owner, error = (np.concatenate(c) for c in zip(*out))
    output = {k: q[k][indices] for k in ("x", "route", "who", "raw", "tick", "truth", "pred")}
    output.update(reward=reward, proxy=owner, error=error, options=OPTIONS)
    truth = output["truth"]
    print(
        "owner",
        np.bincount(output["who"]),
        "error",
        np.median(error, axis=0).round(3),
        "agreement",
        (truth == owner).mean(0).round(3),
        round(time.perf_counter() - t0, 1),
        flush=True,
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for attr in ("reader", "source", "dest"):
        p.add_argument(attr, type=Path)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int)
    build(p.parse_args())
