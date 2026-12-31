"""Practice skating into the path of the carrier from a deficit.

The coach gets a privileged line of sight to real practice futures. It compares
short route plans with an independently fitted motion model. The skater sees
only current and past legal inputs and learns the first choice. No planned
sequence runs in a match.
"""

from pathlib import Path
import argparse
import numpy as np
import torch
from . import data, mind, actor, stride
from research.mentor import student

# Make two changes of direction possible in the first 0.8 s. At longer
# horizons allow different continuations per position, like a beam search.
COUNT = 7
DURATION = stride.SECONDS
ACTIONS = actor.ACTIONS[[0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 15, 17]]


def tracks(q, reader, dev):
    """Present puck and true opponent *future* for training. Inputs use the delayed view."""
    o = data.expand(q["view"])
    cmd = q["controls"][:, :, 1]
    old = mind.past(cmd, 1)
    old[:, 0, :5] = 0
    old[:, 0, 5:] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
    single = mind.past(o, 1)
    triple = mind.past(o, 3)
    model, mu, sd, _ = reader
    x = mind.perception(o, single, triple)
    y = mind.summary(model(torch.as_tensor(((x - mu) / sd).clip(-6, 6), device=dev))[0]).cpu().numpy()
    g = q["row"][:, 0]
    if not np.isin(g, range(1, 41)).all() or (g[::2] != g[1::2]).any():
        raise ValueError("Unpaired or wrong games")
    valid = q["valid"]
    owner = q["owner"]
    nt = np.arange(len(g)) ^ 1
    # Exact labels for whether the rival has pulled ahead. Keep near misses.
    delta = -o[nt, :, 11:13] - o[:, :, 11:13]
    axis = np.array([0.0, -40.25924], "f") + o[nt, :, 11:13]
    axis = axis / mind.norm(axis).clip(0.1)
    their = o[nt]
    a, b = their[:, :, 13], their[:, :, 14]
    vr, vf = their[:, :, 3], their[:, :, 4]
    vel = np.stack([a * vf - b * vr, -a * vr - b * vf], -1)
    lead = (axis * delta).sum(-1)
    toward = (axis * vel).sum(-1)
    late = (lead > 0.65) & (toward > 2.7)
    useful = (owner == 2) | (y[:, :, 2] > 0.30)
    clock = np.arange(o.shape[1])[None, :]
    mask = useful & (o[:, :, 17] < 14) & (o[:, :, 82] < 15) & valid & (g[:, None] % 8 != 0)
    # Retain every third decision on easy plays. Do not use the game number
    # or the decision index as an explanatory feature.
    mask &= ((clock % 3) == 0) | ((lead > -0.45) & (toward > 1.65))
    i, t = np.nonzero(mask)
    cur = o[i, t]
    h = cur[:, 10]
    ex, ez = cur[:, 13], cur[:, 14]

    def project(delta):
        a, b = delta.transpose(2, 0, 1)
        return np.stack(
            [(ez[:, None] * a + ex[:, None] * b) * h[:, None], ez[:, None] * b - ex[:, None] * a], -1
        )

    length = valid[i].sum(1) - t - 1
    steps = stride.STRIDE * np.arange(1, COUNT + 1)
    after = t[:, None] + np.minimum(steps, length[:, None])
    their = -o[i[:, None] ^ 1, after, 11:13]
    us = cur[:, None, 11:13]
    body = project(their - us)
    me = o[i[:, None], after]
    f = me[..., 14]
    r = me[..., 13]
    right = me[..., 15]
    ahead = me[..., 16]
    puck = me[..., 11:13] + np.stack([f * right - r * ahead, r * right + f * ahead], -1)
    disk = project(puck - us)
    at = o[i, t]

    def local(v):
        return np.column_stack([v[:, 0] * h, v[:, 1]])

    foe = project(vel[i, t, None, :])[:, 0]
    now = local(cur[:, 15:17])
    theirs = local(cur[:, 19:21])
    ray = local(cur[:, 33:35]) - now
    lane = ray / mind.norm(ray).clip(0.2)
    expected = 0.78 * foe + 0.22 * theirs
    path = 0.81 * expected + 0.19 * lane * mind.norm(expected)
    # Reduce dependence on the particular way the other player reacted
    # after the intervention. Extrapolate beyond the end of a short clip.
    dt = (steps[None, :, None] / 30).astype("f")
    span = (np.minimum(length[:, None], steps)[:, :, None] / 30).astype("f")
    front = project(delta[i, t, None])[:, 0]
    trail = disk - now[:, None] - span * path[:, None]
    probe = body - front[:, None] - span * foe[:, None]
    disk = now[:, None] + dt * path[:, None] + 0.76 * trail.clip(-4, 4)
    body = front[:, None] + dt * foe[:, None] + 0.77 * probe.clip(-4, 4)
    good = q["touch"][i, t, 3]
    features = actor.scene(at, single[i, t], triple[i, t], y[i, t], old[i, t])
    turn = actor.turnrate(at, single[i, t], triple[i, t])[:, 0] * h
    info = np.column_stack((g[i], late[i, t], lead[i, t], toward[i, t], length, good))
    return features, at, turn, disk, body, info.astype("f")


def score_routes(net, o, spin, disk, body, beam=3):
    """Score by reaching the blade from the goal side, not just by body distance."""
    actions = torch.as_tensor(ACTIONS, device=o.device)
    n, m = len(o), len(actions)

    def col(x):
        return x[:, None, None]

    def feature(i):
        return col(o[:, i])

    hand = feature(10)
    gx, gz = feature(33) * hand, feature(34)
    nx, nz = feature(37) * hand, feature(38)
    wall = feature(36)
    z = torch.zeros_like(hand)
    vr, vf, rate = feature(3) * hand, feature(4), col(spin)
    bar, dash, slide = feature(5), feature(6), feature(7)
    x = a = cost = found = turn = z
    initial = actions[None, :, None, :].expand(n, m, 1, 5)
    shape = (n, m, 1)
    for k in range(COUNT):
        if k == 0:
            act = initial

            def more(v):
                return v.expand(shape)
        else:
            size = shape
            act = actions[None, None, None].expand(*size, m, 5).flatten(2, 3)

            def more(v):
                return v[..., None].expand(*size, m).flatten(2, 3)

        x, z, a, vr, vf, rate, bar, dash, slide, cost, found, turn = map(
            more, (x, z, a, vr, vf, rate, bar, dash, slide, cost, found, turn)
        )
        strafe, _, want, pivot, stop = act.unbind(-1)
        controls = act[..., None, :].expand(*act.shape[:-1], 4, 5)
        model_input = stride.parameters(vr, vf, rate, bar, dash, slide, controls)
        dx, dz, dr, df, da, dt = net(model_input).unbind(-1)
        dx = dx.clamp(-0.68, 0.68) + DURATION * vr
        dz = dz.clamp(-0.74, 0.66) + DURATION * vf
        sn, cs = a.sin(), a.cos()
        x, z = x + cs * dx + sn * dz, z + cs * dz - sn * dx
        vr, vf = (vr + dr).clamp(-10, 10), (vf + df).clamp(-9.0, 12.0)
        a = a + (da + rate * DURATION).clamp(-0.88, 0.88)
        rate = (rate + dt).clamp(-3.4, 3.4)
        sn, cs = a.sin(), a.cos()
        vx, vz = cs * vr + sn * vf, cs * vf - sn * vr
        active = (want > 0.5) & (bar > torch.where(dash > 0.5, 0.0, 0.25))
        bar = (bar + DURATION * torch.where(active, -0.714, 0.1)).clamp(0, 1)
        dash = (active & (bar > 0)).to(bar)
        slide = pivot
        px, pz = col(disk[:, k, 0]), col(disk[:, k, 1])
        ox, oz = col(body[:, k, 0]), col(body[:, k, 1])
        dx, dz = px - x, pz - z
        gap = torch.hypot(dx, dz).clamp_min(0.1)
        r = dx * cs - dz * sn + 0.5
        f = dx * sn + dz * cs - 0.30
        radius = torch.hypot(r, f).clamp_min(0.05)
        miss = torch.hypot((radius - 2.13).relu(), (0.12 - f).relu())
        aim = 1.0 - f / radius
        reach = torch.exp(-2.0 * miss - 0.25 * aim - 0.56 * (0.95 - radius).relu())
        side = torch.hypot(ox - x, oz - z)
        blocked = (1.48 - side).relu()
        slow = (4.0 - vf).relu()
        along = (vx * dx + vz * dz) / gap
        # A defence that merely sprints at the puck will take itself out
        # of the play. Keep the inside return route when contact is too far.
        depth = torch.hypot(gx - px, gz - pz).clamp_min(0.5)
        beaten = ((gx - px) * dx + (gz - pz) * dz) / depth
        wall_risk = (x * nx + z * nz - wall + 0.78).relu()
        post = (1.84 - torch.hypot(gx - x, gz - z)).relu()
        lost = (
            0.48 * gap
            + 0.49 * miss
            + 0.19 * beaten.clamp(-2, 7)
            + 0.23 * aim
            - 0.056 * along.clamp(-5, 9)
        )
        world = 1.90 * blocked + 1.85 * wall_risk + 1.74 * post
        # A reachable poke and a follow-up at speed outweigh being closer
        # to the puck two seconds later. No reward for a body collision.
        quality = reach * (1 - 0.62 * blocked.clamp(0, 1))
        due = 0.46 + 0.12 * min(k, 4)
        change = (strafe * turn < 0).float()
        charge = (
            0.024 * strafe.abs()
            + 0.040 * pivot
            + 0.060 * stop
            + 0.07 * change
            + 0.045 * (want > 0.5) * ~active
        )
        step = due * (lost + world - 3.7 * quality + 0.055 * slow) + charge
        cost = cost + (1.0 - 0.92 * found) * step
        found = torch.maximum(found, quality)
        turn = strafe
        if k == 0:
            continue
        # Look into the next stride before discarding an arc about to turn.
        along_x = x + 0.22 * vx
        along_z = z + 0.22 * vz
        j = min(k + 1, COUNT - 1)
        future = torch.hypot(col(disk[:, j, 0]) - along_x, col(disk[:, j, 1]) - along_z)
        score = cost + 0.67 * (1.0 - found) * future if j > k else cost
        ids = score.topk(beam, dim=-1, largest=False).indices
        x, z, a, vr, vf, rate, bar, dash, slide, cost, found, turn = [
            u.gather(-1, ids) for u in (x, z, a, vr, vf, rate, bar, dash, slide, cost, found, turn)
        ]
        shape = (n, m, beam)
    return -cost.min(-1).values


@torch.inference_mode()
def examples(a):
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    net = stride.read(a.stride, a.device)
    arrays = []
    for path in a.inputs:
        with np.load(path, allow_pickle=False) as z:
            d = dict(z)
        for k in range(0, len(d["row"]), 256):
            q = {key: v[k : k + 256] for key, v in d.items()}
            arrays.append(tracks(q, reader, a.device))
        print(path.name, "total", sum(len(g[0]) for g in arrays), flush=True)
    x, o, spin, disk, body, info = [np.concatenate(b) for b in zip(*arrays)]
    use = np.flatnonzero((info[:, 2] > -0.5) & (info[:, 3] > 1.25))
    if a.limit:
        use = use[: a.limit]
    print("decisions", len(x), "plan", len(use), flush=True)
    y = np.zeros((len(x), len(ACTIONS)), "f")
    for n in range(0, len(use), a.batch):
        idx = use[n : n + a.batch]
        fields = [torch.as_tensor(v[idx], device=a.device) for v in (o, spin, disk, body)]
        y[idx] = score_routes(net, *fields).cpu().numpy()
        if n % (a.batch * 24) == 0:
            print(n, flush=True)
    ok = np.isin(np.arange(len(x)), use)
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Bad training data")
    print("best", np.bincount(y[ok].argmax(1), minlength=len(ACTIONS)), flush=True)
    with a.dest.open("xb") as f:
        np.savez_compressed(f, x=x, utility=y, info=info, mask=ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("reader", "stride", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=704)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    args = p.parse_args()
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    examples(args)
