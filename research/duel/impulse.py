"""Fit short wrist interventions on paired CTU responses, independent of the possession reader."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.mentor import student
from . import gesture, mind, motion, rating, reach, run, tip

COUNT = 7
STEPS = 1560
THRESHOLD = 0.076
PENALTY = 0.32


def geometry(o):
    """Estimated rival pose and approach in our current local frame."""
    body, blade, velocity = mind.relative(o)
    axis = o[:, 33:35] - body
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(0.1)
    h = student.flip(o[:, 10])[:, :2]
    gap = blade - o[:, 15:17]
    shift = o[:, 15:17] - o[:, 24:26]
    drift = o[:, 19:21] - velocity
    in_motion = o[:, 19:21] - o[:, 27:29]
    d = np.sum(body * axis, axis=1)
    pace = np.sum(velocity * axis, axis=1)
    later = np.sum((velocity - o[:, 3:5]) * axis, axis=1)
    powers = [d, pace, d + 0.16 * later, axis * h, gap * h, drift * h, shift * h, in_motion * h]
    for v, r in [(shift, in_motion), (gap, -drift)]:
        meet = np.clip(-np.sum(v * r, 1) / (0.1 + (r * r).sum(1)), 0, 0.35)
        miss = v + meet[:, None] * r
        powers.extend([meet, miss * h, np.linalg.norm(miss, axis=1)])
    return np.column_stack(powers).astype("f")


@torch.inference_mode()
def features(o, prior, request, phase, response):
    """All 16 requests at the current decision. Never use the recorded follow-up."""
    n = len(o)
    flip = student.flip(o[:, 10])
    options = gesture.choices(prior, o[:, 10], request[:, 5:8])
    first = np.repeat(request[:, None], len(gesture.ACTIONS), axis=1)
    first[:, :, 5:8] = options[:, :, 0]
    raw = motion.sensors(o, prior, phase)
    u = motion.command(o[:, None], prior[:, None], first)
    net, (xm, xs, um, us, ym, ys), _ = response
    device = next(net.parameters()).device

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    x = tensor((raw - xm) / xs).clamp(-7, 7)
    keys = tensor((u - um) / us).clamp(-7, 7)
    y = net(x.repeat_interleave(len(gesture.ACTIONS), 0), keys.flatten(0, 1))
    path = (
        y.reshape(n, len(gesture.ACTIONS), 3, 6) * tensor(ys)
        + tensor(ym)
        + tensor(motion.reference(o, phase))[:, None]
    )
    blade = path[..., :3]
    gap = blade - path[..., 3:]
    rival = mind.relative(o)
    edge = (
        rival[1][:, None] + rival[2][:, None] * np.asarray([0.033, 0.067, 0.1], "f")[None, :, None]
    ) * flip[:, None, :2]
    other = blade[..., :2] - tensor(edge)[:, None]
    old = tensor(np.column_stack([(o[:, 24:26] - o[:, 15:17]) * flip[:, :2], o[:, 26] - o[:, 18]]))
    prev = torch.cat([old[:, None, None].expand(-1, len(gesture.ACTIONS), 1, -1), gap[:, :, :-1]], dim=2)
    travel = gap - prev
    when = ((-prev * travel).sum(-1, True) / (travel.square().sum(-1, True) + 1e-5)).clamp(0, 1)
    closest = prev + when * travel
    dist = torch.linalg.vector_norm(closest, dim=-1)
    cue = torch.exp(-((dist - 0.13).clamp_min(0) / 0.16).square())
    body = torch.cat([gap, travel, closest, other, cue[..., None] * travel, blade[..., 2:]], dim=-1)
    keys = torch.cat(
        [
            tensor(u),
            tensor((options[:, :, 1] - options[:, :, 0]) * flip[:, None]),
            tensor((options[:, :, 1] - prior[:, None]) * flip[:, None]),
            tensor(motion.wrist_map(options[:, :, 1] * flip[:, None])),
            torch.eye(len(gesture.ACTIONS), device=device)[None].expand(n, -1, -1),
            body.flatten(2),
            (body - body[:, :1]).flatten(2),
            dist,
            cue,
            (cue - cue[:, :1]),
            when.squeeze(-1),
        ],
        dim=-1,
    )
    return tensor(np.column_stack([raw, geometry(o)])), keys


def targets(v, who, late):
    """A successful takeaway always outranks a clearance on an otherwise equal play."""
    d = {name: v[..., i] for i, name in enumerate(gesture.FIELDS)}
    margin = d["ourTime"] - d["opponentTime"]
    change = d["gainOur"] - d["gainRival"]
    hold = d["ourCarry"]
    clear = d["safeLoose"] * (hold == 0)
    attack = (who == 1)[:, None]
    possession = 1.55 * margin + 0.82 * change + 0.60 * d["movingTime"] + 0.49 * d["best"]
    steal = 1.43 * hold + 0.50 * d["first"] + (0.30 + 0.95 * late[:, None]) * clear
    keep = 0.55 * d["follow"] + 0.45 * d["gainOur"] - 0.35 * d["battle"]
    risk = 0.72 * d["threat"] + 0.32 * d["bad"] + 0.16 * d["continuous"]
    value = possession + np.where(attack, keep, steal) + 6.0 * d["ended"] - risk
    notes = [
        value,
        margin,
        change,
        hold,
        clear,
        d["first"],
        d["follow"],
        d["ownHit"],
        d["threat"],
        d["movingTime"],
    ]
    for k in (7, 15, 30):
        notes.extend(
            [
                d[f"{k}.solo"],
                d[f"{k}.joint"],
                d[f"{k}.out"].clip(-3, 3),
                d[f"{k}.puckSpeed"].clip(0, 25) / 12,
            ]
        )
    y = np.stack(notes, axis=-1).astype("f")
    return y - y[:, :1]


def grade(v, choice, mask):
    rows = np.flatnonzero(mask)
    chosen = choice[rows]
    a = v[rows, 0]
    b = v[rows, chosen]

    def measure(z):
        d = {name: z[:, i] for i, name in enumerate(gesture.FIELDS)}
        take = np.maximum(d["safeLoose"], d["ourCarry"])
        return dict(
            combined=float(take.sum()),
            clear=float(d["safeLoose"].sum()),
            recover=float(d["ourCarry"].sum()),
            direct=float(d["first"].sum()),
            touch=float(d["ownHit"].sum()),
            own=float(d["ourTime"].sum(dtype=float)),
            opposing=float(d["opponentTime"].sum(dtype=float)),
            moving=float(d["movingTime"].sum(dtype=float)),
            margin=float((d["ourTime"] - d["opponentTime"]).sum(dtype=float)),
            against=int((d["ended"] < 0).sum()),
            goals=int((d["ended"] > 0).sum()),
        )

    left, right = measure(a), measure(b)
    m = np.maximum(
        v[rows, :, gesture.FIELDS.index("safeLoose")], v[rows, :, gesture.FIELDS.index("ourCarry")]
    )
    diff = m[np.arange(len(chosen)), chosen] - m[:, 0]
    return dict(
        plays=len(rows),
        changed=int(np.count_nonzero(chosen)),
        before=left,
        after=right,
        delta={k: right[k] - left[k] for k in left},
        available=int(m.max(1).sum()),
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def qualify(stats):
    late, defence, carry = (stats[k]["delta"] for k in ("behind", "defend", "carry"))
    return dict(
        defend=bool(
            late["combined"] > 0
            and min(late["recover"], late["clear"], late["moving"]) >= -1e-6
            and late["margin"] > 1e-6
            and defence["margin"] >= -1e-6
            and max(late["against"], defence["against"]) <= 0
        ),
        carry=bool(min(carry["moving"], carry["margin"]) > 1e-6 and carry["against"] <= 0),
    )


def fit(args):
    if args.model.exists() or args.report.exists():
        raise FileExistsError("Supply new output names")
    torch.set_num_threads(1)
    q, ids, v, g, who, late, info = tip.gather(args.source, args.root)
    response = reach.load_motion(args.motion, args.device)
    print("Contests", info, flush=True)
    rows = []
    for start in range(0, len(ids), 192):
        j = ids[start : start + 192]
        request = q["keys"][j, 0, q["seat"][j]]
        # These physical interventions were all replayed from phase zero.
        rows.append(features(q["raw"][j], q["prior"][j], request, np.zeros(len(j), int), response))
    x, u = [torch.cat(z) for z in zip(*rows)]
    if not torch.isfinite(x).all() or not torch.isfinite(u).all():
        raise ValueError("Nonfinite inputs")
    game = torch.as_tensor(g.astype("i8"), device=args.device)
    check = g % 7 == 0
    if not check.any() or check.all():
        raise ValueError("Need both groups of source games")
    y = torch.as_tensor(targets(v, who, late), device=args.device)
    # Include every unchanged action on a sampled play. Extra practice on
    # consequential contacts and behind-the-carrier recoveries.
    weight = 0.30 + (y[..., 0].abs().amax(1) > 0.08).float()
    weight += 0.9 * torch.as_tensor(late, device=args.device).float()
    weight += 1.0 * (y[..., 3:5].abs().amax((1, 2)) > 0.3).float()
    lesson = rating.Lesson(x, u, y, game, game % 7 != 0, args.seed)
    lesson.fit(COUNT, STEPS, weight)
    with torch.no_grad():
        score = lesson.rate()
        score = score - score[:, :, :1]
        decision, _ = rating.choices(score, THRESHOLD, PENALTY)
        choice = decision.cpu().numpy()
    stats = {
        k: grade(v, choice, mask & check)
        for k, mask in (("carry", who == 1), ("defend", who == 2), ("behind", late))
    }
    enabled = qualify(stats)
    config = dict(
        seed=args.seed,
        config=lesson.config,
        count=COUNT,
        steps=STEPS,
        threshold=THRESHOLD,
        penalty=PENALTY,
        source=run.digest(args.source),
        response=run.digest(args.motion),
        fit=int((~check).sum()),
        check=int(check.sum()),
        enabled=enabled,
        format="impulse-1",
    )
    for k, r in stats.items():
        print(
            k,
            r["plays"],
            r["changed"],
            r["gains"],
            r["losses"],
            {m: round(t, 3) for m, t in r["delta"].items()},
            flush=True,
        )
    print("Eligible", enabled, flush=True)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(dict(cfg=config, inputs=info, check=stats), f, indent=2, allow_nan=False)
    if any(enabled.values()):
        with args.model.open("xb") as f:
            np.savez_compressed(
                f,
                **lesson.pack("impact"),
                cfg=np.frombuffer(json.dumps(config, sort_keys=True).encode(), "u1"),
            )


def read(f, cfg):
    if cfg.get("format") != "impulse-1" or not cfg["carry"] or cfg["contest"]:
        raise ValueError("Only the carrier passed the impulse check")
    response = motion.read(f, cfg["forward"])
    decide = rating.unpack(f, "impact", cfg)

    @torch.inference_mode()
    def select(o, prior, order, belief, rival, phase):
        state, keys = features(o, prior, order, np.array([phase]), response)
        choice, value = decide(state.numpy(), keys.numpy())
        return int(choice[0]), float(value[0])

    return select, cfg


class Grip(tip.Grip):
    """Use the carrier's existing possession estimate and the normal delayed rival."""

    def reset(self):
        super().reset()
        self.clock = 0

    def act(self, o, prior, order, belief, tracker):
        from types import SimpleNamespace

        self.clock += 1
        gap = mind.relative(o)[1] - o[:, 15:17]
        estimate = SimpleNamespace(blade=gap, n=self.clock)
        return super().act(o, prior, order, belief, estimate)


def equip(parent, learner, response, out):
    import io
    from . import actor

    with np.load(parent, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    if set(cfg).difference(
        {"format", "meta", "motor", "native", "paths", "read", "reader", "ready", "steering"}
    ):
        raise ValueError("Need an ordinary Switch or Evade player")
    with np.load(learner, allow_pickle=False) as f:
        spec = json.loads(f["cfg"].tobytes())
        if (
            not spec["enabled"]["carry"]
            or spec["response"] != run.digest(response)
            or spec["format"] != "impulse-1"
            or spec["check"] != 927
        ):
            raise ValueError("Incomplete practice or wrong motion forecast")
        data.update({k: f[k] for k in f if k.startswith("impact.")})
    with np.load(response, allow_pickle=False) as f:
        forward = json.loads(f["motioncfg"].tobytes())
        data.update({k: f[k] for k in f if k.startswith("motion.")})
    cfg["impulse"] = dict(
        spec, carry=True, contest=False, forward=forward, parent=run.digest(parent), centered=True
    )
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    actor.load(io.BytesIO(buf.getvalue()))
    with out.open("xb") as f:
        f.write(buf.getvalue())
    print(out.name, run.digest(out))


def cli():
    import sys

    if sys.argv[1:2] == ["equip"]:
        p = argparse.ArgumentParser(description="Equip pressure handling on the winning seat only")
        for k in ("parent", "learner", "response", "out"):
            p.add_argument(k, type=Path)
        return equip(**vars(p.parse_args(sys.argv[2:])))
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "motion", "model", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=394217)
    fit(p.parse_args())


if __name__ == "__main__":
    cli()
