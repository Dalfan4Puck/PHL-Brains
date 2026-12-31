"""Does the controller respond to the actual puck? Pair a deflection with replay of the other direction."""

from pathlib import Path
from argparse import ArgumentParser
from collections import Counter
from types import SimpleNamespace
from hashlib import sha256
import numpy as np
import json
from phl_brains.ctu import geometry, score, protocol
from research.flight.local import open_ice
from .play import NIGHT3

ROLES = np.array([1] + [0] * 9)
KICKS = (-2.0, 2.0)
FIELDS = ("f", "spin", "b", "extra")


def offers(path):
    with np.load(path, allow_pickle=False) as d:
        pose, puck, ids = d["body"][:, -1], d["puck"], d["coords"]
    gap = np.linalg.norm(geometry.blade(pose)[0] - puck[:, :3], axis=1)
    for n in range(41, 49):
        eligible = (ids[:, 0] == n) & (gap > 0.65) & (gap < 1.6) & (puck[:, 1] < 0.16)
        selected = np.random.default_rng(6102 + n).choice(
            np.flatnonzero(eligible), size=3, replace=False
        )
        for i in selected:
            body = np.zeros((10, 48), "f")
            body[0] = pose[i]
            yield f"G{n:03d}-{ids[i, 1]}-{ids[i, 2]}", body, puck[i]


def trial(ice, body, puck, delta, actor=None, copy=None):
    f = np.zeros(12, "f")
    f[4:10] = puck
    side = geometry.body_axes(body[:1])[0][0] * body[0, 1]
    f[[7, 9]] += side * delta
    pose = ice.begin(f, body, np.array([0, 0, 0, 1, 0, 0, 0], "f"))
    frames = [pose]
    raw = []
    actions = []
    for i in range(60):
        if copy is None:
            from research.teamplay import observe, checked

            obs, roles = observe(pose.b, pose.b, pose.f[4:10], ROLES, 0, i, 60)
            cmd = pose.hold()
            cmd[0, :8] = checked(actor.step(obs, roles), roles)[0]
        else:
            cmd = copy[i]
        n = protocol.timing(i)
        actions.append(np.frombuffer(ice.pack(n, cmd), "<f4").reshape(10, 12))
        pose, t = ice.interval(n, cmd, {})
        frames.append(pose)
        raw.append(t)
        if pose.f[11]:
            break
    t = np.concatenate(raw)
    return dict(
        ticks=t,
        commands=np.stack(actions),
        wrists=np.zeros((len(t), 10, 4), "f"),
        **{k: np.stack([getattr(v, k) for v in frames]) for k in FIELDS},
    )


def measure(d):
    t = d["ticks"]
    st, h = score.samples([SimpleNamespace(f=f, b=b) for f, b in zip(d["f"], d["b"], strict=True)], t)
    own = score.custody(t[:, 4:10], st, h) == 0
    hit = (h[:, 0, 0] > 0.5) & (h[:, 0, 1] > 0.003) & own
    first = int(np.flatnonzero(hit)[0]) if hit.any() else len(t)
    hold = int(np.argmax(np.r_[~own[first:], True]))
    fast = np.linalg.norm(st[:, 0][:, [11, 13]], axis=1) >= 4.0
    return dict(
        hit=int(hit.any()),
        hold=int(hold >= 50),
        duration=hold,
        first=first,
        control=int(own.sum()),
        moving=int((own & fast).sum()),
    )


def verify(rows):
    left, right = rows[:2]
    for k in ("b", "extra", "spin"):
        if not np.array_equal(left[k][0], right[k][0]):
            raise ValueError(f"Different initial {k}")
    if not np.array_equal(np.delete(left["f"][0], [7, 9]), np.delete(right["f"][0], [7, 9])):
        raise ValueError("Other opening changes")
    if abs(np.linalg.norm((left["f"][0] - right["f"][0])[[7, 9]]) - 4.0) > 0.0001:
        raise ValueError("Unexpected puck change")
    for correct, other, swap in [(left, right, rows[2]), (right, left, rows[3])]:
        if not all(np.array_equal(correct[k][0], swap[k][0]) for k in FIELDS):
            raise ValueError("Changed start")
        commands = swap["commands"]
        if not np.array_equal(commands, other["commands"][: len(commands)]):
            raise ValueError("Different commands")
        if len(commands) != 60 and not swap["f"][-1, 11]:
            raise ValueError("Early stop")
        changed = np.flatnonzero(
            (
                commands[: min(len(commands), len(correct["commands"]))]
                != correct["commands"][: len(commands)]
            ).any((1, 2))
        )
        n = (
            sum(protocol.timing(i) for i in range(int(changed[0])))
            if len(changed)
            else len(swap["ticks"])
        )
        if not np.array_equal(swap["ticks"][:n], correct["ticks"][:n]):
            raise ValueError("Physics changed before actions")
    return dict(
        firstChanged=int(np.any(left["commands"][0, 0, 5:8] != right["commands"][0, 0, 5:8])),
        yaw=float(right["commands"][0, 0, 7] - left["commands"][0, 0, 7]),
    )


def recount(root):
    pairs = {}
    totals = [Counter(), Counter()]
    matrix = np.zeros((2, 2), int)
    for entry in sorted(root.glob("G*-*-*")):
        with_files = []
        for label in ["left", "right", "swap-left", "swap-right"]:
            with np.load(entry / (label + ".npz"), allow_pickle=False) as f:
                with_files.append(dict(f))
        comparisons = verify(with_files)
        scores = [measure(d) for d in with_files]
        for j, stats in enumerate(scores):
            totals[j // 2].update(stats)
        for j in range(2):
            matrix[scores[j + 2]["hold"], scores[j]["hold"]] += 1
        pairs[entry.name] = {**comparisons, "runs": scores}
    if len(pairs) != 24:
        raise ValueError("Need all 24 pairs")
    print(
        "Changed first wrist requests", sum(x["firstChanged"] for x in pairs.values()), "of", len(pairs)
    )
    print("Live and swapped", totals, "hold counts", matrix.tolist())
    return pairs


def play(args):
    import torch
    from research.brain import net
    from .student import load
    from .opposed import skates

    torch.set_num_threads(1)
    if sha256(args.brain.read_bytes()).hexdigest() != NIGHT3:
        raise ValueError("Expected Night 3")
    brain = net.load(args.brain)
    wrist = load(args.wrist) if args.wrist else None
    if not 0 <= args.shard < args.parts:
        raise ValueError("Invalid shard")
    for j, (name, body, puck) in enumerate(offers(args.offers)):
        if j % args.parts != args.shard:
            continue
        out = args.root / name
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, label in enumerate(["left", "right", "swap-left", "swap-right"]):
            target = out / (label + ".npz")
            if target.exists():
                with np.load(target, allow_pickle=False) as q:
                    rows.append(dict(q))
                continue
            actor = skates(brain, wrist, 39102 + j) if i < 2 else None
            other = rows[3 - i]["commands"] if i >= 2 else None
            if other is not None and len(other) < 60:
                raise ValueError("Paired replay needs a full shift")
            with open_ice(out / (label + "-" + str(len(list(out.glob(label + "-*")))))) as ice:
                tape = trial(ice, body, puck, KICKS[i % 2], actor, other)
            rows.append(tape)
            with target.open("xb") as f:
                np.savez_compressed(f, **tape)
        print(name, verify(rows), [measure(d)["hold"] for d in rows], flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--offers", type=Path)
    p.add_argument("--brain", type=Path)
    p.add_argument("--wrist", type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.brain:
        if not args.offers:
            p.error("Supply G041–048 offers")
        play(args)
    else:
        pairs = recount(args.root)
        if args.report:
            with args.report.open("x", encoding="utf8") as f:
                json.dump(pairs, f, indent=2)


if __name__ == "__main__":
    main()
