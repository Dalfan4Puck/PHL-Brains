"""Compare a shared attack and defence policy across all three counter-moves."""

import json
import numpy as np
import torch

from . import duelnet as d, rating

C = d.COL
N = d.N


def opposite(x):
    """Get the other seat at precisely the same two choices."""
    if x.ndim < 3 or x.shape[0] % 2 or x.shape[1:3] != (N, N):
        raise ValueError("Expected both sides of each reply")
    return x.reshape(-1, 2, *x.shape[1:])[:, ::-1].swapaxes(2, 3).reshape(x.shape)


def benefit(a, b):
    """True owners and urgency are labels recorded after the intervention."""
    out = d.utility(a)
    rival = d.utility(b)
    late = a[..., C("urgent")]
    stop = np.maximum(a[..., C("emergency")], a[..., C("lateClear")])
    out[..., 0] -= 0.5 * (rival[..., 5] + 0.44 * rival[..., 6] + 0.4 * rival[..., 4])
    out[..., 0] += late * (0.55 * stop - 0.8 * rival[..., 5])
    return out


def labels(matrix, repeat, made):
    if made.shape != matrix.shape[:3] or made[:, 0].any():
        raise ValueError("Ordinary request must stay unchanged")
    q = benefit(matrix, opposite(matrix))
    other = repeat.reshape(-1, 2, repeat.shape[-1])[:, ::-1].reshape(repeat.shape)
    q[:, 0, 0] = 0.5 * (q[:, 0, 0] + benefit(repeat, other))
    change = np.where(made[..., None], q - q[:, :1], 0.0)
    targets = change.mean(axis=2)
    v = change[..., 0]
    targets[..., 0] = 0.5 * targets[..., 0] + 0.25 * v.min(axis=2) + 0.25 * v[:, :, 0]
    return targets.astype("f")


def train(data, cfg, device):
    scores = labels(data["matrix"], data["repeat"], data["made"])

    def t(x):
        return torch.as_tensor(x, device=device)

    model = rating.Lesson(
        t(data["x"]), t(data["keys"]), t(scores), t(data["games"]), t(~data["held"]), cfg["seed"]
    )
    model.fit(cfg["count"], cfg["steps"])
    if model.config != cfg["config"]:
        raise ValueError("Network shape mismatch")
    return model, dict(
        challenge=d.decide(model, data["role"], 2, cfg), hold=d.decide(model, data["role"], 1, cfg)
    )


def measure(a, b, changed):
    row = d.details(a)
    if not np.array_equal(a[:, C("owner")], -b[:, C("owner")]):
        raise ValueError("Owners do not match")
    late = a[:, C("urgent")] > 0
    disrupted = a[:, C("lateClear")] > 0
    won = a[:, C("clean")] > 0
    row.update(
        changed=int(changed.sum()),
        rivalCarry=int(b[:, C("current")].sum()),
        beatenCarry=int(b[late, C("current")].sum()),
        cleanOrClear=int((won | disrupted).sum()),
        breakawayTicks=int(np.rint((a[:, C("breakaway")] * a[:, C("clock")]).sum())),
        hitsFromBehind=int((a[late, C("lateHit")] > 0).sum()),
        winFromBehind=int((a[late, C("emergency")] > 0).sum()),
        clearFromBehind=int(disrupted[late].sum()),
    )
    return row


def score(data, choices, use):
    if not np.array_equal(use[::2], use[1::2]):
        raise ValueError("Split a pair")
    q = data["matrix"]
    row = {}
    for player, ours in choices.items():
        row[player] = {}
        for enemy, theirs in choices.items():
            a, b = d.play(q, ours, theirs), d.play(opposite(q), ours, theirs)
            moved = d.play(data["made"], ours, theirs)
            v = measure(a[use], b[use], moved[use])
            v.update(
                counts=np.bincount(ours[use], minlength=N).tolist(),
                requested=int((ours[use] != 0).sum()),
            )
            row[player][enemy] = v
    r = data["repeat"][use]
    row["repeat"] = measure(
        r, r.reshape(-1, 2, r.shape[-1])[:, ::-1].reshape(r.shape), np.zeros(len(r), bool)
    )
    return row


def qualify(rows):
    passed = []
    base = rows["ordinary"]["ordinary"], rows["repeat"]
    defense = rows["challenge"]["ordinary"]
    if defense["changed"] >= 10 and all(
        d.improvement(b, defense, False)
        and defense["cleanOrClear"] > b["cleanOrClear"]
        and defense["rivalCarry"] < b["rivalCarry"]
        and defense["breakawayTicks"] <= b["breakawayTicks"]
        for b in base
    ):
        passed.append("challenge")
    carrier = rows["hold"]
    if (
        all(carrier[o]["changed"] >= 10 for o in ("ordinary", "challenge"))
        and all(d.improvement(b, carrier["ordinary"], True) for b in base)
        and d.improvement(rows["ordinary"]["challenge"], carrier["challenge"], True)
        and carrier["challenge"]["carry"] > rows["straight"]["challenge"]["carry"]
    ):
        passed.append("hold")
    return passed


def compare(data, baseline, spec, a):
    report, dest = a.resist
    model, new = train(data, spec, a.device)
    choices = {**baseline, **new}
    use = ~data["held"] if a.preview else data["held"]
    rows = score(data, choices, use)
    checks = {}
    for k, o, b in (
        ("challenge", "ordinary", "ordinary"),
        ("challenge", "protect", "ordinary"),
        ("challenge", "hold", "ordinary"),
        ("hold", "ordinary", "ordinary"),
        ("hold", "challenge", "ordinary"),
        ("hold", "challenge", "straight"),
        ("hold", "check", "protect"),
    ):
        checks[f"{k}-{b}-against-{o}"] = d.paired(data, choices, use, k, o, b, a.seed + 917)
    winners = [] if a.preview else qualify(rows)
    cfg = dict(spec, joint=True, accepted=winners)
    with report.open("x", encoding="utf8") as f:
        json.dump(dict(settings=cfg, measured=rows, paired=checks), f, indent=2, allow_nan=False)
    print("Both roles in one network", winners, flush=True)
    for key, x in checks.items():
        print(key, x, flush=True)
    if winners:
        arrays = model.pack("encounter.joint")
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Non-finite policy")
        with dest.open("xb") as f:
            np.savez_compressed(
                f, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **arrays
            )
