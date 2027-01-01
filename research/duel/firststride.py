"""Teach the next grip from every recorded continuation while keeping the detector frozen."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import rating, regrip

SEED = 954723
NUM = 7
STEPS = 430
MINIMUM = 0.030
PENALTY = 0.55


def bank(folder, preview, reverse):
    raw, info = regrip.bank(folder, preview, reverse)
    clocks = {}
    for path in sorted(folder.glob("practice-*/b-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            if "timeline" not in f:
                continue
            route = f["route"]
            table = f["timeline"]
            if table.shape != (len(route), raw["scores"].shape[1], 365) or table.dtype != np.int16:
                raise ValueError("Invalid 100 Hz record")
            for key, row in zip(route, table, strict=True):
                clocks[tuple(key)] = row
    raw["timeline"] = np.full((*raw["scores"].shape[:2], 365), -2, "i2")
    for i, key in enumerate(raw["route"]):
        row = clocks.get(tuple(key))
        if row is not None:
            raw["timeline"][i] = row
    return raw, info


def comparable(clocks):
    """Both repeats and all alternatives must start from the same completed history."""
    if clocks.ndim != 2 or clocks.shape[1] != 365:
        raise ValueError("Expected a full group")
    t, end, mark, checker, _ = clocks[0, :5]
    if not (0 < t < end <= 360) or mark < -1 or mark >= t or checker not in (0, 5):
        raise ValueError("Missing decision, checker or end")
    return (
        (clocks[:, 0] == t).all()
        and (clocks[:, 2:4] == clocks[0, 2:4]).all()
        and (clocks[:, 5 : 5 + t] == clocks[0, 5 : 5 + t]).all()
    )


def length(mask):
    """Longest run, including the last sample."""
    diff = np.diff(np.r_[0, np.asarray(mask, dtype="i1"), 0])
    return int((np.flatnonzero(diff == -1) - np.flatnonzero(diff == 1)).max(initial=0))


def trace(clock, us):
    """Measure from the decision, and separately from an earlier real check if present."""
    start, end, hit, checker, back = map(int, clock[:5])
    if us not in (0, 5) or checker not in (0, 5) or not (0 < start < end <= 360):
        raise ValueError("Wrong skater or time")
    owner = clock[5 : 5 + end]
    if not np.isin(owner, [-1, 0, 5]).all() or np.any(clock[5 + end :] != -2):
        raise ValueError("Invalid possession record")
    rival = 5 - us
    # Both seats get the same priority over the puck when it is free.
    # If the rival owns the very first tick, early possession is zero.
    span = owner[start : start + 100]
    first = int(np.argmax(np.r_[span == rival, True]))
    grip = span[:first] == us
    before = int(grip.sum())
    longest = length(grip)
    called = won = safe = again = False
    if hit >= 0:
        if (
            hit < 8
            or hit >= start
            or (owner[hit - 8 : hit] != 5 - checker).any()
            or owner[hit] == 5 - checker
        ):
            raise ValueError("Bad interruption clock")
        follow = owner[hit:]
        returns = np.flatnonzero(follow == 5 - checker)
        expected = int(returns[0]) + hit if len(returns) else -1
        if back != expected:
            raise ValueError("Rival return differs")
        if checker == us:
            # A delayed reaction cannot erase an intervening rival touch.
            cutoff = min(100, len(follow), back - hit if back >= 0 else len(follow))
            held = follow[:cutoff] == us
            called = True
            won = length(held) >= 50
            safe = cutoff == 100
            again = back >= 0 and bool((owner[back + 1 : hit + 100] == us).any())
    elif hit != -1 or back != -1:
        raise ValueError("Unexpected impact")
    return dict(
        early=before,
        longest=longest,
        secured=int(longest >= 50),
        marked=int(called),
        won=int(won),
        safe=int(safe),
        again=int(again),
        short=int(len(span) < 100),
        race=int((span == -1).sum()),
        control=int((span == us).sum()),
        rival=int((span == rival).sum()),
        clock=end - start,
        own=int((owner[start:] == us).sum()),
        them=int((owner[start:] == rival).sum()),
    )


def measure(tables, seats, scores):
    rows = [trace(q, int(seat) * 5) for table, seat in zip(tables, seats, strict=True) for q in table]
    stats = {k: np.asarray([v[k] for v in rows], "f").reshape(tables.shape[:2]) for k in rows[0]}
    fields = {k: scores[..., i] for i, k in enumerate(regrip.FIELDS)}
    for key in ("clock", "own", "them"):
        n = fields[key] if key == "clock" else fields[key] * fields["clock"]
        if np.max(abs(stats[key] - n)) > 0.001:
            raise ValueError(f"Inconsistent {key} clock")
    if np.any((tables[:, :, 2] >= 0) != (fields["impact"] > 0)):
        raise ValueError("Different impact clocks")
    return stats, fields


def teach(stats, fields):
    # Seconds, with extra credit for controlling rather than pushing it clear.
    moving = fields["moving"] * stats["clock"] * 0.01
    danger = fields["breakaway"] * stats["clock"] * 0.01
    jam = fields["crowded"] * stats["clock"] * 0.01
    margin = (stats["own"] - stats["them"]) * 0.01
    early = stats["early"] * 0.01
    longest = stats["longest"] * 0.01
    progress = fields["exit"] * stats["clock"] * 0.01
    target = (
        0.70 * early
        + 0.30 * longest
        + 0.50 * margin
        + 0.65 * moving
        + 0.15 * progress
        + 0.20 * stats["won"]
        - 0.50 * danger
        - 0.20 * jam
        - 0.12 * fields["reversals"]
        + 1.80 * fields["goal"]
    )
    v = np.stack([target, early, longest, margin, moving, danger, stats["secured"]], axis=-1)
    diff = v[:, :-1] - 0.5 * (v[:, 0:1] + v[:, -1:])
    diff[:, 0] = 0
    return diff, target


def compare(stats, fields, chosen, groups, target, games, mask, seed):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return dict(n=0)
    ids = chosen[idx]
    command = groups[idx, ids]
    # Report the actual continuation even on a recommendation which
    # happened to be identical to what the skater was already doing.
    pick = {"original": np.zeros_like(ids), "repeat": np.full_like(ids, -1), "chosen": ids}
    time = stats["clock"] * 0.01
    values = {
        "value": target,
        "early": stats["early"] * 0.01,
        "firstHold": stats["longest"] * 0.01,
        "margin": (stats["own"] - stats["them"]) * 0.01,
        "own": stats["own"] * 0.01,
        "them": stats["them"] * 0.01,
        "loose": (stats["clock"] - stats["own"] - stats["them"]) * 0.01,
        "moving": fields["moving"] * time,
        "danger": fields["breakaway"] * time,
        "exit": fields["exit"] * time,
        "reversals": fields["reversals"],
        "scored": fields["goal"] > 0,
        "allowed": fields["goal"] < 0,
        "difference": fields["goal"],
        "pushes": fields["chips"],
        **{k: stats[k] for k in ("marked", "secured", "won", "safe", "again", "short")},
    }
    result = dict(
        n=len(idx),
        changed=int((command > 0).sum()),
        proposed=int((ids > 0).sum()),
        picks=np.bincount(ids, minlength=groups.shape[1] - 1).tolist(),
    )
    for k, take in pick.items():
        result[k] = {key: round(float(v[idx, take].sum(dtype="f8")), 4) for key, v in values.items()}
    games = games[idx]
    group = np.unique(games)
    draws = np.random.default_rng(seed).choice(len(group), size=(2000, len(group)))
    where = (games[None, :] == group[:, None]).astype("f8")
    count = where.sum(1)[draws].sum(1)
    columns = ["early", "margin", "moving", "won"]
    changes = np.stack([values[k][idx, ids] - values[k][idx, 0] for k in columns], axis=-1)
    total = where @ changes
    band = total[draws].sum(1) / count[:, None]
    result["overGames"] = dict(
        n=len(group),
        estimates={
            key: [
                round(float(v), 6)
                for v in (changes[:, i].mean(), *np.quantile(band[:, i], [0.025, 0.975]))
            ]
            for i, key in enumerate(columns)
        },
    )
    return result


def passes(report):
    if report["n"] < 100 or report["changed"] < 20:
        return False
    v = report["chosen"]
    return all(
        all(v[k] > base[k] for k in ("early", "moving", "margin"))
        and v["won"] >= base["won"]
        and v["reversals"] <= base["reversals"]
        and v["allowed"] <= base["allowed"]
        and v["difference"] >= base["difference"]
        for base in (report["original"], report["repeat"])
    )


def course(a):
    data, info = regrip.combine(bank(a.trials, a.preview, False), bank(a.counterpart, a.preview, True))
    keep = regrip.stable(data["scores"], data["drift"])
    recorded = (data["timeline"][:, :, 0] >= 0).all(1)
    same = np.array(
        [bool(comparable(c)) if ok else False for c, ok in zip(data["timeline"], recorded, strict=True)]
    )
    before = keep & same
    info.update(
        missing=int((~recorded).sum()),
        unstable=int((~keep).sum()),
        differentHistory=int((recorded & ~same).sum()),
    )
    games = data["route"][:, 0]
    if a.preview:
        before &= games % 7 != 0
    if not before.any():
        raise ValueError("No comparable decisions")
    return {k: v[before] for k, v in data.items()}, info


def train(a):
    data, info = course(a)
    scores = data["scores"]
    x = data["x"]
    games = data["route"][:, 0]
    held = games % 7 == 0
    if not a.preview and set(games[held]) != {7, 14, 21, 28, 35}:
        raise ValueError("Missing held games")
    stats, fields = measure(data["timeline"], data["side"], scores)
    y, target = teach(stats, fields)
    info.update(fit=int((~held).sum()), held=int(held.sum()))
    print(info, flush=True)

    def t(b):
        return torch.as_tensor(b, device=a.device)

    n, s = (2, 12) if a.preview else (NUM, STEPS)
    model = rating.Lesson(t(x), t(regrip.keys(x)), t(y), t(games), t(~held), SEED)
    model.fit(n, s)
    moves = rating.choices(model.rate(), MINIMUM, PENALTY)[0].cpu().numpy()
    use = ~held if a.preview else held
    results = {}
    for key, g in dict(
        all=use,
        checker=use & (x[:, -1] > 0),
        displaced=use & (x[:, -1] < 0),
        actual=use & (stats["marked"][:, 0] > 0),
    ).items():
        results[key] = compare(stats, fields, moves, data["changes"], target, games, g, SEED + 2)
    ok = not a.preview and passes(results["all"])
    meta = dict(
        version=regrip.VERSION,
        lesson="first-stride-1",
        config=model.config,
        count=n,
        steps=s,
        fit_seed=SEED,
        threshold=MINIMUM,
        penalty=PENALTY,
        info=info,
        try_in_practice=ok,
    )
    weights = model.pack(regrip.PREFIX)
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Non-finite weights")
    rebuilt = rating.unpack(weights, regrip.PREFIX, meta)
    if not np.array_equal(rebuilt(x[use], regrip.keys(x[use]))[0].numpy(), moves[use]):
        raise ValueError("Different choices on CPU")
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(meta=meta, results=results), f, indent=2, allow_nan=False)
    if ok:
        with a.player.open("xb") as f:
            np.savez_compressed(
                f, meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"), **weights
            )
    print("eligible", ok, "changed", results["all"]["changed"])
    for key in ("original", "repeat", "chosen"):
        r = results["all"][key]
        print(key, *[r[k] for k in "early moving margin won safe reversals scored allowed".split()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trials", "counterpart", "report", "player"):
        p.add_argument(name, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    train(p.parse_args())
