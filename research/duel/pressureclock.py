"""Audit the time available to reach during the same opposing carry."""

from pathlib import Path
import argparse
import json
from collections import Counter
import numpy as np

from . import mind, rake, recount, replyclock


def reasons(o, belief):
    """Mirror the opportunity checks. Verify every result against the actual detector."""
    close = (
        (o[:, 9] <= 0.5)
        & (o[:, 17] <= 3.36)
        & (o[:, 18] <= 0.45)
        & (o[:, 82] <= 5.3)
        & (o[:, 29] <= 2.35)
    )
    body, tip, v = mind.relative(o)
    axis = rake.unit(o[:, 33:35] - body)
    front = (body * axis).sum(-1)
    later = front + 0.16 * ((v - o[:, 3:5]) * axis).sum(-1)
    pace = (v * axis).sum(-1)
    gap = np.linalg.norm(tip - o[:, 15:17], axis=-1)
    state = np.stack(
        [
            close,
            belief[:, 1] <= 0.50,
            np.maximum(front, later) > 0.12,
            pace > 1.65,
            (gap <= 1.20) | ((belief[:, 2] >= 0.20) & (gap <= 2.0)),
        ],
        axis=1,
    )
    expected = np.array([rake.opening(a[None], b[None]) for a, b in zip(o, belief, strict=True)])
    if not np.array_equal(expected, state.all(1)):
        raise ValueError("The replay did not reproduce the detector")
    return state


def prediction(models, obs):
    """The general check uses the two learned readers and no goalward speed filter."""
    import torch
    from . import encounter, observer, tipcast

    other, eye = models
    net, mu, sd, cfg = eye
    batch = obs[None]
    with torch.inference_mode():
        x = observer.batch(batch, sticks=True)
        y, _ = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
        reading = (y[0, :, :3] / cfg["temperature"]).softmax(-1).numpy()
        tips, risk = tipcast.predict(other, obs, mind.past(batch, 1)[0], mind.past(batch, 3)[0])
    return np.asarray(
        [
            k >= 3 and encounter.sight(obs[k : k + 1], reading[k : k + 1], tips[k], risk[k]) == 2
            for k in range(len(obs))
        ]
    )


def plays(read, obs, carries, hits, use_wrist, models=None):
    if len(read) != len(obs):
        raise ValueError("Missing observation")
    ticks = replyclock.clock(len(obs))[:-1]
    gates = reasons(obs, read[:, :3])
    close = gates[:, 0]
    gate = gates.all(1)
    # A read at t includes outcomes through t-1. It can influence t.
    # Only count reads with at least one full physics tick before loss.
    gate[0] = False
    changes = np.zeros(len(read), bool)
    if use_wrist:
        tags, _, steps, edits = read[:, 89:93].T
        if not np.all((tags[edits == 1] >= -6) & (tags[edits == 1] <= -1)):
            raise ValueError("Unexpected wrist")
        origins = np.flatnonzero(steps == 1)
        if not gate[origins].all():
            raise ValueError("A reach began outside a possible read")
        changes = edits == 1
    pred = prediction(models, obs) if models else None
    recorded = {x["tick"]: x for x in hits}
    out = []
    for lo, hi in carries:
        if hi - lo < 8:
            continue
        local = (ticks > lo) & (ticks < hi)
        mask = local & close
        if not mask.any():
            continue
        hit = recorded.get(hi)

        def lead(q):
            starts = ticks[local & q]
            return int(hi - starts[0]) if len(starts) else 0

        gates_seen = gates[mask]
        missing = [
            name
            for i, name in enumerate(["reach", "own", "line", "pace", "blade"])
            if not gates_seen[:, i].any()
        ]
        out.append(
            dict(
                start=lo,
                end=hi,
                close=lead(close),
                possible=lead(gate),
                edit=lead(changes),
                prediction=lead(pred) if pred is not None else None,
                blocked=missing,
                readOwn=int((read[mask, 1] > 0.50).all()),
                direct=hit is not None,
                beaten=bool(hit and hit["beaten"]),
                clean=bool(hit and hit["held"]),
            )
        )
    return out


def summary(items):
    counts = Counter()
    for row in items:
        a, b = row["close"], row["possible"]
        counts["runs"] += 1
        counts["closeEarly"] += int(a >= 10)
        counts["any"] += int(b > 0)
        counts["early"] += int(b >= 10)
        counts["edited"] += int(row["edit"] > 0)
        counts["earlyEdit"] += int(row["edit"] >= 10)
        for j in ("direct", "clean", "beaten"):
            counts[j] += int(row[j])
            counts["early" + j.title()] += int(row[j] and b >= 10)
            counts["changed" + j.title()] += int(row[j] and row["edit"] > 0)
        if row.get("prediction") is not None:
            p = row["prediction"]
            counts["predicted"] += int(p > 0)
            counts["earlyPrediction"] += int(p >= 10)
            counts["newEarly"] += int(p >= 10 and b < 10)
            counts["lostEarly"] += int(p < 10 and b >= 10)
            counts["earlyUnion"] += int(max(p, b) >= 10)
            counts["predictDirect"] += int(p >= 10 and row["direct"])
            counts["predictClean"] += int(p >= 10 and row["clean"])
            counts["predictBeaten"] += int(p >= 10 and row["beaten"])
        if not b:
            counts["noWindow"] += 1
            counts.update(row["blocked"] or ["mixed"])
    return dict(counts)


def audit(path, rows, tag, models=None):
    if tag not in ("exchangeQ", "exchangeAJ"):
        raise ValueError("Use Pursuit or Seize against Evade")
    recount.check_set(rows, tag)
    by_start = {}
    for key, row in sorted(rows.items()):
        slot = 1 - row["meta"]["carrier"] // 5
        with np.load(path / key / "views.npz", allow_pickle=False) as z:
            by_start[key] = plays(
                z[f"read_{slot}"],
                z["obs"][:, slot],
                row["events"]["carrier"]["control"],
                row["events"]["defender"]["hits"],
                tag == "exchangeAJ",
                models,
            )
    all_rows = [v for game in by_start.values() for v in game]
    return dict(
        total=summary(all_rows),
        earlyRange=summary([r for r in all_rows if r["close"] >= 10]),
        byStart=by_start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "records", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("tag", choices=["exchangeQ", "exchangeAJ"])
    p.add_argument("--models", type=Path, nargs=3, metavar=("MOTION", "TIP", "OBSERVER"))
    a = p.parse_args()
    models = None
    if a.models:
        import torch
        from . import contestice

        torch.set_num_threads(1)
        models = contestice.models(*a.models)[1:]
    data = json.loads((a.records / (a.tag + "All.json")).read_bytes())
    result = audit(a.source / a.tag, data["byStart"], a.tag, models)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["total"])
    print(result["earlyRange"])
