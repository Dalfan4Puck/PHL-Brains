"""Pay the same defensive bonuses when the corresponding outcome becomes observable."""

import numpy as np
from . import review


def moments(hit, clear, ours, theirs, depth, danger):
    """First tick that verifies each outcome. No change to its value or eligibility."""
    k = hit["tick"]
    payments = [(k + 14, 0.04)]
    if k < 1 or k + 14 >= len(ours) or theirs[k : k + 15].any():
        raise ValueError("Unverified loss")
    held_at = None
    if hit["held"]:
        # No opposing return may intervene before the first half-second hold.
        end = min(len(ours), k + 100)
        rival = np.flatnonzero(theirs[k:end])
        if len(rival):
            end = k + int(rival[0])
        for a, b in review.bursts(ours[k:end]):
            if b - a >= 50:
                held_at = int(k + a + 49)
                break
        if held_at is None:
            raise ValueError("No uninterrupted recovery before the return")
        payments.append((held_at, 0.30))
    j = k + 29
    if hit["safe"]:
        if j >= len(ours) or theirs[k : j + 1].any():
            raise ValueError("Unverified separation")
        # A safe result can be earned solely through the later half-second
        # hold. It cannot be paid before that evidence exists.
        if depth[j] >= depth[k - 1] + 0.35 or danger[j] <= 0:
            safety = j
        elif held_at is not None:
            safety = held_at
        else:
            raise ValueError("No safe outcome")
        payments.append((safety, 0.09))
        if clear:
            payments.append((safety, 0.29))
    elif clear:
        raise ValueError("Clearance without separation")
    return sorted(payments)


def select(pool_files, separation=45):
    """Extra natural training positions. Qualify on current geometry, never future contact."""
    from research.brain import starts
    from . import pool

    batches = []
    used = {}
    for file in pool_files:
        q = pool.load(file, "learn")
        b = q["people"][:, -1, :, :16].astype(float) / 1000
        p = q["puck"][:, -1, :].astype(float) / 1000
        side = q["focus"].astype(int)
        r = np.arange(len(b))
        carrier = b[r, side]
        chase = b[r, 5 - side]

        def norm(a):
            return np.linalg.norm(a, axis=1)

        home = np.column_stack((-carrier[:, 0], np.where(side == 0, 1, -1) * starts.NET - carrier[:, 1]))
        unit = home / norm(home)[:, None].clip(0.1)
        speed = (carrier[:, 2:4] * unit).sum(1)
        lead = ((carrier[:, :2] - chase[:, :2]) * unit).sum(1)
        gap = norm(chase[:, 7:10] - p[:, :3])
        parallel = chase[:, :2] - carrier[:, :2]
        coast = norm(parallel + 0.35 * (chase[:, 2:4] - carrier[:, 2:4]))
        valid = (
            (lead > 0.65)
            & (speed > 2.7)
            & (p[:, 1] < 0.26)
            & (norm(home) > 5)
            & (gap < 5.0)
            & ((coast < 3.7) | (gap < 2.3))
            & (norm(carrier[:, 7:10] - p[:, :3]) < 0.65)
        )
        ids = []
        for i in np.flatnonzero(valid):
            times = used.setdefault(q["game"][i], [])
            tick = int(q["tick"][i])
            if not any(abs(tick - j) < separation for j in times):
                ids.append(i)
                times.append(tick)
        batches.append({k: x[ids] for k, x in q.items()})
    result = {k: np.concatenate([a[k] for a in batches]) for k in batches[0]}
    if not len(result["game"]):
        raise ValueError("No natural chases")
    return result


def verify(files):
    from . import sparfilm, rally

    totals = np.zeros(6)
    for file in files:
        with np.load(file, allow_pickle=False) as f:
            stage = sparfilm.decode(dict(f))
            a, clock, stats = rally.measure(stage)
            b, later, result = rally.measure(stage, "finish")
            if not (
                np.array_equal(clock, later)
                and np.array_equal(stats, result)
                and np.array_equal(stats, f["results"])
                and abs(a.sum(dtype=float) - b.sum(dtype=float)) < 1e-5
            ):
                raise ValueError("Outcome changed")
            totals += [
                1,
                int(not np.array_equal(a, b)),
                *stats[:, 6:9].sum(0),
                float(abs(a - b).sum()) / 2,
            ]
    if not totals[0]:
        raise ValueError("No training tapes")
    print("shifts changed hits held clears reward_moved", totals)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    s = cli.add_subparsers(required=True, dest="action")
    b = s.add_parser("select")
    b.add_argument("out", type=Path)
    b.add_argument("source", type=Path, nargs="+")
    p = s.add_parser("verify")
    p.add_argument("root", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, required=True)
    a = cli.parse_args()
    if a.action == "select":
        lessons = select(a.source)
        print("natural", len(lessons["game"]), "fit", int((lessons["game"] % 7 != 0).sum()))
        with a.out.open("xb") as f:
            np.savez_compressed(f, **lessons)
        raise SystemExit()
    if not (a.root / f"policy-{a.stop:04d}.npz").exists():
        raise ValueError("Incomplete training")
    verify(
        sorted(f for f in a.root.glob("worker-*/samples/*.npz") if a.start <= int(f.stem[:4]) < a.stop)
    )
