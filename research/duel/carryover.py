"""Keep the owner's recent contact in the scoring clock of a reset. Never in player inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu import score, geometry as g
from phl_brains.ctu.protocol import timing
from . import available, deflect, glide, native, returnstroke, run


def prepare(source, history, folders, dest):
    with np.load(source, allow_pickle=False) as f:
        q = {k: f[k] for k in ("route", "seat", "keys", "prior", "raw", "tick", "disk", "who")}
    with np.load(history, allow_pickle=False) as f:
        expected = f["previous"]
        if f["contact"].item() != run.digest(source):
            raise ValueError("Unmatched contact history")
    ages = np.full(len(expected), -1, "i")
    files = sorted(p for d in folders for p in d.glob("ice-*/link-*.npz"))
    previous, _ = available.connect(q, files, ages=ages)
    if not np.array_equal(previous, expected) or not np.all((ages > 0) & (ages <= 31)):
        raise ValueError("Missing history")
    with dest.open("xb") as f:
        np.savez_compressed(
            f, age=ages, previous=previous, source=run.digest(source), history=run.digest(history)
        )
    print(
        "Recovered",
        len(ages),
        "from",
        len(files),
        "median",
        float(np.median(ages)),
        "first tick",
        int((ages == 1).sum()),
        flush=True,
    )


# Unmodified samples and history-restored scoring are recorded together.
DIAGNOSTIC = ["reset." + k for k in native.MEASURES]
FIELDS = glide.FIELDS + DIAGNOSTIC + ["age", "phase"]


def samples(frames, raw, phase):
    """Same cumulative event counters, rotated 3, 4, 3 clock at the cut."""
    if phase not in range(3) or len(frames) < 2:
        raise ValueError("Expected an elapsed decision")
    if phase == 0:
        return score.samples(frames, raw)
    ends = np.cumsum([timing(k + phase) for k in range(len(frames) - 1)]) - 1
    if raw.shape != (ends[-1] + 1, 623) or not np.isfinite(raw).all():
        raise ValueError("Invalid resumed clock")
    records = raw[:, 19:619].reshape(-1, 10, 60)
    b = records[:, :, :48]
    if not np.array_equal(b[ends], np.stack([v.b for v in frames[1:]])) or not np.array_equal(
        raw[ends, 4:12], np.stack([v.f[4:12] for v in frames[1:]])
    ):
        raise ValueError("Incorrect decision boundary")
    counters = records[:, :, 50:58]
    hits = counters.copy()
    hits[1:] -= counters[:-1]
    hits[ends[:-1] + 1] = counters[ends[:-1] + 1]
    if hits.min() < -0.0001:
        raise ValueError("Negative resumed event count")
    return b, hits.clip(0.0)


def resume_owner(disk, b, h, slot, who, age):
    """Recompute from the recorded prior holder until the next contact or expiry.

    The call to custody with a prior is only a way to check its geometry.
    The contact array used for every touch statistic stays untouched.
    """
    if slot not in (0, 5) or who not in (1, 2) or age not in range(1, 32):
        raise ValueError("Need a known preceding owner")
    reset = score.custody(disk, b, h)
    tap = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    blocked = (h[..., 6:8] > 0).any((1, 2))
    free = (np.cumsum(tap.any(1) | blocked) == 0) & (np.arange(len(disk)) + age <= 30)
    restored = reset.copy()
    if free.any():
        prefix = int(free.sum())
        past = h[:prefix].copy()
        # Ask which pre-contact samples satisfy the usual hold geometry.
        # The precise expiry is given by age, not by this temporary marker.
        past[0, slot if who == 1 else 5 - slot, :2] = 1.0
        restored[:prefix] = score.custody(disk[:prefix], b[:prefix], past)
    return restored, reset


def measured(frames, raw, slot, who, age, phase):
    b, h = samples(frames, raw, phase)
    disk = raw[:, 4:10]
    owner, blank = resume_owner(disk, b, h, slot, who, age)
    main = native.measured(raw, b, h, owner, slot, who, restored=True)
    original = native.measured(raw, b, h, blank, slot, who)
    idx = np.minimum(len(raw), deflect.TIMES) - 1
    a = g.blade(b[idx, slot])[0]
    other = g.blade(b[idx, 5 - slot])[0]
    points = np.concatenate([disk[idx], a, other], axis=1)
    if not np.isfinite(points).all() or abs(points).max() > 250:
        raise FloatingPointError("Unstable travel")
    if not np.array_equal(owner[30:], blank[30:]):
        raise ValueError("History lasted beyond the permitted time")
    # The last ten ticks in glide.measure can no longer inherit an old touch.
    result = np.r_[main, points.ravel(), glide.measure(raw, b, h, slot), original, age, phase]
    if not np.isfinite(result).all():
        raise FloatingPointError("Unstable summary")
    return result


def play(a):
    with np.load(a.source, allow_pickle=False) as f, np.load(a.ages, allow_pickle=False) as prior:
        definition = json.loads(f["definition"].tobytes())
        ids = f["original"]
        if (
            definition["kind"] != "contested"
            or definition["source"] != prior["source"].item()
            or definition["history"] != prior["history"].item()
            or not np.array_equal(prior["previous"][ids], f["previous"])
        ):
            raise ValueError("History from another practice run")
        ages = prior["age"][ids]

    def rollout(ice, q, j, orders):
        phase = int(q["tick"][j] % 3) if a.align else 0
        frames, raw = native.simulate(ice, q, j, orders, offset=phase)
        values = measured(frames, raw, int(q["seat"][j]) * 5, int(q["who"][j]), int(ages[j]), phase)
        return frames, raw, values

    native.trials(a, returnstroke.OPTIONS, returnstroke.orders, FIELDS, resumed=rollout)


def load_rows(q, folder, ages, align, actions):
    """Compare only matched attempts, including all unstable or lost attempts in exclusions."""
    n = len(q["tick"])
    cols = len(actions) + 1
    values = np.zeros((n, cols, len(FIELDS)), "f")
    drift = np.full(n, np.inf)
    seen = np.zeros(n, bool)
    for p in sorted(folder.glob("part-*/b-*.npz")):
        with np.load(p, allow_pickle=False) as f:
            sel = f["ids"]
            batch = np.r_[sel, f["lost"]]
            if (
                len(np.unique(batch)) != len(batch)
                or (batch < 0).any()
                or (batch >= n).any()
                or seen[batch].any()
            ):
                raise ValueError("Repeated or invalid order")
            z = f["scores"]
            phase = q["tick"][sel] % 3 if align else np.zeros(len(sel), int)
            if (
                not np.array_equal(f["options"], actions)
                or f["fields"].tolist() != FIELDS
                or any(not np.array_equal(q[k][sel], f[k]) for k in ("tick", "route"))
                or z.shape != (len(sel), cols, len(FIELDS))
                or not np.isfinite(z).all()
                or not (z[:, :, -1] == phase[:, None]).all()
                or not (z[:, :, -2] == ages[sel, None]).all()
                or not np.isfinite(f["drift"]).all()
            ):
                raise ValueError("Unmatched clock or history")
            values[sel] = z
            drift[sel] = f["drift"]
            seen[batch] = True
    if not seen.all():
        raise ValueError("Incomplete comparison")
    x = deflect.points(values[:, :, : len(deflect.FIELDS)])
    delta = g.length(x[:, 0, :, :3] - x[:, -1, :, :3])
    goals = values[..., FIELDS.index("ended")]
    stable = (
        (drift <= 0.01) & (delta[:, 2] <= 0.03) & (delta[:, 3] <= 0.12) & (goals[:, 0] == goals[:, -1])
    )
    return values, drift, stable


def controls(values):
    """Compare two readings of exactly the same contacts. Never run the physics a second time here."""
    real = values[:, :, : len(glide.FIELDS)].copy()
    fresh = real.copy()
    n = len(native.MEASURES)
    reset = values[:, :, -n - 2 : -2]
    if not np.array_equal(reset[:, :, -2:], real[:, :, n - 2 : n]):
        raise ValueError("Scoring changed the outcome or duration")
    fresh[:, :, :n] = reset
    return real, fresh


def audit(a):
    with np.load(a.source, allow_pickle=False) as f, np.load(a.ages, allow_pickle=False) as p:
        q = dict(f)
        meta = json.loads(q["definition"].tobytes())
        if (
            meta["source"] != p["source"].item()
            or meta["history"] != p["history"].item()
            or not np.array_equal(q["previous"], p["previous"][q["original"]])
        ):
            raise ValueError("Mixed history")
        ages = p["age"][q["original"]]
    values, drift, ok = load_rows(q, a.folder, ages, a.align, returnstroke.OPTIONS)
    real, fresh = controls(values)
    held = q["route"][:, 0] % 7 == 0
    out = dict(subset=run.digest(a.source), ages=run.digest(a.ages), aligned=a.align)
    for name, use in (("fit", ~held), ("check", held)):
        sel = np.flatnonzero(ok & use)
        counts = returnstroke.counts
        corrected = counts(q, real, sel)
        reset = counts(q, fresh, sel)
        for table, source in ((corrected, real), (reset, fresh)):
            for col, k in enumerate(returnstroke.OPTIONS + ("repeat",)):
                ticks = source[sel, col, FIELDS.index("last")]
                for what in ("own", "theirs"):
                    table[k][what] = round(
                        float((source[sel, col, FIELDS.index(what)] * ticks).sum(dtype="f8")) / 100, 4
                    )
        finite = use & np.isfinite(drift)

        def goals(k):
            x = values[finite, :, FIELDS.index("ended")]
            return ((x * k) > 0).sum(0).tolist()

        out[name] = dict(
            attempts=int(use.sum()),
            missed=int((use & ~finite).sum()),
            kept=len(sel),
            phases=np.bincount(q["tick"][sel] % 3, minlength=3).tolist(),
            gf=goals(1),
            ga=goals(-1),
            reset=reset,
            corrected=corrected,
            accepted=returnstroke.better(corrected, "contested"),
        )
        print(name, int(use.sum()), len(sel), out[name]["accepted"], goals(1), goals(-1))
        for variant in corrected:
            before = reset[variant]
            after = corrected[variant]
            print(
                variant,
                [before[k] for k in ("margin", "moving")],
                [
                    after[k]
                    for k in (
                        "margin",
                        "moving",
                        "danger",
                        "follow",
                        "snaps",
                        "away",
                        "race",
                        "lastMoving",
                        "lastMargin",
                    )
                ],
            )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("prepare")
    for key in ("source", "history", "dest"):
        make.add_argument(key, type=Path)
    make.add_argument("folders", nargs="+", type=Path)
    trial = sub.add_parser("play")
    for key in ("source", "ages", "dest"):
        trial.add_argument(key, type=Path)
    trial.add_argument("--align", action="store_true")
    trial.set_defaults(seed=21461, start=0, count=999999, resume=False, shard=0, parts=1)
    report = sub.add_parser("report")
    for key in ("source", "ages", "folder", "out"):
        report.add_argument(key, type=Path)
    report.add_argument("--align", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = arguments()
    torch.set_num_threads(1)
    if a.mode == "prepare":
        prepare(a.source, a.history, a.folders, a.dest)
    elif a.mode == "report":
        audit(a)
    else:
        play(a)
