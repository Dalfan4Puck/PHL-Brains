"""Check the availability of an earlier pull against an independent recording, without acting."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from . import mind, recount, replyclock, tipcast, unhook, run


def opportunities(bundle, obs, reads):
    if (
        obs.ndim != 2
        or reads.ndim != 2
        or len(obs) != len(reads)
        or reads.shape[1] < 3
        or not np.isfinite(obs).all()
    ):
        raise ValueError("Missing viewpoint")
    if np.any(reads[:, :3] < 0) or not np.allclose(reads[:, :3].sum(1), 1, atol=1e-4):
        raise ValueError("Wrong possession readings")
    past = obs[None]
    tips, risk = tipcast.predict(bundle, obs, mind.past(past, 1)[0], mind.past(past, 3)[0])
    moments = replyclock.clock(len(obs))[:-1]
    valid = np.array(
        [
            i >= 3 and unhook.poised(o[None]) and unhook.contest(o[None], r[None, :3], t, p)
            for i, (o, r, t, p) in enumerate(zip(obs, reads, tips, risk, strict=True))
        ],
        bool,
    )
    return moments[valid]


def count(moments, events):
    """Allow overlap between events. The denominator for far reads counts each decision once."""
    if moments.ndim != 1 or np.any(np.diff(moments) <= 0) or np.any(moments < 0):
        raise ValueError("Unordered commands")
    late = Counter()
    early = Counter()
    all_reads = np.zeros(len(moments), bool)
    eligible = []
    for index in events:
        r = events[index]
        tick = r["tick"]
        lead = tick - moments
        course = (lead >= 3) & (lead <= 20)
        available = bool(course.any())
        all_reads |= (lead >= -3) & (lead <= 36)
        tags = ["all"]
        if r["full"]:
            tags.append("full")
            if r["clean"]:
                tags.append("win")
            elif r["firstBreak"] == "simultaneous":
                tags.extend(["clash", r["phase"]])
        for key in tags:
            (early if available else late)[key] += 1
        eligible.append(
            dict(
                event=index,
                eligible=available,
                first=int(moments[course][0]) if available else None,
                last=int(moments[course][-1]) if available else None,
            )
        )
    return early, late, eligible, int((~all_reads).sum())


def report(folder, study, name, motion):
    with np.load(motion, allow_pickle=False) as f:
        model = tipcast.read(f, json.loads(f["othercfg"].tobytes()))
    src = study / (name + ".json")
    d = json.loads(src.read_bytes())
    if name not in recount.EXCHANGE:
        raise ValueError("Expected exchange")
    keys = sorted(p.parent.name for p in (folder / name).glob("*/duel.json"))
    if len(keys) != 246:
        raise ValueError("Incomplete shift set")
    summary = {}
    data = []
    for position in replyclock.ROLES:
        totals = Counter()
        seen = Counter()
        missed = Counter()
        for key in keys:
            path = folder / name / key
            meta = json.loads((path / "duel.json").read_bytes())
            if meta["players"] != recount.EXCHANGE[name]:
                raise ValueError("Incorrect player")
            slot = int(meta["carrier"]) ^ (5 if position == "defender" else 0)
            with np.load(path / "views.npz", allow_pickle=False) as f:
                o = f["obs"][:, slot // 5]
                m = opportunities(model, o, f[f"read_{slot // 5}"])
            events = {
                j: r for j, r in enumerate(d["events"]) if r["start"] == key and r["role"] == position
            }
            if any(r["slot"] != slot for r in events.values()):
                raise ValueError("Incorrect event seat")
            old, other, hit, more = count(m, events)
            seen.update(old)
            missed.update(other)
            data.extend(hit)
            totals.update(
                shifts=1,
                available=len(m),
                far=more,
                observations=len(o),
                shiftsWithRead=int(bool(len(m))),
            )
        row = d["summary"][position]
        if seen["all"] + missed["all"] != row["all"]["n"]:
            raise ValueError("Mismatched hits")
        summary[position] = dict(totals=totals, seen=seen, missed=missed, gf=row["gf"], ga=row["ga"])
        print(name, position, dict(totals), dict(seen), dict(missed), flush=True)
    if set(r["event"] for r in data) != set(range(len(d["events"]))):
        raise ValueError("Unmatched clocks")
    return dict(
        reference=run.digest(src), forecast=run.digest(motion), summary=summary, eligibility=data
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "study", "motion", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("name", choices=list(recount.EXCHANGE))
    a = p.parse_args()
    torch.set_num_threads(1)
    record = report(a.source, a.study, a.name, a.motion)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
