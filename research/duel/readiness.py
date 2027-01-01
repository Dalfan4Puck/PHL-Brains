"""First offered turn after a recovery. Keep the two existing continuations intact."""

import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from . import balance, compare, crossover, lineplay, nexttouch, recount, replyclock


def grip(runs, n, length):
    """Continuous control at 100 Hz and whether the next nine controller reads agree."""
    ticks = replyclock.clock(n + 10)[n : n + 10]
    at = int(ticks[0])
    if at < 1 or length < ticks[-1] or length < at + 50:
        return None

    def ours(t):
        return any(lo <= t < hi for lo, hi in runs)

    end = next((hi for lo, hi in runs if lo <= at - 1 < hi), at)
    return dict(
        had=int(ours(at - 1)),
        stable=int(all(ours(t - 1) for t in ticks)),
        kept=min(50, end - at),
    )


def first(active, changed):
    """The command may have been the same for the first few reads of this move."""
    if changed < 0 or changed >= len(active):
        raise ValueError("Missing changed request")
    proposed = np.flatnonzero(active[:, 0] > 0)
    if not len(proposed) or active[changed, 0] <= 0:
        return None
    n = int(proposed[0])
    if n > changed or not np.array_equal(active[n : changed + 1, 2], np.arange(1, changed - n + 2)):
        return None
    return n


@torch.inference_mode()
def ready(model, o, cmd):
    """Use the last complete step, excluding the movement being considered."""
    if len(o) < 5:
        return dict(go=False, history=len(o))
    net, mu, sd = model
    x = nexttouch.observations(o[None], cmd[None])
    out, _ = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
    own, risk = out[0, -1, :2].sigmoid().tolist()
    return dict(go=balance.allow(len(o), own, risk), history=len(o), own=own, risk=risk)


def measure(source, folder, model):
    names = ("exchangeN", "exchangeW")
    legs = []
    for name in names:
        r = json.loads((folder / (name + "All.json")).read_bytes())["byStart"]
        recount.check_set(r, name)
        legs.append(r)
    keys, _ = compare.pairs(*legs)
    bad = set(crossover.read_flags(folder, "carryaway", legs[0]))
    changes = lineplay.read_changes(source / names[1], folder / "carryaway.csv", legs[1], "defender")
    counts = Counter()
    rows = {}
    for k in keys:
        if k in bad:
            counts["early"] += 1
            continue
        if k not in changes:
            counts["unchanged"] += 1
            continue
        path = source / names[1] / k
        r = legs[1][k]
        seat = 5 - r["meta"]["carrier"]
        j = seat // 5
        if json.loads((path / "duel.json").read_bytes()) != r["meta"]:
            raise ValueError("Wrong player")
        step = changes[k]["step"]
        with (
            np.load(path / "views.npz", allow_pickle=False) as f,
            np.load(path / "tape.npz", allow_pickle=False) as z,
        ):
            n = first(f["read_" + str(j)][:, 81:85], step)
            if n is None:
                counts["previous"] += 1
                continue
            if replyclock.clock(step)[step] != changes[k]["frame"]:
                raise ValueError("Decision clock drift")
            decision = ready(model, f["obs"][:n, j], z["commands"][:n, seat, :8])
        short = [grip(leg[k]["events"]["defender"]["control"], n, leg[k]["ticks"]) for leg in legs]
        if all(s is not None for s in short):
            if short[0]["had"] != short[1]["had"]:
                raise ValueError("Disagreement before turn")
            counts["short"] += 1
        else:
            short = None
        counts["turn" if decision["go"] else "wait"] += 1
        rows[k] = dict(**decision, step=step, short=short)
    totals = {}
    for label, take in (
        ("hold", lambda v: 0),
        ("turn", lambda v: 1),
        ("forecast", lambda v: int(v["go"])),
    ):
        x = sum(
            (np.array(lineplay.values(legs[take(rows[k])][k], "defender")) for k in rows),
            np.zeros(len(lineplay.METRICS), dtype=int),
        )
        short = [v["short"][take(v)] for v in rows.values() if v["short"]]
        totals[label] = dict(
            **dict(zip(lineplay.METRICS, x.tolist(), strict=True)),
            **{name: sum(q[name] for q in short) for name in ("had", "stable", "kept")},
        )
    counts["all"] = len(keys)
    for v in rows.values():
        if v["short"] and v["short"][0]["stable"] != v["short"][1]["stable"]:
            name = ("turn" if v["go"] else "wait") + (
                "Won" if v["short"][int(v["go"])]["stable"] else "Lost"
            )
            counts[name] += 1
    return dict(counts=counts, totals=totals, rows=rows)


def verify(source, rows, brain, wrist, learner):
    """Rebuild the original opponent-independent observation stream up to each proposal."""
    from . import run

    team = run.Team(brain, wrist)
    used = deferred = steps = 0
    for k, r in rows.items():
        a = source / "exchangeW" / k
        m = json.loads((a / "duel.json").read_bytes())
        pl = team.new(learner, m["seed"] + 1)
        pl.reset()
        seat = 5 - m["carrier"]
        with np.load(a / "views.npz") as z, np.load(a / "tape.npz") as f:
            records = z["obs"][:, seat // 5]
            cmd = f["commands"][:, seat, :8]
        x = np.zeros((4, records.shape[1]), "f")
        for t in range(r["history"] + 1):
            x[0] = records[t]
            if t == r["history"] and t >= 5:
                np.testing.assert_allclose(
                    (pl.balance.own, pl.balance.risk), (r["own"], r["risk"]), atol=1e-5
                )
            active = np.array([1, 0, 0, 0])
            q = pl.step(x, active)
            if t < r["history"] or r["go"]:
                np.testing.assert_allclose(q[0, :8], cmd[t], rtol=0, atol=1e-6, err_msg=str((k, t)))
            steps += 1
        if r["go"]:
            if not (pl.info[81] > 0 and pl.info[89] == 0):
                raise ValueError("Missed turn")
            used += 1
        else:
            if not (pl.info[89] == -41 and pl.info[92] > 0):
                raise ValueError("Unreported delay")
            deferred += 1
    return dict(used=used, deferred=deferred, steps=steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "records", "model", "result"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", type=Path, nargs=3, metavar=("BRAIN", "WRIST", "PLAYER"))
    a = p.parse_args()
    torch.set_num_threads(1)
    data = measure(a.source, a.records, nexttouch.load(a.model))
    if a.verify:
        data["verified"] = verify(a.source, data["rows"], *a.verify)
        print(data["verified"], flush=True)
    with a.result.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(data["counts"])
    for name, v in data["totals"].items():
        print(name, *[v[k] for k in "had stable kept margin moving skating strip flicks gf ga".split()])
