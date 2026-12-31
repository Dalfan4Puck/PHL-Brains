"""Compare pre-action estimates against the last completed physical sample.
No inferred possession ever changes the labels used to score actual play.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from phl_brains.ctu.protocol import timing


def matrix(y, p):
    if len(y) != len(p):
        raise ValueError("Unpaired reads")
    m = np.bincount((3 * y + p.argmax(1)).astype(int), minlength=9).reshape(3, 3)
    n = int(m.sum())
    acc = float(m.trace() / n) if n else None
    stats = dict(n=n, accuracy=acc, counts=m.tolist())
    for i, k in enumerate(("loose", "ours", "theirs")):
        stats[k] = dict(
            precision=float(m[i, i] / m[:, i].sum()) if m[:, i].sum() else None,
            recall=float(m[i, i] / m[i].sum()) if m[i].sum() else None,
        )
    return stats


def observed(row, seat, where):
    m = row["meta"]
    role = "carrier" if seat == m["carrier"] // 5 else "defender"
    rival = "defender" if role == "carrier" else "carrier"
    events = row["events"]
    labels = np.zeros(row["ticks"], "i1")
    for tag, current in enumerate((role, rival), 1):
        for a, b in events[current]["control"]:
            if labels[a:b].any():
                raise ValueError("Overlap between opponents")
            labels[a:b] = tag
    with np.load(where / "views.npz", allow_pickle=False) as z:
        if f"read_{seat}" not in z:
            return None
        record = z[f"read_{seat}"]
        obs = z["obs"][:, seat]
    with np.load(where / "tape.npz", allow_pickle=False) as z:
        commands = z["commands"][:, 5 * seat, :8]
    # Decision zero has no completed CTU sample. Later reads include
    # the results of prior actions, never that of the current decision.
    cut = np.cumsum([0] + [timing(j) for j in range(len(obs))])
    if cut[-1] != len(labels) or len(record) != len(obs) or len(commands) != len(obs):
        raise ValueError("Bad decision clock")
    current = cut[1:-1]
    raw = record[1:]
    truth = labels[current - 1]
    near = obs[1:, 17] < 3.5
    p = raw[:, :3]
    if not np.isfinite(raw).all() or not np.allclose(p.sum(1), 1, atol=1.0e-5):
        raise ValueError("Invalid estimate")
    guard = raw[:, 4] > 0.5
    protect = raw[:, 14] > 0.5
    delta = (commands[1:, :5] != raw[:, 5:10]).any(-1)
    onset = guard & ~(record[:-1, 4] > 0.5)
    touch = protect & ~(record[:-1, 14] > 0.5)
    stats = Counter()
    for name, mask, target in (
        ("press", guard, 2),
        ("protect", protect, 1),
        ("stepIn", onset, 2),
        ("shield", touch, 1),
    ):
        stats[name] = int(mask.sum())
        stats[name + "Correct"] = int((mask & (truth == target)).sum())
        stats[name + "Loose"] = int((mask & (truth == 0)).sum())
        stats[name + "Changed"] = int((mask & delta).sum())
    stats["conflict"] = int((guard & protect).sum())
    stats["swaps"] = int(bool(guard.any() and protect.any()))
    stats["changed"] = int(delta.any())
    stats["quickChallenge"] = int(bool((guard & near & (truth == 2)).any()))
    stats["n"] = 1
    # At a direct loss, how quickly does the new carrier's reader respond?
    # Include every 0.50 s interval, not just the first one or the winners.
    times = []
    for a, b in events[role]["control"]:
        if b - a < 50:
            continue
        active = (current > a) & (current <= min(b, a + 50))
        indices = current[active & (p[:, 1] > 0.5)]
        delay = int(indices[0] - a - 1) if len(indices) else None
        times.append(delay)
        stats["recoveries"] += 1
        stats["recognized"] += int(delay is not None)
        stats["latePress"] += int((guard & active & (current > a + 10)).any())
    for play in events[role]["hits"]:
        # The action used by the physics sample at the poke.
        j = int(np.searchsorted(cut, play["tick"], side="right") - 1)
        if j:
            stats["pokes"] += 1
            stats["readBeforePoke"] += int(record[j, 2] > 0.50)
            stats["pressAtPoke"] += int(record[j, 4] > 0.50)
    return role, truth, p, near, stats, times


def analyze(source, book):
    allrows = []
    for key, r in book.items():
        if r["meta"] != json.loads((source / key / "duel.json").read_text()):
            raise ValueError("Not the recorded player")
        for s in (0, 1):
            row = observed(r, s, source / key)
            if row is not None:
                allrows.append(row)
    out = {}
    for which in ("both", "defender", "carrier"):
        subset = [x for x in allrows if which == "both" or x[0] == which]
        if not subset:
            continue
        y, p, near = (np.concatenate(f) for f in list(zip(*subset))[1:4])
        total = Counter()
        delays = []
        for x in subset:
            total.update(x[4])
            delays.extend(t for t in x[5] if t is not None)
        out[which] = dict(
            all=matrix(y, p),
            near=matrix(y[near], p[near]),
            counts=dict(total),
            medianRecognitionMs=float(np.median(delays) * 10) if delays else None,
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "report", "out"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    r = analyze(a.source, json.loads(a.report.read_bytes())["byStart"])
    with a.out.open("x", encoding="utf8") as f:
        json.dump(r, f, indent=2, allow_nan=False)
    if r:
        print(r["both"], flush=True)
