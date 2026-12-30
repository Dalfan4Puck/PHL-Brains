"""Report possession and motion diagnostics from recorded local practice pairs."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import geometry, score


def metrics(d):
    q = json.loads((d / "score.json").read_bytes())
    with np.load(d / "tape.npz", allow_pickle=False) as tape:
        z = {k: tape[k] for k in ("ticks", "b", "f", "commands")}
    ix = int(q["controlled"][0])
    if q["controlled"] != [ix] or ix not in (0, 5):
        raise ValueError("Expected one controlled skater")
    side = ix // 5
    ours = q["teams"][side]
    opp = q["teams"][1 - side]
    t = z["ticks"]
    states, h = score.samples([SimpleNamespace(b=b, f=f) for b, f in zip(z["b"], z["f"], strict=True)], t)
    owner = score.custody(t[:, 4:10], states, h)
    held = owner == ix
    impulse = (h[:, ix, 0] > 0.5) & (h[:, ix, 1] > 0.003)
    hit = impulse & held
    right, front = geometry.body_axes(states)
    lateral = np.sum((t[:, [4, 6]] - states[:, ix][:, [4, 6]]) * right[:, ix], axis=1)
    tip = geometry.blade(states)[0][:, ix]
    blade = np.sum((tip[:, [0, 2]] - states[:, ix][:, [4, 6]]) * right[:, ix], axis=1)
    forward = np.sum((t[:, [4, 6]] - states[:, ix][:, [4, 6]]) * front[:, ix], axis=1)
    control = Counter()
    control["ticks"] = len(t)
    control["first"] = int(hit[:80].any())
    control["moving"] = ours["movingTicks"]
    control["control"] = ours["controlTicks"]
    control["their"] = opp["controlTicks"]
    control["contactTicks"] = ours["wallTicks"] + ours["netTicks"]
    touching = (h[:, ix, 2] > 0) | (h[:, ix, 3] > 0)
    speed = np.linalg.norm(states[:, ix][:, [11, 13]], axis=1)
    control["slowContactTicks"] = int((touching & (speed < 1.5)).sum())
    control["back"] = ours["backhandTicks"]
    control["fore"] = ours["forehandTicks"]
    control["kept"] = ours["keptMoves"]
    control["shots"] = ours["shots"]
    control["targets"] = ours["targets"]
    control["gf"] = ours["gf"]
    control["ga"] = ours["ga"]
    command = z["commands"][:, ix, :]
    far = np.linalg.norm(z["b"][:-1, ix][:, [4, 6]] - z["f"][:-1, [4, 6]], axis=1) > 4.5
    jump = abs(np.diff(command[:, 7]))
    control["jumps"] = int((jump > 20).sum())
    control["away"] = int((jump[far[1:]] > 20).sum())
    control["onIce"] = int((tip[:, 1] < 0.18).sum())
    control["threat"] = int(
        (held & (np.hypot(t[:, 4], t[:, 6] - (1 - 2 * side) * geometry.NET) < 15.0)).sum()
    )
    runs = []
    matches = []
    for a, b in np.flatnonzero(np.diff(np.r_[0, held, 0])).reshape(-1, 2):
        start = np.flatnonzero(hit[a:b])
        if not len(start):
            continue
        minHit = a + start[0]
        runs.append([int(minHit), int(b - minHit)])
        for i in range(minHit, b - 13):
            if not hit[i] or forward[i] < 0.40:
                continue
            j = min(i + 75, b - 8)
            sweep = np.where(
                hit[i + 12 : j]
                & (np.abs(lateral[i + 12 : j] - lateral[i]) >= 0.85)
                & (np.abs(blade[i + 12 : j] - blade[i]) >= 0.8)
            )[0]
            if len(sweep):
                end = i + 12 + sweep[0]
                matches.append((int(i), int(end), int(b)))
                break
    control["over1"] = sum(dur >= 100 for _, dur in runs)
    control["over2"] = sum(dur >= 200 for _, dur in runs)
    control["sweeps"] = len(matches)
    control["longest"] = max((dur for _, dur in runs), default=0)
    return q["start"], (q["initial"], q["roles"], ix, len(t)), control


def series(folder):
    paths = [folder] if (folder / "score.json").exists() else sorted(folder.iterdir())
    out = {}
    for d in paths:
        if not (d / "score.json").is_file():
            continue
        key, meta, control = metrics(d)
        if key in out:
            raise ValueError("Duplicate start " + key)
        out[key] = (meta, control)
    if not out:
        raise ValueError("No completed shifts in " + str(folder))
    return out


def total(data):
    result = Counter()
    for _, c in data.values():
        result.update(c)
    result["longest"] = max(c["longest"] for _, c in data.values())
    return dict(result)


def paired(left, right):
    if set(left) != set(right):
        raise ValueError("Different openings")
    for key in left:
        if left[key][0] != right[key][0]:
            raise ValueError("Unmatched opening, roles, controlled side or length at " + key)
    return {k: right[k][1]["moving"] - v[1]["moving"] for k, v in left.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    opts = parser.parse_args()
    a, b = map(series, (opts.original, opts.candidate))
    diff = paired(a, b)
    print(
        json.dumps(
            dict(shifts=len(a), original=total(a), candidate=total(b), changeMovingTicks=diff), indent=2
        )
    )


if __name__ == "__main__":
    main()
