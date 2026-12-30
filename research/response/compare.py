"""Report possession and motion diagnostics from recorded local practice pairs."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phl_brains.ctu import geometry, score


def face_change(fore, back, lateral, blade, a, b):
    """One point per controlled stretch. Require both the puck and the blade to travel."""
    if b - a < 25:
        return False
    for i in np.flatnonzero((fore | back)[a:b]) + a:
        after = slice(i + 10, min(i + 90, b - 7))
        cross = (fore[i] & back[after]) | (back[i] & fore[after])
        if np.any(
            cross & (abs(lateral[i] - lateral[after]) >= 0.58) & (abs(blade[i] - blade[after]) >= 0.58)
        ):
            return True
    return False


def match_key(d, q, ix, ticks):
    # The game may finish at a goal before the scheduled limit. Compare the
    # requested duration and seed where the runner saved them.
    report = d / "response.json"
    key = (q["initial"], q["roles"], ix)
    if not report.is_file():
        return (*key, ticks)
    meta = json.loads(report.read_bytes())
    limit = meta["seconds"] * 100
    if ticks != meta["ticks"] or ticks > limit or (ticks < limit and not q["goal"]):
        raise ValueError("Unexpected end of scored shift")
    return (*key, limit, meta["seed"], meta["style"])


def race(owner, contacts, ix, window=200):
    """First controlled impulse by either skater in a 1v1, then hold after that exact touch."""

    def first(seat):
        hit = (contacts[:window, seat, 0] > 0.5) & (contacts[:window, seat, 1] > 0.003) & (owner[:window] == seat)
        return int(np.argmax(hit)) if hit.any() else len(owner)

    our, other = first(ix), first(5 - ix)
    return {
        "won2s": int(our < other),
        "lost2s": int(other < our),
        "open2s": int(our == other),
        "secured2s": int(our < other and our + 50 <= len(owner) and np.all(owner[our : our + 50] == ix)),
    }


def reception(owner, contacts, ix, window=200):
    """Measure our first controlled hit whether we win or lose the race."""
    contact = contacts[:window, ix, 0] > 0.5
    hit = contact & (contacts[:window, ix, 1] > 0.003) & (owner[:window] == ix)
    start = int(np.argmax(hit)) if hit.any() else len(owner)
    return {
        "anyContact": int(contact.any()),
        "controlledHit": int(hit.any()),
        "heldFromHit": int(start + 50 <= len(owner) and np.all(owner[start:start+50] == ix)),
    }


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
    # Keep the original 0.80 s touch count. It does not check who got to the puck first.
    control["first"] = int(hit[:80].any())
    if all(q["roles"][j] for j in (0, 5)) and not any(q["roles"][j] for j in (1, 2, 3, 6, 7, 8)):
        control.update(race(owner, h, ix))
        for suffix, end in [("2s", 200), ("Shift", len(owner))]:
            control.update({k + suffix: v for k, v in reception(owner, h, ix, end).items()})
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
    fore = hit & (h[:, ix, 5] > 0)
    back = hit & (h[:, ix, 4] > 0)
    control["faceChanges"] = 0
    runs = []
    matches = []
    for a, b in np.flatnonzero(np.diff(np.r_[0, held, 0])).reshape(-1, 2):
        start = np.flatnonzero(hit[a:b])
        if not len(start):
            continue
        control["faceChanges"] += int(face_change(fore, back, lateral, blade, a, b))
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
    return q["start"], match_key(d, q, ix, len(t)), control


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
            raise ValueError("Unmatched opening, roles, side, duration, seed or style at " + key)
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
