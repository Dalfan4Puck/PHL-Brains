"""Two decisions after a contested blade touch. A paired intervention, not a played match."""

from pathlib import Path
from collections import deque
from argparse import ArgumentParser
import csv
import numpy as np
from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import skater, protocol, score
from research.flight.local import open_ice
from research.brain.level import Guest
from .play import schedule
from .student import Motor, flip, LO, HI, LIMIT, reset_wrist

CASES = [
    ("loose", "1v1-G065-26470", 0, 306, 92),
    ("rush", "1v1-G071-23645", 0, 29, 9),
    ("rush", "1v1-G079-9583", 0, 153, 47),
    ("transfer", "1v1-G062-4428", 5, 26, 8),
]


def bounded(proposal, now, back, steps):
    lo = np.maximum(np.maximum(now - LIMIT, back - steps * LIMIT), LO)
    hi = np.minimum(np.minimum(now + LIMIT, back + steps * LIMIT), HI)
    if np.any(hi + 0.0001 < lo):
        raise ValueError("Infeasible step")
    q = np.clip(proposal, lo, hi)
    q[0] = np.rint(q[0])
    return q


def outcome(st, h, raw, slot, t):
    owner = score.custody(raw[:, 4:10], st, h)
    impulse = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    if not (impulse[t, slot] and impulse[t, 5 - slot]):
        raise ValueError("Expected contested contact")
    if len(raw) <= t + 25:
        raise ValueError("Incomplete recovery window")
    i = slice(t + 1, t + 26)
    alone = np.flatnonzero((impulse[i, slot] ^ impulse[i, 5 - slot]))
    a = int(alone[0] + t + 1) if len(alone) else -1
    first = -1 if a < 0 else (slot if impulse[a, slot] else 5 - slot)
    return dict(
        first=first,
        sample=a,
        us=int((owner[i] == slot).sum()),
        them=int((owner[i] == 5 - slot).sum()),
        owner25=int(owner[t + 25]),
        recovered=int((owner[i] == slot).any()),
    )


def run(ice, opening, slot, tie, at, tape, mode, weights):
    records = tape["commands"]
    n = len(records)
    window = at + 2
    if (
        not sum(protocol.timing(k) for k in range(at - 1))
        <= tie
        < sum(protocol.timing(k) for k in range(at))
    ):
        raise ValueError("Wrong timing")
    coach = Guest("link")
    pupil = Motor(weights)
    obs = deque(opening.b[-skater.LAG - 1 : -1], maxlen=skater.LAG)
    f = opening.reset(ice)
    frames = [f]
    raw = []
    acted = []
    step = 0
    for k in range(n):
        u = records[k].copy()
        length = protocol.timing(k)
        if k < window:
            view = skater.view(f.b, obs[0], f.f[4:10], opening.roles, slot, f.hold()[slot, :8], k, n)
            x = np.array([[view[z] for z in FIELDS[:152]]], "f")
            aim = (*f.aim[slot], f.b[slot, 35])
            if k == 0:
                coach.sit(view, aim)
            else:
                coach.hold(aim)
            want = coach.step(view)
            last = reset_wrist(x) if not k else pupil.old
            target = pupil.step(x, u[slot, :5][None])[0]
            if k >= at and mode != "tape":
                proposal = target if mode == "neural" else np.array([want[q] for q in CONTROLS[5:]])
                u[slot, 5:8] = bounded(
                    proposal, acted[-1][slot, 5:8], records[window, slot, 5:8], window - k
                )
            # Both policies retain the actual requests from the forced prefix.
            pupil.old = flip(x[:, 10]) * u[slot, 5:8]
            pupil.rate = pupil.old - last if k else np.zeros_like(last)
        obs.append(f.b)
        w = tape["wrists"][step : step + length]
        orders = {int(j): w[:, j, 1:] for j in np.where(w[0, :, 0])[0]}
        if slot in orders:
            raise ValueError("Substeps in active seat")
        f, r = ice.interval(length, u, orders)
        if (k < at or mode == "tape") and not np.array_equal(tape["ticks"][step : step + length], r):
            raise ValueError(f"Changed physics before evaluation, decision {k}")
        frames.append(f)
        acted.append(u)
        raw.append(r)
        step += len(r)
        if step >= tie + 26:
            break
    raw = np.concatenate(raw)
    st, h = score.samples(frames, raw)
    actions = np.stack(acted)
    delta = np.abs(actions[at:window, slot, 5:8] - records[at:window, slot, 5:8])
    info = outcome(st, h, raw, slot, tie)
    return dict(
        opening=opening.id,
        slot=slot,
        tie=tie,
        at=at,
        mode=mode,
        changed=int((delta > 0.00001).any(-1).sum()),
        **info,
    ), dict(
        ticks=raw,
        b=np.stack([q.b for q in frames]),
        f=np.stack([q.f for q in frames]),
        commands=actions,
        wrists=tape["wrists"][: len(raw)],
    )


def main():
    import torch

    torch.set_num_threads(1)
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("wrist", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    stats = []
    for group, name, slot, t, at in CASES:
        op, _, key, _ = next(r for r in schedule(group) if r[0].id == name and r[-1] == slot)
        src = a.root / "learner2" / group / key / name / "tape.npz"
        with np.load(src, allow_pickle=False) as f:
            tape = {k: f[k] for k in ("commands", "ticks", "wrists")}
        for mode in ["tape", "link", "neural"]:
            with open_ice(a.dest / f"{name}-{mode}") as ice:
                info, clip = run(ice, op, slot, t, at, tape, mode, a.wrist)
            print(info, flush=True)
            with (a.dest / f"{name}-{mode}.npz").open("xb") as f:
                np.savez_compressed(f, **clip)
            stats.append(info)
    with (a.dest / "recovery.csv").open("x", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, fieldnames=list(stats[0]))
        wr.writeheader()
        wr.writerows(stats)


if __name__ == "__main__":
    main()
