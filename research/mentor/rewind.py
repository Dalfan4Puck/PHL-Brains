"""Rewind a recorded student response. Single command pulses with all other inputs held to tape."""

from pathlib import Path
from collections import Counter
import argparse
import numpy as np
from phl_brains.ctu import protocol, geometry, score
from research.flight.local import open_ice
from .play import schedule


def retarget(commands, j, slot, pitch, yaw):
    c = commands.copy()
    before, after = c[j - 1, slot, 6:8], c[j + 1, slot, 6:8]
    lim = np.array([11.5, 17.0])
    lo = np.maximum(np.maximum(before, after) - lim, [-25, -92.5])
    hi = np.minimum(np.minimum(before, after) + lim, [80, 92.5])
    c[j, slot, 6:8] = np.clip(c[j, slot, 6:8] + [pitch, yaw], lo, hi)
    return c


def simulate(ice, op, tape, commands, until, exact):
    p = op.reset(ice)
    frames = [p]
    raw = []
    t = 0
    for k, u in enumerate(commands[:until]):
        n = protocol.timing(k)
        w = tape["wrists"][t : t + n]
        seq = {int(i): w[:, i, 1:] for i in np.where(w[0, :, 0])[0]}
        p, batch = ice.interval(n, u, seq)
        raw.append(batch)
        frames.append(p)
        t += n
        if p.f[11]:
            break
    x = np.concatenate(raw)
    if not np.array_equal(x[:exact], tape["ticks"][:exact]):
        where = np.nonzero((x[:exact] != tape["ticks"][:exact]).any(-1))[0]
        raise ValueError(f"First mismatch at {where[0]} before pulse {exact}")
    st, h = score.samples(frames, x)
    return st, h, score.custody(x[:, 4:10], st, h), x


def effects(place, op, tape, side, collision):
    t = np.cumsum([0] + [protocol.timing(k) for k in range(len(tape["commands"]))])
    clash = int(np.searchsorted(t, collision, side="right") - 1)
    until = clash + 14
    if until >= len(t) or clash < 4:
        raise ValueError("Need room on both sides")
    j = 5 - side
    seen = set()
    for i in (clash - 1, clash - 2):
        for pitch in (0, 5, -5, 10, -10):
            for yaw in (0, 4, -4, 9, -9):
                raw = tape["commands"]
                c = retarget(raw, i, side, pitch, yaw)
                if c.tobytes() in seen:
                    continue
                seen.add(c.tobytes())
                first = int(t[i] if (pitch or yaw) else t[until])
                with open_ice(place / f"case-{len(seen):02d}") as ice:
                    st, h, a, tk = simulate(ice, op, tape, c, until, first)
                b = geometry.blade(st[:, side])[0]
                own = a == side
                other = a == j
                hit = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
                charge = hit[:, side] & own
                start = int(np.flatnonzero(charge)[0]) if charge.any() else len(own)
                sustain = int(np.argmax(np.r_[~own[start:], True]))
                q = slice(collision, collision + 25)
                this = hit[q, side] & hit[q, j]
                dp, dy = c[i, side, 6:8] - raw[i, side, 6:8]
                yield dict(
                    decision=int(i),
                    dp=round(float(dp), 3),
                    dy=round(float(dy), 3),
                    first=start,
                    held=sustain,
                    us=int(own[q].sum()),
                    red=int(other[q].sum()),
                    tie=int(this.sum()),
                    height=round(float(b[collision - 1, 1]), 3),
                    low=round(float(b[t[i] : collision, 1].min()), 3),
                    post=round(float(np.linalg.norm(tk[collision + 24, 4:7] - b[collision + 24])), 3),
                )


def main():
    import csv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--student", default="learner1")
    args = p.parse_args()
    op, _, seat, i = next(e for e in schedule("loose") if e[0].id == "1v1-G097-4749" and e[3] == 5)
    with np.load(
        args.root / args.student / "loose" / seat / op.id / "tape.npz", allow_pickle=False
    ) as f:
        tape = {k: f[k] for k in ("commands", "ticks", "wrists")}
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for a in effects(args.output, op, tape, i, 87):
        results.append(a)
        print(a, flush=True)
    with (args.output / "rewind.csv").open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(results[0])
    print(
        "holds by earlier decision",
        Counter(x["decision"] for x in results[1:] if x["held"] >= 50),
        "of",
        len(results) - 1,
    )
    for i in (25, 24):
        print(
            max(
                [x for x in results if x["decision"] == i],
                key=lambda z: (z["held"], z["us"], -z["post"]),
            )
        )


if __name__ == "__main__":
    main()
