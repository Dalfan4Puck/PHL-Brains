"""Check for unpaired physics or stale control assignments before interpreting differences."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
from phl_brains.ctu.protocol import timing
from .compare import pairs


def first(a, b):
    if a.dtype != b.dtype or a.shape[1:] != b.shape[1:]:
        raise ValueError("Different tape layouts")
    n = min(len(a), len(b))
    if n == 0:
        return 0
    different = np.flatnonzero(
        (np.ascontiguousarray(a[:n]).view("u1") != np.ascontiguousarray(b[:n]).view("u1"))
        .reshape(n, -1)
        .any(1)
    )
    return int(different[0]) if len(different) else n


def logs(directory):
    return {
        f.parent.name: dict(
            meta=json.loads(f.read_text()),
            initial=json.loads((f.parent / "score.json").read_text())["initial"],
        )
        for f in sorted(directory.glob("*/duel.json"))
    }


def check(left, right, full=False, only=None):
    a, b = logs(left), logs(right)
    if only is not None:
        a, b = {only: a[only]}, {only: b[only]}
    keys, _ = pairs(a, b, full)
    out = []
    for k in keys:
        with (
            np.load(left / k / "tape.npz", allow_pickle=False) as old,
            np.load(right / k / "tape.npz", allow_pickle=False) as new,
        ):
            x, y = old["commands"], new["commands"]
            n = min(len(x), len(y))
            first_command = first(x, y)
            first_impact = sum(timing(i) for i in range(first_command))
            before = []
            for name in ("ticks", "wrists", "b", "f", "spin", "extra"):
                count = first_impact if name in ("ticks", "wrists") else first_command + 1
                m, z = old[name], new[name]
                if first(m[:count], z[:count]) < count:
                    before.append(name)
                if n == first_command and len(m) != len(z):
                    before.append(name + ".length")
            if first_command == n and len(x) != len(y):
                before.append("commands.length")
            u, v = old["ticks"], new["ticks"]
            diff = first(u, v)
            steady = diff == len(u) == len(v)
            if first_command < n:
                changed = (x[first_command].view("u1") != y[first_command].view("u1")).any(-1)
                legal = {
                    a[k]["meta"]["carrier"] ^ int(5 * t)
                    for t, (old_hash, new_hash) in enumerate(
                        zip(a[k]["meta"]["players"], b[k]["meta"]["players"], strict=True)
                    )
                    if old_hash != new_hash
                }
                if not set(np.flatnonzero(changed)) <= legal:
                    before.append("wrongSkater")
                seat = ",".join(str(i) for i in np.flatnonzero(changed))
            else:
                seat = ""
        out.append(
            dict(
                pair=k,
                opening=a[k]["meta"]["opening"],
                carrier=a[k]["meta"]["carrier"],
                earliestDifferentCommand=first_command if first_command < n else "",
                changedSeats=seat,
                earliestPossibleTick=first_impact,
                identicalPhysicsTicks=diff,
                early=int(bool(before)),
                reasons=",".join(before),
                identical=int(steady),
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("left", "right", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    rows = check(a.left, a.right, a.full)
    with a.out.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        len(rows), "early", sum(r["early"] for r in rows), "identical", sum(r["identical"] for r in rows)
    )
