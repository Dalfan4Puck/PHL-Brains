"""Time offline advice on active seats in a public apprentice archive."""

import argparse
import io
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .teacher import Incoming, SLOTS


def measure(data, teachers):
    p, b, f, h, r = [data[a] for a in ("puck", "body", "flag", "hand", "roles")]
    past_b, past_f = data["body_past"], data["flag_past"]
    for slot, teacher in teachers.items():
        if r[slot] not in (1, 2):
            continue
        for j in range(len(p)):
            start = time.perf_counter_ns()
            if j == 0:
                command, speak = teacher.begin(
                    0, np.repeat(p[:1], len(past_b)+1, 0),
                    np.concatenate((past_b, b[:1])), np.concatenate((past_f, f[:1])), h, r,
                )
            else:
                command, speak = teacher.step(0, p[j], b[j], f[j])
            elapsed = (time.perf_counter_ns()-start)*1e-6
            if command.shape != (8,) or not np.isfinite(command).all():
                raise ValueError("Invalid teacher output")
            yield speak, elapsed


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--weights", type=Path, default=Path("local/response"))
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--settle", type=int, default=0)
    args = ap.parse_args()
    if args.count < 1:
        ap.error("Choose a positive number of shifts")
    torch.set_num_threads(1)
    teachers = {s: Incoming(seat=s, weights=args.weights, settle=args.settle) for s in SLOTS}
    times = []
    with ZipFile(args.archive) as z:
        names = [n for n in z.namelist() if n.startswith("advice/") and n.endswith(".npz")]
        if len(names) < args.count:
            ap.error(f"Archive includes only {len(names)} advice shifts")
        for name in names[:args.count]:
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as data:
                rows = list(measure(data, teachers))
            print(name, len(rows), sum(int(row[0]) for row in rows), flush=True)
            times.extend(rows)
    for label, target in [("all", None), ("lesson", True), ("silent", False)]:
        ms = [elapsed for yes, elapsed in times if target is None or yes == target]
        if ms:
            print(label, len(ms), "mean ms", round(float(np.mean(ms)), 4),
                  "p50 p95 p99", np.quantile(ms, [.5, .95, .99]).round(3))
        else:
            print(label, 0)


if __name__ == "__main__":
    main()
