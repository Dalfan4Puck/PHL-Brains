"""Compare short wrist interventions while both fitted players react on CUDA.
Confidence comes from the unaltered branch's agreement with native practice.
Use only the reference CTU game to judge the trained player.
"""

from pathlib import Path
import time
import argparse
import numpy as np
import torch
from . import mind, choices, curl, arcs, court

# First controller correction in degrees in a common hand. No change is a choice.
STEPS = np.asarray(
    [
        (0, 0),
        (0, 2.8),
        (0, -2.8),
        (2, 0),
        (-2, 0),
        (0, 5.0),
        (0, -5.0),
        (3.8, 0),
        (-3.8, 0),
        (2.7, 3.8),
        (2.7, -3.8),
        (-2.7, 3.8),
        (-2.7, -3.8),
    ],
    "f",
)


@torch.inference_mode()
def build(a):
    t0 = time.monotonic()
    with np.load(a.court, allow_pickle=False) as z:
        hands = court.read(z, "hands", a.device)
        judge = court.read(z, "future", a.device)
    size = a.batch
    path = sorted(z for folder in a.source for z in folder.glob("ice-*/link-*.npz"))
    if a.limit:
        path = path[: a.limit]
    if not path:
        raise ValueError("Missing practice")
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    samples = []
    for f in path:
        b = choices.load_batch(f, reader, a.device, a.horizon)
        mask = (b["who"] > 0) & (b["tick"] >= 1) & (b["raw"][:, 29] < 3.55) & (b["raw"][:, 89] < 5.25)
        samples.append({k: v[mask] for k, v in b.items()})
    q = {k: np.concatenate([b[k] for b in samples]) for k in samples[0]}
    del samples
    if not np.isin(q["route"][:, 0], range(1, 41)).all() or (q["route"][:, 0] % 8 == 0).any():
        raise ValueError("Training only")
    print("choices", len(q["x"]), len(STEPS), "seconds", round(time.monotonic() - t0, 1), flush=True)
    machine = arcs.Steps(size * len(STEPS), a.device, not a.no_graph)
    out = []
    for clock in range(3):
        ids = np.flatnonzero(q["tick"] % 3 == clock)
        for i in range(0, len(ids), size):
            used = ids[i : i + size]
            padded = np.resize(used, size)
            d = {
                k: torch.as_tensor(q[k][padded], device=a.device)
                for k in ("rig", "disk", "aim", "keys", "seat", "who", "x", "truthX")
            }
            state = curl.evaluate(machine, d, clock, a.horizon, hands, judge, STEPS)
            out.append((used, *(p[: len(used)].cpu().numpy() for p in state)))
            if (len(out) - 1) % 20 == 0:
                print(clock, i, round(time.monotonic() - t0, 1), flush=True)
    ix, value, miss, pred = [np.concatenate(v) for v in zip(*out)]
    keep = {k: q[k][ix] for k in ("x", "route", "who", "tick", "pred", "raw")}
    label = q["truth"][ix][:, 2::3]
    if label.shape != pred.shape or not np.isfinite(value).all() or not np.isfinite(miss).all():
        raise ValueError("Invalid branch")
    agreement = pred == label
    print(
        "ownership",
        np.bincount(keep["who"]),
        "best",
        np.bincount(value.argmax(1), minlength=len(STEPS)),
        "error",
        np.median(miss, 0).round(3),
        "agreement",
        agreement.mean(0).round(3),
        "seconds",
        round(time.monotonic() - t0, 1),
        flush=True,
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **keep, value=value, miss=miss, agreement=agreement, options=STEPS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reader", "court", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=448)
    p.add_argument("--limit", type=int)
    p.add_argument("--no-graph", action="store_true")
    p.set_defaults(horizon=12)
    torch.set_num_threads(1)
    build(p.parse_args())
