"""Was the first player sent after a loose puck first to touch it?

Read only the two published LEVEL archives, without extraction, models or CTU.
This is an additional question inspired by the Calibrated Ghosts recount in #18.
"""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

DIGESTS = (
    "c1f77617bce6c393ff286a12c35124abd5a20ba75f3e8df99819103a11bbc085",
    "ceb16b826c3de8b568c3ed61f73e3dee7773ce1b79158a5da466c13e69e0fd53",
)
LABELS = ("anyTouch", "firstTouch", "followUp")


def archive(path, digest):
    if path.stat().st_size > 45_000_000:
        raise ValueError("Unexpected archive size")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected the published archive at {path}")
    result = {}
    with ZipFile(BytesIO(data)) as z:
        for f in sorted(z.namelist()):
            if not re.fullmatch(r"shifts/[0-9]{4}\.json", f):
                continue
            q = json.loads(z.read(f))
            key = (q["start"], q["ours"])
            if q["format"] != "phl.brain.level.v1" or not q["game"] or q["rink"] or key in result:
                raise ValueError(f"Unexpected record {f}")
            result[key] = (q, z.read(f[:-4] + "npz"))
    return result


def first_guest(who, seat, expected):
    times, slots = np.nonzero(who > 0)
    if len(times) != expected or (slots // 5 != seat).any() or len(np.unique(times)) != len(times):
        raise ValueError("Guest assignment differs from the recorded experiment")
    if len(times):
        return int(times[0]), int(slots[0])
    return None


def matched(a, b, start):
    # Data through decision start. Commands and contact arrays describe the
    # following interval. Compare these only up to the decision before start.
    for key in ("puck", "body", "flag", "aim"):
        if not np.array_equal(a[key][: start + 1], b[key][: start + 1]):
            return False
    for key in ("roles", "hand"):
        if not np.array_equal(a[key], b[key]):
            return False
    return all(np.array_equal(a[k][:start], b[k][:start]) for k in ("commands", "hit"))


def contacts(hit, who, start, slot, quiet_frames=0):
    """Physical contacts in the first 60 decisions, then follow the first hit."""
    if hit.shape != who.shape or hit.ndim != 2 or hit.shape[1] != 10:
        raise ValueError("Expected contact and controller rows for ten seats")
    if not 0 <= quiet_frames < 15:
        raise ValueError("Use 0 to 14 full intervals between qualifying contacts")
    active = who[:, slot] > 0
    tap = hit > 0.003
    end = min(start + 60, len(hit))
    any_touch = (tap[start:end, slot] & active[start:end]).any()
    seen = np.flatnonzero(tap[start:end].any(1))
    first = follow = False
    if len(seen):
        t = start + seen[0]
        first = bool(active[t] and tap[t, slot] and tap[t].sum() == 1)
        if first:
            last = t
            for j in range(t + 1, min(t + 16, len(tap))):
                if np.delete(tap[j], slot).any() or not active[j]:
                    break
                if tap[j, slot]:
                    if j >= t + 3 and j - last > quiet_frames:
                        follow = True
                        break
                    last = j
    return np.array([any_touch, first, follow], dtype=int)


def extract(left, right, quiet_frames=0):
    common = left.keys() & right.keys()
    both = sorted(k for k in common if (k[0], 1 - k[1]) in common)
    flags = Counter()
    rows = []
    for key in both:
        _, side = key
        (qa, x), (qb, y) = left[key], right[key]
        with np.load(BytesIO(x), allow_pickle=False) as a, np.load(BytesIO(y), allow_pickle=False) as b:
            where = first_guest(a["who"], side, qa["guest"])
            other = first_guest(b["who"], side, qb["guest"])
            if where != other:
                flags["differentFirstGuest"] += 1
                continue
            if where is None:
                flags["noGuest"] += 1
                if a.files != b.files or not all(np.array_equal(a[k], b[k]) for k in a.files):
                    flags["noGuestDifferentTapes"] += 1
                continue
            if not matched(a, b, where[0]):
                flags["differentHistory"] += 1
                continue
            rows.append(
                (key, *[contacts(d["hit"], d["who"], *where, quiet_frames=quiet_frames) for d in (a, b)])
            )
    return len(both), dict(flags), rows


def report(rows, draws=10000):
    if not rows:
        raise ValueError("No matching guest opportunities")
    groups = np.array([k[0].split("-")[1] for k, _, _ in rows])
    games = np.unique(groups)
    n = len(games)
    old, new = np.array([(a, b) for _, a, b in rows]).transpose(1, 0, 2)
    difference = new - old
    # A shift is eligible only when the first guest actually played. Keep
    # every eligible shift in a source game together during resampling.
    counts = np.random.default_rng(20261230).multinomial(n, np.full(n, 1 / n), size=draws)
    w = counts @ (games[:, None] == groups)
    estimates = w @ difference / w.sum(1, keepdims=True)
    interval = np.quantile(estimates, [0.05, 0.95], axis=0)
    data = dict(shifts=len(rows), games=n)
    for j, metric in enumerate(LABELS):
        d = difference[:, j]
        data[metric] = dict(
            level2=int(sum(old[:, j])),
            level3=int(sum(new[:, j])),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            percentagePoints=round(float(d.mean() * 100), 2),
            range90=np.round(interval[:, j] * 100, 2).tolist(),
        )
    return data


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--quiet-frames",
        type=int,
        default=0,
        choices=range(15),
        help="Require this many full 30 Hz intervals without a qualifying impulse before a follow-up",
    )
    args = parser.parse_args()
    folder = args.directory
    shifts, flags, rows = extract(
        *(archive(folder / f"level-{j}.zip", digest) for j, digest in enumerate(DIGESTS, 2)),
        quiet_frames=args.quiet_frames,
    )
    print(
        json.dumps(
            dict(
                quietFrames=args.quiet_frames,
                completeColourShifts=shifts,
                flags=flags,
                overall=report(rows),
                five=report([x for x in rows if x[0][0].startswith("5v5-")]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
