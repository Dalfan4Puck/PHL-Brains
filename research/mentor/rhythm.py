"""Compare complete changes of direction under close control, using the same 30 Hz geometry for both sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from phl_brains.ctu import geometry as geo, tracking
from research import replays
from .audit import planned
from .results import PLAYERS

HUMANS = (1, 1, 2, 2, 3) * 2
N = 30


def carries(p, b, roles):
    """Reproduce tracking.track to keep interval boundaries. Check against its totals."""
    roles = np.asarray(roles)
    gap = geo.length(b[:, :, 7:10] - p[:, None, :3])
    gap[:, roles == 0] = np.inf
    order = np.partition(gap, 1, axis=1)
    t = np.arange(len(p))
    i = gap.argmin(1)
    slip = geo.length(b[t, i, 2:4] - p[:, [3, 5]])
    ok = (
        np.isin(roles[i], [1, 2])
        & (order[:, 0] < 0.88)
        & (order[:, 1] - order[:, 0] > 0.12)
        & (slip < 8)
        & (b[t, i, 19] < 0.5)
        & (p[:, 1] < 0.5)
    )
    return tracking.spells(np.where(ok, i, -1), gap)[0]


def reversal(move_tip, move_puck, tip=0.45, puck=0.22):
    """Find a stroke then its reverse. Each column is [body frame, first frame]."""

    def strokes(x, y):
        return (x >= tip).all(-1) & (y >= puck).all(-1)

    end = 21  # Leave the last nine samples of a full second in control.
    d = np.arange(end)
    duration = d[None, :] - d[:, None]
    valid = (duration >= 4) & (duration <= 18)
    x = move_tip[None, :end] - move_tip[:end, None]
    y = move_puck[None, :end] - move_puck[:end, None]
    left = strokes(-x, -y) & valid
    right = strokes(x, y) & valid
    # A shared turning point prevents counting the same path twice.
    turns = (left.any(0) & right.any(1)) | (right.any(0) & left.any(1))
    if not turns.any():
        return None
    middle = int(turns.argmax())
    a, b = (left, right) if left[:, middle].any() and right[middle].any() else (right, left)
    return [int(a[:, middle].argmax()), middle, int(b[middle].argmax())]


def trace(p, b, roles, a, i):
    q = b[a : a + N]
    body = q[:, i]
    right = body[:, [5, 4]] * np.array([1.0, -1.0], "f")
    blade = body[:, [7, 9]] - body[:, :2]
    puck = p[a : a + N, :][:, [0, 2]] - body[:, :2]

    def lateral(x):
        return np.column_stack([(x * right).sum(1), x @ right[0]])

    u, v = lateral(blade), lateral(puck)
    speed = geo.length(body[:, 2:4])
    hand = geo.length(np.diff(blade, axis=0)) * 30
    rival = [k for k, r in enumerate(roles) if r in (1, 2) and k // 5 != i // 5]
    space = geo.length(q[0, rival, :2] - body[0, :2]).min()
    rail = geo.board(body[:1, :2])[0][0]
    # The comparison by bin reweights the human examples. It cannot match expectations or teammates.
    pace = int(np.searchsorted([4, 6, 8], speed.mean(), side="right"))
    bucket = f"{pace}-{int(rail < 3)}-{int(space < 4)}"
    return dict(
        start=a,
        actor=i,
        bucket=bucket,
        speed=round(float(speed.mean()), 3),
        bladeSpeed=round(float(np.median(hand)), 3),
        bladeRange=round(float(np.ptp(u[:, 0])), 3),
        puckRange=round(float(np.ptp(v[:, 0])), 3),
        turn=reversal(u, v),
        wide=reversal(u, v, 0.58, 0.58),
    )


def examine(p, b, roles, take, expected=None):
    z = tracking.track(p, b, roles, details=True)
    if expected is not None and expected != z:
        raise ValueError("Published tracker mismatch")
    totals = Counter()
    for k in take:
        totals.update(z["skaters"][k])
    windows = []
    owned = 0
    for a, end, i in carries(p, b, roles):
        if i not in take:
            continue
        owned += end - a
        if end - a >= N:
            windows.append(trace(p, b, roles, a, i))
    if len(windows) != totals["sustained"] or owned != totals["possession"]:
        raise ValueError("Bad control boundaries")
    return totals, windows


def bot(folder, slot):
    data = json.loads((folder / "score.json").read_bytes())
    if data["controlled"] != [slot]:
        raise ValueError("Wrong slot")
    with np.load(folder / "tape.npz", allow_pickle=False) as z:
        x = z["b"][1:]
        p = z["f"][1:, 4:10]
    b = np.zeros((*x.shape[:2], 20), "f")
    b[:, :, :2] = x[:, :, [4, 6]]
    b[:, :, 2:4] = x[:, :, [11, 13]]
    b[:, :, 4:6] = geo.body_axes(x)[1]
    b[:, :, 7:10] = geo.blade(x)[0]
    b[:, :, 19] = x[:, :, 3]
    return examine(
        np.rint(p * 1000) / 1000, np.rint(b * 1000) / 1000, data["roles"], [slot], data["tracking"]
    )


def person(g):
    totals = Counter()
    samples = []
    take = [0, 1, 2, 3, 5, 6, 7, 8]
    for q in g.stretches():
        body = np.zeros((q.stop - q.start, 10, 20), "f")
        body[:, :, :13] = g.body[q]
        body[:, :, 19] = g.flag[q, :, 3]
        t, windows = examine(g.puck[q], body, HUMANS, take)
        totals.update(t)
        for w in windows:
            w["start"] += int(q.start)
        samples.extend(windows)
    return totals, samples


def stats(counts, windows):
    def rate(x, y):
        return round(x / y, 5) if y else None

    r = dict(counts)
    r.update(
        windows=len(windows),
        returns=sum(bool(w["turn"]) for w in windows),
        wideReturns=sum(bool(w["wide"]) for w in windows),
        keptPerTen=rate(counts["kept"] * 300, counts["possession"]),
        keptFraction=rate(counts["kept"], counts["moves"]),
    )
    if windows:
        for k in ("speed", "bladeSpeed", "bladeRange", "puckRange"):
            r[k] = round(float(np.median([w[k] for w in windows])), 3)
    return r


def matched(ref, clips):
    bins = defaultdict(list)
    for w in ref:
        bins[w["bucket"]].append(w)
    n = Counter(w["bucket"] for w in clips)
    keep = [k for k in n if bins[k]]
    count = sum(n[k] for k in keep)
    if not count:
        return {"matched": 0}
    out = {"matched": count, "leastBin": min(len(bins[k]) for k in keep)}
    for key in ["turn", "wide", "speed", "bladeSpeed", "bladeRange", "puckRange"]:

        def val(w):
            return float(bool(w[key])) if key in ("turn", "wide") else w[key]

        r = sum(n[k] * np.mean([val(w) for w in bins[k]]) for k in keep) / count
        s = np.mean([val(w) for w in clips if w["bucket"] in keep])
        out[key] = [round(float(x), 4) for x in [r, s]]
    return out


def run(root, arrays, current=False):
    replays.ARRAYS = arrays
    ref = []
    human = Counter()
    bygame = {}
    from .fresh import REPLICATION

    games = REPLICATION if current else [n for n in range(1, 41) if n % 8]
    for num in games:
        key = f"G{num:03d}"
        if not (arrays / (key + ".npz")).is_file():
            raise FileNotFoundError(key)
        game = replays.load(key)
        if str(game.build) != ("1692" if current else "1572"):
            raise ValueError(f"Unexpected build in {key}")
        t, w = person(game)
        bygame[key] = stats(t, w)
        human.update(t)
        ref.extend(w)
    out = dict(humans=stats(human, ref), byGame=bygame, players={})
    for player in PLAYERS:
        totals = Counter()
        windows = []
        byseat = {}
        for name, _, side, slot in planned(root, "comparison"):
            key = name + (":blue" if slot else ":red")
            t, w = bot(root / player / "comparison" / side / name, slot)
            totals.update(t)
            windows.extend(w)
            byseat[key] = dict(counts=stats(t, w), windows=w)
        out["players"][player] = dict(
            total=stats(totals, windows), matched=matched(ref, windows), bySeat=byseat
        )
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("packet", "arrays", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument(
        "--current", action="store_true", help="Use the 41 source games on B1692 as the 5v5 reference"
    )
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = run(a.packet, a.arrays, a.current)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print("PHL", result["humans"])
    for k, z in result["players"].items():
        print(k, z["total"], z["matched"])
