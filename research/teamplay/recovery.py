"""Verify the off-puck replay experiment, including events before the first change."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import io
import json

import numpy as np

from examples.drive.duels import verified
from examples.flow import records
from examples.release import _read
from phl_brains import FIELDS
from phl_brains.ctu import series
from .play import totals

BASE = records.BASE.replace("ctu-flow-v1", "ctu-recovery-v1")
ASSETS = {
    "exit-inputs.npz": [3612364, "c645d26402a76991b69e0bcf34dfd38ef3b80bdeb1684df086e3016de1168844"],
    "exit.json": [137967, "1fe83405e6f7dda07aa7387ef8878ff186778ce953c5b5284cf732bc865c9fd5"],
    "exit.zip": [24389438, "4e5561966f4b4a533b0fdddd428e0a7e27a7ad21b7af9eea8e4e33c06f3acc52"],
    "lanes-inputs.npz": [3720580, "3de166916d3c4010e204d3deb7e4e550e524fe25d3e0a1b02f618f742972374d"],
    "lanes.json": [138987, "abee7e157fbd7bf47d2893bc95cb057e4c2836597ecef464b2bd6ea0c00226c6"],
    "lanes.zip": [25077813, "ab36a34971db4ddd7f4c85ac4a83e86ba9feb88e9936a0eb93bdd0356d00513c"],
}
NAMES = ("active", "exit", "lanes")
PAIRS = (5, 6)
DEFAULT = Path("local/flow")


def shifts(name, folder=DEFAULT, *, fetch=False, audit=False):
    """Yield the 1-based leg, outcomes, full tape and the player's observed rows."""
    if name == "active":
        yield from records.shifts(folder, fetch, style=name, audit=audit)
        return
    if name not in NAMES:
        raise ValueError("Unknown skater")

    def read(suffix):
        return verified(folder, name + suffix, fetch, assets=ASSETS, base=BASE)

    info = json.loads(read(".json"))
    legs = info["legs"]
    if len(legs) != 12 or info["candidate"].lower() != name or info["opponent"] != "Gather":
        raise ValueError("Unexpected replay")
    n = sum(leg["frames"] for leg in legs)
    key = name + "-inputs.npz"
    read("-inputs.npz")
    d = _read(
        Path(folder) / key, ASSETS[key][1], {"obs": ("<f8", (n, len(FIELDS))), "offset": ("<i4", (13,))}
    )
    if d["offset"][0] != 0 or not np.array_equal(np.diff(d["offset"]), [leg["frames"] for leg in legs]):
        raise ValueError("Inconsistent input lengths")
    with ZipFile(io.BytesIO(read(".zip"))) as z:
        if z.namelist() != [f"leg-{j:02d}.npz" for j in range(1, 13)]:
            raise ValueError("Invalid list of shifts")
        for j, leg in enumerate(legs, 1):
            tape = io.BytesIO(z.read(f"leg-{j:02d}.npz"))
            if audit:
                series.audit_tape(tape, leg)
                tape.seek(0)
            with np.load(tape, allow_pickle=False) as f:
                a, b = d["offset"][j - 1 : j + 1]
                yield j, leg, dict(f), d["obs"][a:b]


def events(tape, slot):
    """Boolean tick masks. Metrics for analysis only, never passed to the skater."""
    ticks = tape["ticks"]
    roster = ticks[:, 19:619].reshape(-1, 10, 60)
    player = roster[:, slot]
    xy = player[:, [4, 6]]
    speed = np.linalg.norm(player[:, [11, 13]], axis=1)
    distance = np.linalg.norm(xy - ticks[:, [4, 6]], axis=1)

    def near(k, r):
        return np.linalg.norm(xy - roster[:, k][:, [4, 6]], axis=1) < r

    slow = (speed < 1.35) & (distance > 2.8)
    hit = player[:, 53] > 0
    goalie = near(9 - slot, 1.2)
    rival = near(5 - slot, 0.95)
    cage = (
        np.hypot(
            np.maximum(0.0, np.maximum(abs(xy[:, 1]) - 41.61, 39.90 - abs(xy[:, 1]))),
            np.maximum(0.0, abs(xy[:, 0]) - 1.70),
        )
        < 0.88
    )
    hazard = slow & (hit | goalie | rival | cage | (player[:, 52] > 0))
    lengths = np.resize(np.array([3, 4, 3]), len(tape["commands"]))
    push = np.repeat(tape["commands"][:, slot, 1], lengths)[: len(ticks)] > 0
    return dict(
        slowOff=slow,
        stalled=hazard,
        atNet=slow & hit,
        byKeeper=slow & goalie,
        pushing=hazard & push,
        sprinting=hazard & (player[:, 19] > 0),
    )


def divergence(a, b, slot):
    """Compare recorded commands, wrists and 100 Hz state up to the first change."""

    def first(key):
        m = min(len(a[key]), len(b[key]))
        idx = np.flatnonzero((a[key][:m] != b[key][:m]).reshape(m, -1).any(1))
        return int(idx[0]) if len(idx) else None

    def before(delta, limit):
        return delta is not None and delta < limit

    t = first("commands")
    tick = first("ticks")
    wrist = first("wrists")
    if t is None:
        if tick is not None or wrist is not None or len(a["ticks"]) != len(b["ticks"]):
            return "physics", None
        return "same", None
    start = round(t * 10 / 3)
    if before(tick, start) or before(wrist, start):
        return "physics", t
    changes = a["commands"][t] != b["commands"][t]
    controlled = changes[slot, :5].any()
    changes[slot, :5] = False
    return ("skating" if controlled and not changes.any() else "other"), t


def study(folder=DEFAULT, *, fetch=False, audit=False, check=False):
    if check:
        from .exit import Exit

        bots = [Exit(release="finish", lanes=n == "lanes") for n in NAMES[1:]]
    result = {n: Counter() for n in NAMES}
    pairs = {n: Counter() for n in NAMES}
    sources = [shifts(n, folder, fetch=fetch, audit=audit) for n in NAMES]
    changes = []
    for run in zip(*sources, strict=True):
        j, ref, baseline, _ = run[0]
        slot = ((j - 1) % 2) * 5
        for i, (name, (k, leg, tape, x)) in enumerate(zip(NAMES, run, strict=True)):
            if (j, ref["initial"], ref["pose"], ref["roles"]) != (
                k,
                leg["initial"],
                leg["pose"],
                leg["roles"],
            ):
                raise ValueError("Starts differ")
            stats = totals(leg, slot // 5)
            stats.update({m: int(v.sum()) for m, v in events(tape, slot).items()})
            stats.update(decisions=len(x), ticks=len(tape["ticks"]))
            result[name].update(stats)
            if j in PAIRS:
                pairs[name].update(stats)
            if i:
                change, t = divergence(baseline, tape, slot)
                changes.append((name, j, change, t))
                if check:
                    requests = []
                    error = records.check_controls(
                        bots[i - 1], x, tape["commands"][:, slot, :8], requests=requests
                    )
                    if error is not None:
                        raise ValueError(f"{name} leg {j}, first difference {error[0]}")
                    result[name]["matched"] += len(x)
                    result[name]["requests"] += len(requests)
    return result, pairs, changes


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--check", action="store_true", help="Replay the added players. Requires optional Finish.")
    opt = p.parse_args()
    results, pairs, changes = study(opt.folder, fetch=opt.fetch, audit=opt.audit, check=opt.check)
    for title, table in [("All 12 shifts", results), ("Two rush shifts", pairs)]:
        print(title)
        print("player  stalled  at-net  pushing  custody  moving  shots  on-target  goals")
        for name, a in table.items():
            print(
                name,
                *(
                    f"{a[k] / 100:.2f}"
                    for k in ("stalled", "atNet", "pushing", "controlTicks", "movingTicks")
                ),
                a["shots"],
                a["targets"],
                f"{a['gf']}-{a['ga']}",
            )
    for name in NAMES[1:]:
        if opt.check:
            print(
                name,
                results[name]["matched"],
                "decisions matched,",
                results[name]["requests"],
                "swing requests",
            )
        print(
            name,
            *(f"{j} {kind}" + (f" @ {t}" if t is not None else "") for n, j, kind, t in changes if n == name),
            sep=" | ",
        )


if __name__ == "__main__":
    main()
