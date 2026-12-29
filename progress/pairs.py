"""See whether a change survives removal of any one of the paired starts.

Use with directories or result.json files. Requires standard Python only.
The published comparison guards apply before any numbers are calculated.
"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from phl_brains.ctu import compare, hockey


class Metric(NamedTuple):
    title: str
    key: str
    percent: bool = False


def measures(solo, mode=None):
    yield Metric("Goals / start" if solo else "Goal difference / pair", "margin")
    for k in (
        "free",
        "unresolved",
        "control",
        "keptControl",
        "keptPerMinute",
        "consistency",
        "passesPerMinute",
    ):
        if (solo or mode in ("1v1", "1v1-g")) and k == "passesPerMinute":
            continue
        yield Metric(hockey.NAMES[k], k, k in hockey.PERCENT)
    yield Metric("On target / team-minute", "targetRate")
    yield Metric("On target / shot", "targetShare", True)
    yield Metric("Edge or high / on target", "quality", True)
    yield Metric("High corners / team-minute", "cornerRate")
    yield Metric("8+ m on target / team-minute", "distanceRate")
    if not solo:
        yield Metric("Opposing targets / minute", "allowed")
    yield Metric("Forward seconds in control / start", "forwardTime")
    yield Metric("Forward moving in control (s / start)", "forwardMoving")
    yield Metric("Forward on boards (s / start)", "forwardWall")
    yield Metric("Forward on net frame (s / start)", "forwardNet")
    yield Metric("Forward kept / moves", "forwardHands", True)
    if not solo:
        yield Metric("Forward kept / pressured moves", "forwardPressure", True)


def split(doc):
    """Aggregate each start's two sides together before any deletion."""
    solo = doc["spec"]["solo"]
    groups = []
    for j, leg in enumerate(doc["legs"]):
        if j % 2 == 0:
            groups.append(Counter(pairs=1))
        if solo and j % 2:
            continue  # The fixed opponent performs its own solo trial.
        c = groups[-1]
        side = 0 if solo else j % 2
        c.update(hockey.totals(leg["tracking"], side))
        c["margin"] += leg["goal"] * (1 - 2 * side)
        c["ticks"] += leg["physics"]["ticks"]
        for skater in leg["metrics"][5 * side : 5 * side + 4]:
            for k in ("targets", "shots", "placed", "corners", "longTargets"):
                c["physics_" + k] += skater[k]
        other = 1 - side
        c["allowed"] += sum(x["targets"] for x in leg["metrics"][5 * other : 5 * other + 4])
        forward = leg["metrics"][5 * side]
        for k in (
            "controlTicks",
            "movingTicks",
            "wallTicks",
            "netTicks",
            "moves",
            "keptMoves",
            "pressuredMoves",
            "keptPressuredMoves",
        ):
            c["forward_" + k] += forward[k]
    return groups


def rates(c):
    perMinute = 6000 / c["ticks"]
    return dict(
        hockey.rates(c),
        margin=c["margin"] / c["pairs"],
        targetRate=c["physics_targets"] * perMinute,
        targetShare=hockey.fraction(c["physics_targets"], c["physics_shots"]),
        quality=hockey.fraction(c["physics_placed"], c["physics_targets"]),
        cornerRate=c["physics_corners"] * perMinute,
        distanceRate=c["physics_longTargets"] * perMinute,
        allowed=c["allowed"] * perMinute,
        forwardTime=c["forward_controlTicks"] / 100 / c["pairs"],
        forwardMoving=c["forward_movingTicks"] / 100 / c["pairs"],
        forwardWall=c["forward_wallTicks"] / 100 / c["pairs"],
        forwardNet=c["forward_netTicks"] / 100 / c["pairs"],
        forwardHands=hockey.fraction(c["forward_keptMoves"], c["forward_moves"]),
        forwardPressure=hockey.fraction(c["forward_keptPressuredMoves"], c["forward_pressuredMoves"]),
    )


def estimate(doc):
    groups = split(doc)
    total = Counter()
    for row in groups:
        total.update(row)
    values = rates(total)
    reduced = []
    if len(groups) > 1:
        for row in groups:
            # Counter subtraction with "-" drops negative margins. Keep
            # signed goal differences, including starts the player lost.
            part = total.copy()
            part.subtract(row)
            reduced.append(rates(part))
    return values, reduced


def difference(a, b):
    return None if a is None or b is None else b - a


def show(x, unit, change=False):
    if x is None:
        return "—"
    if abs(x) < (0.00005 if unit.percent else 0.005):
        x = 0.0
    if unit.percent:
        return f"{100 * x:+.2f} pp" if change else f"{100 * x:.2f}%"
    return f"{x:+.2f}" if change else f"{x:.2f}"


def table(base, trial, again=None):
    original, ref = estimate(base)
    test, drop = estimate(trial)
    repeat = estimate(again)[0] if again else None
    for metric in measures(base["spec"]["solo"], base["spec"]["mode"]):
        k = metric.key
        deltas = [difference(a[k], b[k]) for a, b in zip(ref, drop, strict=True)]
        usable = [d for d in deltas if d is not None]
        yield dict(
            metric=metric,
            original=original[k],
            trial=test[k],
            delta=difference(original[k], test[k]),
            repeat=difference(original[k], repeat[k]) if repeat else None,
            low=min(usable, default=None),
            high=max(usable, default=None),
            valid=len(usable),
            total=len(deltas),
        )


def comparable_leg(leg):
    """Keep every recorded value except each entry's brain digest.

    A different entry can produce exactly the same decisions on a shift.
    Both entry identities remain part of every validation and receipt.
    """
    players = [{k: v for k, v in player.items() if k != "brain"} for player in leg["players"]]
    return dict(leg, players=players)


def run(baseline, candidate, repeat=None):
    # Use the official exact same-build, same-schedule and opponent checks.
    # An optional control must additionally have the unmodified candidate.
    compare.compare(baseline, candidate)
    base, trial = compare.read(baseline), compare.read(candidate)
    again = None
    if repeat:
        compare.compare(baseline, repeat)
        again = compare.read(repeat)
        if again["spec"]["brains"] != base["spec"]["brains"]:
            raise ValueError("Use both of the original entries for --repeat.")
    same = base["spec"]["brains"] == trial["spec"]["brains"]
    identical = sum(
        a == b if same else comparable_leg(a) == comparable_leg(b)
        for a, b in zip(base["legs"], trial["legs"], strict=True)
    )
    exception = "" if same else " excluding only the entry IDs"
    pairs = len(base["spec"]["starts"])
    label = "Unchanged entries" if same else "Challenger vs baseline"
    lines = [
        f"**{label}** · {base['spec']['mode']} · {pairs} paired starts · {identical}/{2 * pairs} identical shift records{exception}.",
        "",
        "Changes are challenger minus baseline, or second run minus first for a repeat. Percent changes are in percentage points (pp).",
        "",
        "| Team measure unless noted | First | Second | Change | Drop one start |"
        + (" Control change |" if again else ""),
        "|:--|--:|--:|--:|--:|" + ("--:|" if again else ""),
    ]
    for row in table(base, trial, again):
        m = row["metric"]
        span = "—"
        if row["valid"]:
            span = show(row["low"], m, True) + " to " + show(row["high"], m, True)
            if row["valid"] != row["total"]:
                span += f" ({row['valid']}/{row['total']})"
        line = f"| {m.title} | {show(row['original'], m)} | {show(row['trial'], m)} | {show(row['delta'], m, True)} | {span} |"
        if again:
            line += " " + show(row["repeat"], m, True) + " |"
        lines.append(line)
    lines += [
        "",
        "Drop one start removes both legs of each start in turn and recalculates the pooled measurements. "
        "The bounds describe sensitivity to these particular starts. They do not estimate a confidence interval. "
        "A dash means there was no usable denominator or only one start.",
        "",
        "Control through passes uses 30 Hz replay estimates. Shots and the featured forward use 100 Hz contacts. "
        "Lower loose time and lower opposition targets are usually preferable. Inspect the film and opportunity counts.",
    ]
    if again:
        lines.append(
            "Control change repeats the first matchup unchanged. A single repeat cannot establish a noise threshold."
        )
    return "\n".join(lines)


def starts_at(t):
    """First physics tick using decision t, under the 3, 4, 3 schedule."""
    return (10 * t + 1) // 3


def first_difference(a, b):
    import numpy as np

    length = min(len(a), len(b))
    different = np.flatnonzero((a[:length] != b[:length]).reshape(length, -1).any(axis=1))
    return int(different[0]) if len(different) else None


def changes(first, second):
    """Compare *applied* controls, fine wrist plans, and native states separately."""
    values = {}
    for field in ("commands", "wrists", "ticks"):
        k = first_difference(first[field], second[field])
        values[field] = starts_at(k) if k is not None and field == "commands" else k
    return values


def locate(first, second):
    """Local-only companion to the counters. Load tapes only when requested."""
    import numpy as np

    from phl_brains.ctu import series

    compare.compare(first, second)
    dirs = [Path(first), Path(second)]
    if not all(p.is_dir() for p in dirs):
        raise ValueError("--locate requires two local directories recorded with --tapes.")
    docs = [compare.read(p) for p in dirs]
    if not all(d["spec"]["tapes"] and d["spec"]["traces"] for d in docs):
        raise ValueError("Run with --tapes and the default observation logs.")
    lines = [
        "### Earliest recorded differences",
        "",
        "Times are the beginning of the first differing 100 Hz interval. A dash means equal through the shorter recording. Commands and fine wrist plans are compared across every player. A native difference can precede a change in controls.",
        "",
        "| Start | Shift | Commands | Wrists | Native state |",
        "|:--|--:|--:|--:|--:|",
    ]
    for j, leg in enumerate(docs[0]["legs"]):
        sources = []
        for directory, record in zip(dirs, docs, strict=True):
            receipt = series.load_receipt(directory, record["spec"], j)
            if receipt["result"] != record["legs"][j]:
                raise ValueError("Shift record differs from local receipt.")
            src = directory / receipt["directory"] / "tape.npz"
            with np.load(src, allow_pickle=False) as archive:
                data = {k: archive[k] for k in ("ticks", "commands", "wrists")}
            n = receipt["result"]["frames"]
            ticks = starts_at(n)
            if (
                data["ticks"].shape != (ticks, 623)
                or data["commands"].shape != (n, 10, 12)
                or data["wrists"].shape != (ticks, 10, 4)
                or not all(np.isfinite(x).all() for x in data.values())
            ):
                raise ValueError("Bad local tape dimensions or values.")
            sources.append(data)
        delta = changes(*sources)
        fields = ["—" if i is None else f"{i / 100:.2f} s" for i in delta.values()]
        lines.append(f"| {leg['start']} | {j + 1} | " + " | ".join(fields) + " |")
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--repeat", type=Path, help="Additional complete repeat of the first matchup")
    parser.add_argument(
        "--locate",
        action="store_true",
        help="Trace both local --tapes runs to their first differing command or physics tick. Requires NumPy.",
    )
    parser.add_argument(
        "--film", type=Path, help="Save a new self-contained comparison .html with aligned 30 Hz replays."
    )
    args = parser.parse_args()
    try:
        text = run(args.first, args.second, args.repeat)
        if args.locate:
            text += "\n\n" + locate(args.first, args.second)
        if args.film:
            from . import change

            change.write(args.first, args.second, args.film)
        print(text)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
