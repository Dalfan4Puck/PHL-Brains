"""Run one red or blue skater in local CTU practice, or play all nine 1v1 rush and carry openings."""

import json
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from . import VARIANTS, skater


def situations(mode="1v1"):
    from research.brain.openings import openings

    return sorted(openings(mode, split="learn"), key=lambda q: q.id)


def rushes():
    return [q for q in situations() if q.kind in ("rush", "carry")]


def loose():
    return [q for q in situations() if q.kind.startswith("loose ")]


def extra():
    """Other practice starts, in a fixed order so both variants get the same dice."""
    ids = [
        "1v1-G078-24395",
        "1v1-G082-12045",
        "1v1-G074-11142",
        "1v1-G100-6421",
        "1v1-G070-23901",
        "1v1-G081-1476",
        "1v1-G060-480",
        "1v1-G101-25499",
        "1v1-G078-1410",
        "1v1-G098-30378",
        "1v1-G062-4428",
        "1v1-G074-6900",
        "1v1-G070-1692",
        "1v1-G072-12048",
    ]
    by_id = {x.id: x for x in situations()}
    return [by_id[name] for name in ids]


def play(folder, weights, opening, seat, seconds, seed, style, variant, *, actor=None):
    import torch

    from research.teamplay.play import leg

    torch.set_num_threads(1)
    s = opening.focus if seat == "focus" else (5 if seat == "blue" else 0)
    if s not in (0, 5) or not opening.roles[s]:
        raise ValueError("The requested seat has no skater")
    p = skater(weights, style, seed, variant) if actor is None else actor
    pair = (None, p) if s else (p, None)
    start = perf_counter()
    result = leg(folder, opening, seconds, *pair)
    mine, other = result["teams"][s // 5], result["teams"][1 - s // 5]

    def seconds_of(k):
        return round(mine[k] * 0.01, 2)

    report = dict(
        opening=opening.id,
        kind=opening.kind,
        side="blue" if s else "red",
        variant=variant,
        seconds=seconds,
        seed=seed,
        style=style,
        ticks=result["physics"]["ticks"],
        control=seconds_of("controlTicks"),
        moving=seconds_of("movingTicks"),
        opponent=round(other["controlTicks"] * 0.01, 2),
        boards=seconds_of("wallTicks"),
        net=seconds_of("netTicks"),
        kept=mine["keptMoves"],
        forehandTicks=mine["forehandTicks"],
        backhandTicks=mine["backhandTicks"],
        shots=mine["shots"],
        targets=mine["targets"],
        goals=mine["gf"],
        against=mine["ga"],
        events=[e for e in result["events"] if e["event"] == "shot" and e["actor"] == s],
        attempts=getattr(p, "events", []),
    )
    with (folder / "response.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(
        f"{opening.id} {report['side']}  {report['control']:.2f} s control, {report['moving']:.2f} moving, "
        f"{mine['shots']} shots, {mine['targets']} on target, goals {mine['gf']}-{mine['ga']}  ({perf_counter() - start:.1f} s)",
        flush=True,
    )
    return report


def main():
    arg = ArgumentParser(description=__doc__)
    todo = arg.add_mutually_exclusive_group()
    todo.add_argument("--list", action="store_true", help="show practice openings and their focal skater")
    todo.add_argument("--start", default="1v1-G077-20283", help="one 1v1 or 1v0 opening from --list")
    todo.add_argument(
        "--rushes",
        action="store_true",
        help="play the same nine 1v1 rushes and carries as the development run",
    )
    todo.add_argument("--extra", action="store_true", help="fourteen additional 14-second 1v1 starts")
    todo.add_argument("--loose", action="store_true", help="play all fifteen 7-second races to a loose puck")
    arg.add_argument("--side", choices=["red", "blue", "focus"], default="focus")
    arg.add_argument("--seconds", type=int, default=16, choices=range(1, 31), metavar="1..30")
    arg.add_argument("--seed", type=int, default=904)
    arg.add_argument("--style", choices=["good", "teacher"], default="teacher")
    arg.add_argument("--variant", choices=VARIANTS, default="full")
    arg.add_argument("--weights", type=Path, default=Path("local/response"))
    arg.add_argument("--out", type=Path, help="a fresh folder, e.g. local/first")
    a = arg.parse_args()
    if a.list:
        for m in ("1v0", "1v1"):
            for r in situations(m):
                print(r.id, "blue" if r.focus else "red", r.kind)
        return
    if a.out is None:
        arg.error("Choose a new output folder with --out")
    if a.out.exists():
        arg.error("Use a new output folder. Nothing will be replaced.")
    if a.rushes or a.loose or a.extra:
        results = []
        if a.extra:
            suite, seconds, seed = extra(), 14, 15232
        else:
            suite, seconds, seed = (loose(), 7, 950) if a.loose else (rushes(), 16, 900)
        for i, o in enumerate(suite):
            path = a.out / o.id
            results.append(play(path, a.weights, o, "focus", seconds, seed + i, "teacher", a.variant))
        with (a.out / "series.json").open("x", encoding="utf8") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        print(
            "Total",
            {
                k: round(sum(r[k] for r in results), 2)
                for k in [
                    "ticks",
                    "control",
                    "moving",
                    "opponent",
                    "net",
                    "boards",
                    "shots",
                    "targets",
                    "goals",
                    "against",
                ]
            },
        )
    else:
        if a.start[:3] not in ("1v0", "1v1"):
            arg.error("See --list for a 1v0 or 1v1 start")
        o = next((q for q in situations(a.start[:3]) if q.id == a.start), None)
        if o is None:
            arg.error("Unknown start. See --list")
        play(a.out, a.weights, o, a.side, a.seconds, a.seed, a.style, a.variant)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
