"""Ask how much a result can tell us. Standard library only.

python -m phl_brains evidence report dev.json
python -m phl_brains evidence power
python -m phl_brains evidence series BASE.json TRIAL.json
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
from statistics import NormalDist, mean
import sys

FEW_GAMES = 10
MAX_SHIFTS = 1_000_000

# 552 goals estimated from shift endings in 1,948.3 minutes of the 120 training
# games (packs 1-12). Both teams together. Recordings have no native goal event.
GOALS_PER_MINUTE = 0.2833

# From 3,440 separate 30-second windows of the same games, using the 30 Hz tracker.
# name: (one team's mean, variance of the team difference inside 30 s windows,
#        variance of the full-game team difference divided by its 30 s windows)
HUMAN = {
    "On-frame paths": (0.1177, 0.236, 0.375),
    "Hard shot attempts": (0.4513, 0.990, 1.345),
    "Completed passes": (0.2703, 0.614, 0.863),
    "Retained handles": (4.1106, 38.921, 91.509),
    "Control time (frames)": (126.911, 21267.8, 42403.7),
}
# Share of loose time: mean, variance across windows, full-game variance per window.
UNRESOLVED = (0.6894, 0.013034, 0.030453)

# Two-sided 95% points of Student's t for 1 to 30 degrees of freedom.
T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)

# key: (label, unit, direction that helps)
MEASURES = {
    "goals": ("Goals", "goals", 1),
    "targets": ("On-frame paths", "paths", 1),
    "control": ("Share of controlled time", "points", 1),
    "unresolved": ("Loose outside completed plays", "points", -1),
    "kept": ("Retained handles", "handles", 1),
    "passes": ("Completed passes", "passes", 1),
}


def sign_test(gained, lost):
    """Exact two-sided McNemar test on the cases that changed."""
    if gained < 0 or lost < 0:
        raise ValueError("Counts cannot be negative.")
    n = gained + lost
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1.0, 2 * tail / 2**n)


def sign_flip(values):
    """Exact two-sided permutation test. Each integer change may flip its sign.

    It assumes separate units, and that a change with no effect is as likely up as down.
    """
    if any(type(v) is not int for v in values):
        raise ValueError("The exact test needs whole numbers.")
    ways = Counter({0: 1})
    for v in values:
        if v:
            following = Counter()
            for total, count in ways.items():
                following[total + v] += count
                following[total - v] += count
            ways = following
    observed = abs(sum(values))
    return sum(c for total, c in ways.items() if abs(total) >= observed) / sum(ways.values())


def cluster_interval(groups):
    """95% t interval for the mean over cases, with the game as the unit.

    It allows for races inside one game being related. One game gives no interval.
    With equal games this is the ordinary t interval on the game means.
    """
    if not groups or not all(groups):
        raise ValueError("Use at least one non-empty game.")
    k = len(groups)
    if k < 2:
        return None
    count = sum(map(len, groups))
    middle = sum(map(sum, groups)) / count
    drift = sum((sum(g) - len(g) * middle) ** 2 for g in groups)
    half = T95[min(k - 1, len(T95)) - 1] * math.sqrt(k / (k - 1) * drift) / count
    return middle - half, middle + half


def read_json(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not a JSON file. Unpack it first if it is compressed.") from error


def analyze_bench(doc):
    """Check a pickup report and measure how repeatable its change looks across games."""
    try:
        if not str(doc["benchmark"]).startswith("pickup-"):
            raise ValueError("Expected a pickup report.")
        cases = doc["cases"]
        overall = doc["overall"]
        games = {}
        seen = set()
        gained = lost = 0
        net = Counter()
        for case in cases:
            a, b = case["reference"], case["candidate"]
            change = float(b["gap_m"]) - float(a["gap_m"])
            if case["id"] in seen or not math.isfinite(change):
                raise ValueError(f"Repeated or invalid case {case['id']}.")
            if type(a["clean"]) is not bool or type(b["clean"]) is not bool:
                raise ValueError(f"Invalid clean arrival in case {case['id']}.")
            seen.add(case["id"])
            gained += b["clean"] and not a["clean"]
            lost += a["clean"] and not b["clean"]
            game = case["id"].split("-")[0]
            net[game] += b["clean"] - a["clean"]
            games.setdefault(game, []).append(change)
        if not cases:
            raise ValueError("The report has no cases.")
        every = [x for group in games.values() for x in group]
        delta = mean(every)
        if (overall["gained"], overall["lost"]) != (gained, lost) or abs(overall["delta_m"] - delta) > 2e-6:
            raise ValueError("The cases and the report totals do not agree. Run the bench again.")
        same = doc["brain_sha256"] == doc["reference_sha256"]
        name, benchmark, split = doc["name"], doc["benchmark"], doc["split"]
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Expected a report from python -m phl_brains bench BRAIN -o FILE.") from error
    by_game = {g: mean(v) for g, v in games.items()}
    return dict(
        name=name,
        benchmark=benchmark,
        split=split,
        same=same,
        n=len(every),
        delta=delta,
        interval=cluster_interval(list(games.values())),
        games=by_game,
        # Whole micrometres keep the exact test independent of floating point order.
        games_p=sign_flip([round(v * 1e6) for v in by_game.values()]) if len(by_game) <= 20 else None,
        gained=gained,
        lost=lost,
        # The game is the safe unit. The race count is only exact if races are independent.
        clean_p=sign_flip(list(net.values())),
        clean_race_p=sign_test(gained, lost),
    )


def show_bench(r):
    better = sum(v < 0 for v in r["games"].values())
    print(f"{r['benchmark']} / {r['split']} / {r['name']} against Rush")
    print(f"{r['n']} races from {len(r['games'])} games")
    span = r["interval"]
    print(f"Blade gap change {r['delta']:+.4f} m"
          + (f", 95% interval {span[0]:+.4f} to {span[1]:+.4f} m" if span else "") + ". Lower is better.")
    print(f"Mean gap improved in {better} of {len(r['games'])} games."
          + (f" Exact game-level sign-flip p = {r['games_p']:.4f}." if r["games_p"] is not None else ""))
    print(f"Clean arrivals gained {r['gained']}, lost {r['lost']}. Exact game-level p = {r['clean_p']:.4f}, "
          f"or {r['clean_race_p']:.4f} if races are independent.")
    if len(r["games"]) < FEW_GAMES:
        print(f"WARNING: few games ({len(r['games'])}). Races from one game are related, so the game is the unit. "
              "Use bench --recent for a check on ten games.")
    if len(r["games"]) < 6:
        print("The game-level p values cannot reach 0.05 with fewer than 6 games.")
    if r["same"]:
        print("This is Rush compared with itself.")
    elif not span:
        print("Reading: one game cannot show whether a change repeats.")
    elif span[1] < 0:
        print("Reading: the gap is smaller across these games.")
    elif span[0] > 0:
        print("Reading: the gap is larger across these games.")
    else:
        print("Reading: the interval includes no change. This is not proof that the brains are equal.")
    if not r["same"] and r["clean_p"] <= 0.05:
        print("Reading: clean arrivals " + ("rose." if r["gained"] > r["lost"] else "fell."))
    elif not r["same"] and r["clean_race_p"] <= 0.05:
        print("Reading: clean arrivals may have " + ("risen." if r["gained"] > r["lost"] else "fallen.")
              + " Check more games.")
    print("This drill does not measure possession or goals.")


def goal_chance(goals_per_minute=GOALS_PER_MINUTE, seconds=30):
    """A shift stops at its first goal, so it contributes at most one."""
    if not 0 < goals_per_minute < math.inf or not 0 < seconds <= 3600:
        raise ValueError("Use a positive goal rate and a shift from 0 to 3600 seconds.")
    return 1 - math.exp(-goals_per_minute * seconds / 60)


def spread(alpha, power):
    if not 0 < alpha < 1 or not 0.5 <= power < 1:
        raise ValueError("Use alpha between 0 and 1 and power from 0.5 to below 1.")
    normal = NormalDist()
    return normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)


def shifts_needed(gain, chance, alpha=0.05, power=0.8, overlap=0.0):
    """Shifts per entry when both brains play the same starts against one opponent.

    gain is goal difference per shift. The baseline is even. The trial moves goals
    from the opponent to itself without changing how many are scored.
    """
    if not 0 < gain <= chance <= 1:
        raise ValueError("The gain must be above zero and no larger than all goals scored.")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be from 0 to below 1.")
    trial = max(0.0, chance - gain * gain)
    variance = chance + trial - 2 * overlap * math.sqrt(chance * trial)
    n = math.ceil(spread(alpha, power) ** 2 * variance / gain**2)
    return n + n % 2


def smallest_gain(shifts, chance, alpha=0.05, power=0.8, overlap=0.0):
    """Smallest detectable gain per shift, or None if taking every goal is not enough."""
    if shifts < 2 or shifts > MAX_SHIFTS or shifts % 2:
        raise ValueError(f"Use an even number of shifts from 2 to {MAX_SHIFTS:,}.")
    if shifts_needed(chance, chance, alpha, power, overlap) > shifts:
        return None
    low, high = 0.0, chance
    for _ in range(60):
        middle = (low + high) / 2
        if middle and shifts_needed(middle, chance, alpha, power, overlap) <= shifts:
            high = middle
        else:
            low = middle
    return high


def measure_needs(tilt, chance, alpha=0.05, power=0.8, overlap=0.0):
    """Shifts per entry for the same even-to-tilt move in every measure."""
    if not 0.5 < tilt <= 1:
        raise ValueError("Tilt must be above 0.5 and at most 1.")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be from 0 to below 1.")
    scale = 2 * spread(alpha, power) ** 2 * (1 - overlap)

    def count(variance, effect):
        n = math.ceil(scale * variance / effect**2)
        return n + n % 2

    rows = [("Goals", shifts_needed(chance * (2 * tilt - 1), chance, alpha, power, overlap), None)]
    for name, (average, window, game) in HUMAN.items():
        effect = 2 * average * (2 * tilt - 1)
        rows.append((name, count(window, effect), count(game, effect)))
    return rows


def show_power(args):
    chance = goal_chance(args.goals_per_minute, args.seconds)
    options = args.alpha, args.power, args.overlap
    print(f"{args.power:.0%} power, two-sided {args.alpha:g}, {args.seconds:g} s shifts that stop at a goal")
    print(f"{args.goals_per_minute:g} goals per minute for both teams gives {100 * chance:.1f} goals per 100 shifts")
    print(f"Start overlap {args.overlap:g}. Zero means that sharing starts does not reduce noise.")
    print()
    print("Shifts for EACH entry. Baseline and trial both play them against the same opponent.")
    print(f"{'Gain per 100 shifts':>19}  {'Share of goals':>14}  {'Shifts':>8}  {'Starts':>8}")
    gains = [args.gain] if args.gain is not None else [
        100 * chance * (2 * share - 1) for share in (0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0)]
    for gain in gains:
        n = shifts_needed(gain / 100, chance, *options)
        print(f"{gain:>+19.1f}  {0.5 + gain / 200 / chance:>14.0%}  {n:>8,}  {n // 2:>8,}")
    print()
    sizes = args.shifts or [12, 36, 240, 1000]
    print("Smallest goal difference gain that a run of this size can detect")
    for size in sizes:
        gain = smallest_gain(size, chance, *options)
        text = ("none. Taking every goal would not be enough" if gain is None else
                f"{100 * gain:+.1f} per 100 shifts, or {gain * size:+.1f} in the run")
        print(f"{size:>8,} shifts  {text}")
    if args.seconds != 30:
        print("\nThe other measures are only calibrated for 30 s shifts.")
        return
    print()
    print(f"Shifts for each entry if a measure moves from an even split to {args.tilt:.0%} of the total")
    print(f"{'Measure':<24}  {'Steady play':>11}  {'Game-like noise':>15}")
    for name, low, high in measure_needs(args.tilt, chance, *options):
        noisy = "same" if high is None else f"{high:,}"
        print(f"{name:<24}  {low:>11,}  {noisy:>15}")
    steady, noisy = (math.ceil(2 * spread(args.alpha, args.power) ** 2 * (1 - args.overlap) * v / 0.05**2)
                     for v in UNRESOLVED[1:])
    print(f"{'Loose time, -5 points':<24}  {steady + steady % 2:>11,}  {noisy + noisy % 2:>15,}")
    print()
    print("Rates and noise come from human training games. Bots and selected starts can differ.")
    print("Counts use a normal approximation. With few starts or rare events, exact tests can need more.")
    print("Repeated runs of one start are not new evidence. A better measure does not promise more goals.")


def leading(doc):
    """Candidate minus opponent at each start, in whole units for the exact test."""
    from .ctu import hockey

    rows = []
    for j in range(0, len(doc["legs"]), 2):
        sides = [Counter(), Counter()]
        for flip, leg in enumerate(doc["legs"][j : j + 2]):
            for side in (0, 1):
                sides[side ^ flip].update(hockey.totals(leg["tracking"], side))
        own, other = sides
        held = own["possession"] + other["possession"]
        rows.append(dict(
            targets=own["targets"] - other["targets"],
            kept=own["kept"] - other["kept"],
            passes=own["passes"] - other["passes"],
            # Tenths of a percentage point.
            control=round(1000 * own["possession"] / held) if held else 500,
            unresolved=round(1000 * own["unresolved"] / own["frames"]),
        ))
    return rows


def analyze_series(paths):
    """Compare matched baseline and trial records. Pool pairs by starting position."""
    from .ctu.compare import compare, read

    if not paths or len(paths) % 2:
        raise ValueError("Give each baseline followed by its trial.")
    fixed = None
    seen = set()
    units = {}
    for base_path, trial_path in zip(paths[::2], paths[1::2]):
        try:
            for path in (base_path, trial_path):
                if Path(path).is_file():
                    read_json(path)
            compare(base_path, trial_path)  # The official checks decide what can be paired.
            base, trial = read(base_path), read(trial_path)
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError("Expected two result.json records from python -m phl_brains match play.") from error
        a, b = base["spec"], trial["spec"]
        setup = {k: a[k] for k in ("game", "ctu", "tuner", "engine", "weights", "layout", "runner",
                                    "environment", "sdk", "openings", "frames", "mode", "solo", "human")}
        setup["baseline brain"], setup["trial brain"] = a["brains"][0], b["brains"][0]
        if fixed is None:
            fixed = setup
        for key, value in setup.items():
            if fixed[key] != value:
                raise ValueError(f"Cannot pool runs with different {key}.")
        extra = [None] * len(a["starts"]) * 2 if a["solo"] else leading(base) + leading(trial)
        half = len(a["starts"])
        for i, (p, q) in enumerate(zip(base["summary"]["pairs"], trial["summary"]["pairs"], strict=True)):
            identity = tuple(a["starts"][i])
            if (identity, a["brains"][1]) in seen:
                raise ValueError(f"Start {p['start']} appears twice against the same opponent.")
            seen.add((identity, a["brains"][1]))
            row = units.setdefault(identity, dict(start=p["start"], kind=p["kind"], base=0, trial=0,
                                                  matches=0, changes=Counter()))
            before, after = p["goals"][0] - p["goals"][1], q["goals"][0] - q["goals"][1]
            row["base"] += before
            row["trial"] += after
            row["matches"] += 1
            row["changes"]["goals"] += after - before
            if extra[i] is not None:
                for key in extra[i]:
                    row["changes"][key] += extra[half + i][key] - extra[i][key]
    rows = list(units.values())
    keys = ["goals"] if fixed["solo"] else list(MEASURES)
    tests = {}
    for key in keys:
        values = [r["changes"][key] for r in rows]
        way = MEASURES[key][2]
        tests[key] = dict(total=sum(values), p=sign_flip(values), better=sum(v * way > 0 for v in values),
                          worse=sum(v * way < 0 for v in values), helps=sum(values) * way > 0,
                          spread=math.sqrt(sum(v * v for v in values)))
    return dict(rows=rows, tests=tests, mode=fixed["mode"], solo=fixed["solo"], frames=fixed["frames"],
                shifts=2 * sum(r["matches"] for r in rows), matches=sum(r["matches"] for r in rows),
                same=fixed["baseline brain"] == fixed["trial brain"])


def level(result, key):
    """The label for one measure chosen before looking at the result."""
    if key not in result["tests"]:
        raise ValueError("Solo runs only support --measure goals.")
    t = result["tests"][key]
    n = len(result["rows"])
    practice = any(row["start"].startswith("D") for row in result["rows"])
    if result["same"]:
        return "control run. Both entries use the same brain"
    if result["mode"] != "5v5" or result["frames"] < 900:
        return "diagnostic only. The labels need 5v5 shifts with a 30 s cap"
    harmed = [k for k, v in result["tests"].items() if k != key and not v["helps"] and v["total"] and v["p"] <= 0.05]
    if not t["total"]:
        return "no change"
    if not t["helps"]:
        return "worse on this measure" + (" beyond chance" if t["p"] <= 0.05 else ", within chance")
    if harmed:
        return "mixed. Check the loss in " + ", ".join(MEASURES[k][0].lower() for k in harmed)
    if n >= 120 and not practice and t["p"] <= 0.01:
        return "strong enough for confirmed after an independent run agrees"
    if n >= 18 and not practice and t["p"] <= 0.05:
        return "supported"
    if n >= 6 and t["p"] <= 0.20:
        return "promising" + (". Development starts cannot support a stronger label" if practice else "")
    return "not shown"


def small(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def show_series(r, key="goals"):
    label = level(r, key)
    print(f"{r['mode']}, {len(r['rows'])} starts, {r['shifts']} shifts for each entry")
    print()
    print(f"{'Start':<14}  {'Baseline':>8}  {'Trial':>5}  {'Goal difference change':>22}")
    for row in r["rows"]:
        print(f"{row['start'] + ' ' + row['kind']:<14}  {row['base']:>+8}  {row['trial']:>+5}  {row['changes']['goals']:>+22}")
    print()
    print(f"{'Change in team difference':<30}  {'Change':>14}  {'Better/worse':>12}  {'Exact p':>7}")
    for name, t in r["tests"].items():
        text, unit, _ = MEASURES[name]
        value = f"{t['total'] / 10 / r['matches']:+.1f}" if unit == "points" else f"{t['total']:+}"
        print(f"{text:<30}  {value + ' ' + unit:>14}  {str(t['better']) + '/' + str(t['worse']):>12}  {small(t['p']):>7}")
    print()
    if not r["solo"]:
        print("Shares are the average change per start. Counts are totals. Less loose time is better.")
    print(f"Goal differences flipped at random have a typical size of {r['tests']['goals']['spread']:.1f} goals here.")
    changed = r["tests"]["goals"]["better"] + r["tests"]["goals"]["worse"]
    if changed < 6:
        print(f"WARNING: {changed} starts changed goal difference. At least 6 must change before "
              "the exact test can reach p = 0.05.")
    if any(row["matches"] > 1 for row in r["rows"]):
        print("Runs from one start against different opponents count as one unit.")
    print(f"Reading for {MEASURES[key][0].lower()}: {label}.")
    if not r["same"]:
        print("Choose one measure before the run. Trying all six and picking the best raises false alarms.")


def options(parser):
    commands = parser.add_subparsers(dest="question", required=True)
    p = commands.add_parser("report", help="Check a pickup report across games")
    p.add_argument("path", type=Path, metavar="BENCH.json")
    p = commands.add_parser("power", help="Show how many shifts a goal difference gain needs")
    p.add_argument("--gain", type=float, help="One goal difference gain per 100 shifts")
    p.add_argument("--shifts", type=int, nargs="+", help="Show the smallest gain these run sizes can detect")
    p.add_argument("--goals-per-minute", type=float, default=GOALS_PER_MINUTE, help="Both teams together")
    p.add_argument("--seconds", type=float, default=30, help="Shift time limit")
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--overlap", type=float, default=0.0,
                   help="Correlation between both entries on a start, from 0 to below 1")
    p.add_argument("--tilt", type=float, default=0.6, help="Share used to compare the measures")
    p = commands.add_parser("series", help="Compare matched records start by start")
    p.add_argument("paths", type=Path, nargs="+", metavar="BASE.json TRIAL.json",
                   help="One pair, or several pairs to pool")
    p.add_argument("--measure", choices=list(MEASURES), default="goals",
                   help="The measure you chose before the run")


def run(args):
    if args.question == "report":
        show_bench(analyze_bench(read_json(args.path)))
    elif args.question == "power":
        show_power(args)
    else:
        show_series(analyze_series(args.paths), args.measure)
    return 0


def main(argv=None):
    parser = ArgumentParser(prog="python -m phl_brains evidence", description=__doc__.splitlines()[0])
    options(parser)
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
