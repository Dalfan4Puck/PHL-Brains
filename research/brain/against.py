"""Our team against the bar, face to face, on the closed list "hundred". One look, at the end.

    python -m research.brain.against FOLDER --shifts 160 --limit-minutes 150      the real game (Windows). The same line goes on after a stop
    python -m research.brain.against FOLDER --brain FILE ...                      another brain with the same hands, the same list and the same rule
    python -m research.brain.against FOLDER --table                               what is there, without playing
    python -m research.brain.against FOLDER --goals NAME                          its shifts go into the long list of goals, and the count of all nights
    python -m research.brain.against --smoke                                      ten shifts of two seconds in our pond, with a brain that knows nothing

OUR TEAM is a brain in the way NIGHT, and CODEX's Read steers at most one of our men, the one near the puck. Read is the one of EXAM-READ, to the last
byte. Without --brain it is the brain of Night 2, and then it is the whole team of EXAM-READ. THE BAR is Rule 0 of bar.py: a man without a mate is Link,
everybody else is the plain house player.

They play against each other and not one after the other against the house player. The bar against itself is level by symmetry, because in every
twenty shifts of the list each line-up comes once from each side. So no shift is spent on a yardstick, and the same time says more.

WHAT DECIDES, written down before the first shift, over whole twenties of shifts:
    1. Shots on target for minus against. A goal without a counted shot is one too.
    2. Only if that is a draw: danger, the chance of a goal of all shots by the distance from which they left (hands.danger).
    3. Only if that is a draw too: seconds with the puck. They give the words "ahead with the puck" and never a win, because the brain without
       Read had the puck 436 s to 221 and lost 0 to 30 in shots.
A number counts only if its range leaves out 0. The range is where 95 of 100 results lie when whole games are drawn. Goals are too few to decide
one night. They go into goals.csv, a shift a row, and every night adds to it.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import os
import time
import zipfile

import numpy as np

from . import bar, exam, fixed, hands, ladder
from .starts import lineup

READ = "b29a08d1544b035425acd99059a04b502ab4c8bc2078584ca1f54ced2d2602e4"      # duet.signature() of EXAM-READ and DUET-2
LEAST = 60                                      # fewer shifts give no word
RULE = (("shots on target", ladder.ahead, 0), ("danger", lambda m: m["mine"]["danger"] - m["theirs"]["danger"], 1),
        ("seconds with the puck", lambda m: (m["mine"]["controlTicks"] - m["theirs"]["controlTicks"]) / 100, 0))
GOALS = Path(__file__).with_name("goals.csv")
HEAD = "run", "team", "against", "start", "side", "lineup", "seconds", "goals", "goals_against", "on_target", "on_target_against"


def starts(n=100):
    """number, line-up, our side, opening: the order of the list, drawn by lot in rounds of ten. 101 to 200 are the same openings with the colours changed."""
    once = list(fixed.fixed("hundred"))
    return (once + [(100 + number, line, 1 - side, opening) for number, line, side, opening in once])[:n]


def alone(opening, side):
    return int((opening.roles[5 * side:5 * side + 4] > 0).sum()) == 1


def facing(leg):
    """The same leg, but on the other side stands the bar: Link if he is alone, else the house player as before."""
    def shift(where, opening, side, seconds, game, seed):
        other = 1 - side

        class Hook(ladder.Duel):
            def __init__(self, opening, ticks, red=None, blue=None, **more):
                pair = [red, blue]
                if pair[other] is not None:
                    raise ValueError("The other side is the bar and nobody else")
                pair[other] = bar.link()
                super().__init__(opening, ticks, *pair, **more)
        with bar.solo(Hook) if alone(opening, other) else nullcontext():
            result = leg(where, opening, side, seconds, game, seed)
        untouched(where, opening, other)
        return result
    return shift


def untouched(where, opening, other):
    """Every skater of the other side but Link got the orders of the house player, as he gave them in this shift."""
    seats = [s for s in range(5 * other, 5 * other + 4) if opening.roles[s] > 0][int(alone(opening, other)):]
    with np.load(Path(where) / "tape.npz", allow_pickle=False) as t, np.load(Path(where) / "house.npz", allow_pickle=False) as h:
        his, sent = h["orders"][:, seats, :8], t["commands"][:len(h["orders"]), seats, :8]
    if seats and (np.abs(his - sent).max(-1) < 1e-3).mean(0).min() <= .98:      # as in house.sheet: now and then one of a thousand rounds to another choice
        raise ValueError("A seat of the other side did not get the orders of the house player")


def ours(weights, file):
    """(name, leg) of this brain with Read, put together as in research/response/team.py, which takes only the brain of Night 2."""
    from research import response
    from research.response import duet
    from research.response.team import WAY, Team, arm
    from .player import Player
    if duet.signature() != READ:
        raise SystemExit("SUMMARY IT DOES NOT WORK HERE: this is not the Read of EXAM-READ")
    folder, brain = response.verify(weights, release=True), Player(file).brain

    def leg(where, opening, side, seconds, game, seed):
        from research.teamplay import play as stage
        from .apprentice import pond_leg
        line = Team(Player(brain, seed=seed, **WAY), [arm(folder) for _ in range(4)])
        result = (stage.leg if game else pond_leg)(where, opening, seconds, *((None, line) if side else (line, None)))
        trace = line.trace()
        with np.load(where / "tape.npz", allow_pickle=False) as tape:
            duet.validate(trace, tape["commands"], opening.roles, side)
        return result | dict(gave=duet.controller_mask(trace))
    return f"Read {READ} with the brain {exam.sha(file)} against {bar.code()}", facing(leg)


def ranged(rows, value):
    """For minus against in 100 shifts, and where 95 of 100 such numbers lie when whole games are drawn."""
    games = {}
    for m in rows:
        games.setdefault(m["start"].split("-G")[1][:3], []).append(value(m))
    sums, counts = np.array([(sum(v), len(v)) for v in games.values()], float).T
    draw = np.random.default_rng(0).integers(len(sums), size=(4000, len(sums)))
    low, high = np.percentile(100 * sums[draw].sum(1) / counts[draw].sum(1), [2.5, 97.5])
    return 100 * sums.sum() / counts.sum(), low, high, len(games)


def verdict(rows):
    """The rule. rows: the marks in the order of the list, without a gap. 1 ahead, -1 behind, 0 level, None no word, and the words."""
    n = len(rows) // 20 * 20
    if n < LEAST:
        return None, f"{len(rows)} shifts in a row are there, {LEAST} are needed. No word yet"
    says = []
    for k, (what, value, digits) in enumerate(RULE):
        mean, low, high, games = ranged(rows[:n], value)
        says.append(f"{what} {mean:+.{digits}f} in 100 shifts ({low:+.{digits}f} to {high:+.{digits}f})")
        begin = f"{n} shifts from {games} games: {', '.join(says)}. "
        if low > 0 or high < 0:
            word = "ahead" if low > 0 else "behind"
            if k == 2:
                return 0, f"{begin}LEVEL in shots, {word} with the puck. That is no {'win' if low > 0 else 'defeat'}"
            return (1 if low > 0 else -1), f"{begin}OUR TEAM IS {word.upper()}, by {what}"
    return 0, f"{begin}LEVEL"


def group(m):
    red, blue = lineup(m["lineup"])
    return "equal numbers" if red == blue else "more men" if (red > blue) != bool(m["side"]) else "fewer men"


def lines(folder):
    """What the rule says, and the table: all, equal numbers, more men, fewer men, the two kinds of opponent and every place."""
    there, row = hands.marks([folder]).get("d", {}), []
    for number, *_ in starts(200):
        if number not in there:
            break
        row.append(there[number])
    if not row:
        return ["No shift is there yet"]
    rows = row[:len(row) // 20 * 20 or len(row)]
    out = [f"our team with Read against the bar, face to face. {len(there)} shifts of the list hundred are there, here are the first {len(rows)}"
           + ("" if all(m["game"] for m in row) else ", IN OUR POND AND NOT IN THE GAME"), verdict(row)[1],
           f"{'ours to theirs':37}{'shifts':>5}{'goals':>7}{'shots':>8}{'on goal':>8}{'danger':>10}{'passes':>8}{'puck s/min':>11}{'stuck':>9}", hands.line("all", rows)]
    link = lambda m: lineup(m["lineup"])[1 - m["side"]] == 1
    places = {name: [m for m in rows if group(m) == name] for name in ("equal numbers", "more men", "fewer men")}
    places |= {"against Link, he is alone": [m for m in rows if link(m)], "against the house player": [m for m in rows if not link(m)]}
    for m in sorted(rows, key=lambda m: (group(m), m["lineup"])):
        red, blue = lineup(m["lineup"])
        places.setdefault(f"  {m['lineup']}" + ("" if red == blue else f", we are {(red, blue)[m['side']]}"), []).append(m)
    return out + [hands.line(name, some) for name, some in places.items() if some]


def add(run, rows, against="bar", path=GOALS):
    """Every shift of a run goes into the long list, once. rows: marks of hands.py or exam.py out of the real game. Returns how many are new."""
    old = book(path)
    there = {tuple(r[k] for k in HEAD[:5]) for r in old}
    new = [dict(zip(HEAD, map(str, (run, str(m.get("who") or m["brain"]).split(" against ")[0].replace(",", " "), against, m["start"], m["side"], m["lineup"], m["seconds"],
                                    m["mine"]["gf"], m["mine"]["ga"], m["mine"]["targets"], m["theirs"]["targets"])))) for m in rows if m["game"]]
    new = [r for r in new if tuple(r[k] for k in HEAD[:5]) not in there]
    with open(path, "w", newline="\n", encoding="utf8") as f:
        w = csv.DictWriter(f, HEAD, lineterminator="\n")
        w.writeheader()
        w.writerows(old + new)
    return len(new)


def book(path=GOALS):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def score(path=GOALS):
    """The count of all nights, team by team, in the three groups of CLAUDE-COACH. Both sides of a line-up count together."""
    out = [f"{'goals of every night, ours to theirs':60}{'shifts':>7}{'all':>7}{'equal':>8}{'one more':>10}{'2 or 3 more':>13}"]
    teams = {}
    for r in book(path):
        teams.setdefault((r["team"], r["against"]), []).append(r)
    for (team, other), rows in teams.items():
        far = lambda r: abs(int(np.subtract(*lineup(r["lineup"]))))
        cell = lambda some: "-".join(str(sum(int(r[k]) for r in some)) for k in ("goals", "goals_against"))
        parts = [rows] + [[r for r in rows if min(far(r), 2) == k] for k in range(3)]
        name = " ".join(w[:8] if len(w) > 40 else w for w in team.split())
        out.append(f"{name + ' against the ' + other:60}{len(rows):>7}{cell(parts[0]):>7}{cell(parts[1]):>8}{cell(parts[2]):>10}{cell(parts[3]):>13}")
    return out


def pack(folder, text):
    """The table, the marks and 30 states a second of every shift. The tapes stay, they are ten times as big."""
    folder = Path(folder)
    path, part = folder / f"{folder.name}.zip", folder / "zip.part"
    with zipfile.ZipFile(part, "w") as z:
        z.writestr("table.txt", "\n".join(text) + "\n")
        for file in sorted((folder / "d").glob("[0-9][0-9][0-9].*")):
            if file.suffix in (".json", ".npz"):
                z.write(file, f"d/{file.name}")
    os.replace(part, path)
    return path


def go(folder, who, n, seconds=30, minutes=None, game=True):
    from . import tonight
    say = lambda text: print(tonight.clean(f"{time.strftime('%H:%M')} {text}", tonight.secrets()), flush=True)
    say(who[0])
    done = hands.play(folder, {"d": who}, starts=starts(n), seconds=seconds, minutes=minutes, game=game, say=say)
    text = lines(folder)
    for line in text:
        print(f"SUMMARY {line}", flush=True)
    path = pack(folder, text)
    print(f"SUMMARY {f'All {n} shifts are there' if done else 'Not at the end yet, the same line goes on'}. Send back {path.name}, {path.stat().st_size / 1e6:.0f} MB, SHA-256 {exam.sha(path)}", flush=True)
    return 0 if done else 1


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where the shifts go. Only the small run may leave it out")
    p.add_argument("--shifts", type=int, default=160, help="the first so many, whole twenties, up to 200. Decide it before you begin")
    p.add_argument("--limit-minutes", type=float, help="start no shift after this time. The same line goes on later")
    p.add_argument("--brain", type=Path, help="a file of net.py. Without it the brain of Night 2, loaded from its release if it is not in local")
    p.add_argument("--weights", type=Path, default=Path("local/response"), help="where Read's files are or shall go")
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    p.add_argument("--smoke", action="store_true", help="ten shifts of two seconds in our pond, with a new brain")
    p.add_argument("--table", action="store_true", help="play nothing")
    p.add_argument("--goals", metavar="NAME", help="play nothing. The shifts of this folder go into the long list of goals under this name")
    a = p.parse_args(argv)
    if a.folder is None and not a.smoke:
        p.error("the following arguments are required: folder")
    if not 0 < a.shifts <= 200 or a.shifts % 20 and not a.no_game:
        p.error("--shifts wants whole twenties, 200 at most")
    if a.brain and not a.brain.is_file():
        p.error(f"there is no file {a.brain.name}")
    if a.smoke:
        from . import net
        with TemporaryDirectory(ignore_cleanup_errors=True) as box:
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(box) / "new-brain.npz")
            name, leg = hands.ours(Path(box) / "new-brain.npz")
            return go(Path(box) / "smoke", (f"{name} against {bar.code()}", facing(leg)), 10, seconds=2, game=False)
    if a.table or a.goals:
        text = lines(a.folder)
        if a.goals:
            text = [f"{add(a.goals, hands.marks([a.folder]).get('d', {}).values())} new shifts in {GOALS.name}", *score()]
        for line in text:
            print(f"SUMMARY {line}", flush=True)
        return 0
    from research.response.team import BRAIN
    brain = a.brain or ladder.load(Path("local/night-2-brain.npz"), "night-2", BRAIN)
    return go(a.folder, ours(ladder.fetch(a.weights), brain), a.shifts, minutes=a.limit_minutes, game=not a.no_game)


if __name__ == "__main__":
    raise SystemExit(main())
