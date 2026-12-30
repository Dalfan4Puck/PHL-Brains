"""The bar that a brain has to clear: Rule 0 of CLAUDE-DOUBTER (issue 20). Nothing here has learned anything for it.

    A man without a mate on the ice plays like Link. Everybody else is the house player, untouched.

    python -m research.brain.bar FOLDER --minutes 60      # 48 shifts in the real game (Windows). The same line goes on after a stop
    python -m research.brain.bar FOLDER --table           # what is there, without playing

1v1, 2v1, 3v1 and 4v1 from D01 to D06, from both sides, against the plain house player: the same places as in exam.py, so that a brain
and the rule can be laid side by side. In every line-up without a lone man the rule is the house player against himself. That is half
of the goals by definition, and nobody has to play it. Needs what exam.py needs.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phl_brains.ctu import skater
import research.teamplay as hook
from research.brain import exam

LINEUPS = "4v1", "3v1", "2v1", "1v1"


def plan():
    """The lone men first, start by start, so that a stop costs little. Then the sides with more men, there both teams are the house player."""
    lone = [(name, f"D{k:02d}", side) for k in range(1, 7) for name in LINEUPS for side in (0, 1) if side or name == "1v1"]
    return lone + [(name, f"D{k:02d}", 0) for k in range(1, 7) for name in LINEUPS[:3]]


def link():
    """Link with the shots of Finish, as in his published shifts (link-duel: 20 shifts of 1v1, 186 s with the puck against 23)."""
    from research.teamplay.link.skater import player
    return player("Link", "finish")


def code():
    """What plays: the rule in words and Link with everything he stands on."""
    return "rule-0-" + link().digest


class Solo(hook.Shift):
    """The hook of research/teamplay for one league player on each side. He sees the 160 numbers of the league, the order that the house
    player has for his seat among them, so he can leave a thing to the house player. None is the house player himself."""

    def __init__(self, opening, ticks, red=None, blue=None, *, entry_only=False):
        from phl_brains.ctu.cli import entry
        super().__init__(opening, ticks)
        self.pair = skater.Pair(opening, [p or entry("house") for p in (red, blue)], ticks)
        self.mask[[slot for slot, p in zip(skater.SLOTS, (red, blue)) if p]] = True

    def step(self, frame, commands, wrists, record=None):
        self.n += 1
        return self.pair.apply(frame, commands, wrists, self.n - 1)


@contextmanager
def solo(kind=Solo):
    """play.leg() and pond_leg() put Solo on the ice in place of a team."""
    from research.teamplay import play
    keep = hook.Shift
    hook.Shift = play.Shift = kind
    try:
        yield
    finally:
        hook.Shift = play.Shift = keep


def leg(where, opening, side, seconds, game=True):
    """One shift. side: the colour of the rule, 0 red or 1 blue."""
    lone = (opening.roles[5 * side:5 * side + 4] > 0).sum() == 1
    if lone and not opening.roles[5 * side] > 0:
        raise ValueError("The lone man sits in another seat")
    pair = [link() if lone and k == side else None for k in (0, 1)]
    if game:
        from research.teamplay.play import leg as play
    else:
        from research.brain.apprentice import pond_leg as play
    with solo():
        return play(where, opening, seconds, *pair)


def play(out, shifts=None, *, seconds=30, minutes=None, game=True, say=print):
    """Play the shifts that are not there yet. Returns the number of finished shifts."""
    from research.brain.tonight import lock
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(not is_rule(r) for r in exam.marks(out)):        # they have the same names, so they would replace each other
        raise SystemExit("The exam of a brain lies in this folder. Give the bar a folder of its own")
    held = lock(out)                            # a second one in this folder would play the same shifts
    try:
        return exam.play(out, None, shifts or plan(), seconds=seconds, minutes=minutes, game=game, hide="no", say=say, rule=(code(), leg))
    finally:
        held.close()


def is_rule(row):
    return str(row.get("brain")).startswith("rule-0-")


def lines(folder):
    """A small table for a summary: the rule in every place, D01 and D02 apart from the other starts, as in the exam. Empty when nothing is there.
    No house player in brackets: in zero.json he met Gather or a line with Cradle Lines, and here everybody meets the plain house player."""
    rows = [r for r in exam.marks(folder) if is_rule(r)] if Path(folder).exists() else []
    if not rows:
        return []
    now = code()                                # an older Link does not count
    rows = [r for r in rows if r["brain"] == now] or rows
    parts = [{(r["men"] > 1, r["lineup"]): r for r in exam.by_place([r for r in rows if (r["start"] in exam.FRESH) == fresh])} for fresh in (True, False)]

    def cell(r):
        if not r:
            return f"{'-':>7}{'':28}"
        a, both = r["mine"], lambda k, over=1: "-".join(f"{v / over:.0f}" for v in r["mine"][k])
        return f"{r['shifts']:>7}{a['gf'][0]:>5.0f}-{a['ga'][0]:.0f}{both('shots'):>7}{both('controlTicks', 100):>9}{a['jam'][0] / a['minutes'] / r['men']:>5.1f}"

    out = [f"the bar, {len(rows)} of {len(plan())} shifts" + ("" if all(r["game"] for r in rows) else ", IN OUR POND AND NOT IN THE GAME")
           + ": a man alone is Link, everybody else the house player, against the plain house player. Same places and starts as our brain in its exam",
           f"{'place':9} D01 D02{'goals':>7}{'shots':>7}{'puck, s':>9}{'jam':>5}  | D03-D06{'goals':>7}{'shots':>7}{'puck, s':>9}{'jam':>5}"]
    order = [name for name, _ in exam.GAMES]
    for key in sorted(set(parts[0]) | set(parts[1]), key=lambda k: (k[0], order.index(k[1]))):
        name = key[1]
        out.append(f"{name if name == '1v1' else f'{name} as {name[0] if key[0] else 1}':9} {cell(parts[0].get(key))}  | {cell(parts[1].get(key))}")
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, nargs="?", help="where the shifts go. Only the small run may leave it out")
    p.add_argument("--minutes", type=float, help="start no shift after this time. The same line goes on later")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    p.add_argument("--smoke", action="store_true", help="three shifts of two seconds, without the game")
    p.add_argument("--table", action="store_true", help="play nothing")
    a = p.parse_args()
    if a.folder is None and not a.smoke:
        p.error("the following arguments are required: folder")
    if a.folder is None:
        with TemporaryDirectory() as box:
            return go(a, Path(box) / "bar")
    return go(a, a.folder)


def go(a, folder):
    shifts, n = [("4v1", "D01", 1), ("1v1", "D01", 0), ("2v1", "D01", 0)] if a.smoke else plan(), 0
    if not a.table:
        n = play(folder, shifts, seconds=2 if a.smoke else a.seconds, minutes=a.minutes, game=not (a.no_game or a.smoke))
    print("\n".join(f"SUMMARY {line}" for line in lines(folder)))
    return 0 if a.table or n == len(shifts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
