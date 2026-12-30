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
import json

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
    from research.teamplay.link.skater import player
    return player("Link")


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
def solo():
    """play.leg() and pond_leg() put Solo on the ice in place of a team."""
    from research.teamplay import play
    keep = hook.Shift
    hook.Shift = play.Shift = Solo
    try:
        yield
    finally:
        hook.Shift = play.Shift = keep


def leg(where, opening, side, seconds, game=True):
    """One shift. side: the colour of the rule, 0 red or 1 blue."""
    lone = (opening.roles[5 * side:5 * side + 4] > 0).sum() == 1
    pair = [link() if lone and k == side else None for k in (0, 1)]
    if game:
        from research.teamplay.play import leg as play
    else:
        from research.brain.apprentice import pond_leg as play
    with solo():
        return play(where, opening, seconds, *pair)


def play(out, shifts=None, *, seconds=30, minutes=None, game=True, say=print):
    """Play the shifts that are not there yet. Returns the number of finished shifts."""
    return exam.play(out, None, shifts or plan(), seconds=seconds, minutes=minutes, game=game, hide="no", say=say, rule=(code(), leg))


def lines(folder):
    """The table for a summary: the rule in every place, in brackets the zero line of exam.py from the same starts. Empty when nothing is there."""
    rows = [r for r in exam.marks(folder) if str(r.get("brain")).startswith("rule-0-")] if Path(folder).exists() else []
    if not rows:
        return []
    base = json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8"))
    lone, many = ([r for r in rows if (r["lineup"][2 * r["side"]] == "1") == alone] for alone in (True, False))
    out = [f"the bar, {len(rows)} of {len(plan())} shifts" + ("" if all(r["game"] for r in rows) else ", IN OUR POND AND NOT IN THE GAME")
           + ": a man alone is Link, everybody else the house player, against the plain house player"]
    for name, group in ("Link alone", lone), ("the house player with more men", many):
        if group:
            told = exam.lines(group, base)
            out += (told if name == "Link alone" else told[1:])
    return out


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path)
    p.add_argument("--minutes", type=float, help="start no shift after this time. The same line goes on later")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    p.add_argument("--smoke", action="store_true", help="three shifts of two seconds, without the game")
    p.add_argument("--table", action="store_true", help="play nothing")
    a = p.parse_args()
    shifts, n = [("4v1", "D01", 1), ("1v1", "D01", 0), ("2v1", "D01", 0)] if a.smoke else plan(), 0
    if not a.table:
        n = play(a.folder, shifts, seconds=2 if a.smoke else a.seconds, minutes=a.minutes, game=not (a.no_game or a.smoke))
    print("\n".join(f"SUMMARY {line}" for line in lines(a.folder)))
    return 0 if a.table or n == len(shifts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
