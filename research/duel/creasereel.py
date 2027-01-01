"""Which decision changed a goal in front of the crease? Matched CTU shifts."""

import argparse
import json
from pathlib import Path
from . import lessonboard, recount

PLAYS = [
    (
        "0066-blue",
        0.0,
        "Brake and keep it",
        "Watch Red. The hands start the same. On the right Red brakes at 0.07, collects at 0.09 and keeps the puck for the rest of the shift. On the left Blue gets back in at 2.09 and puts a shot on target at 4.04.",
    ),
    (
        "0018-red",
        0.26,
        "Sprint to the second contact",
        "Blue adds sprint at 0.47 on the right. Both defenders meet Red at 1.01. Only the one on the right gets a second clash at 1.12. Red still gets the puck back at 1.61.",
    ),
    (
        "0044-red",
        0.04,
        "A dangerous check",
        "On the left Blue breaks up the play at 0.80 and then moves the puck toward its own net. On the right Blue brakes and changes the angle of the stick at 0.17. The puck gets loose.",
    ),
    (
        "0053-blue",
        0.0,
        "The earlier checker wins this one",
        "Red reaches the puck on both sides. On the left the first clean grip begins at 0.27. Much of the carry is a push. On the right Red loses the race to half a second of control in the first second.",
    ),
    (
        "0053-red",
        0.0,
        "Turn the rink around",
        "The same opening with the colours exchanged. On the right Blue gets a qualifying recovery this time but Red comes back at 3.50. The first second and the whole shift tell different stories.",
    ),
    (
        "0001-blue",
        0.0,
        "Challenge a moving puck",
        "Near 0.33 on the right, Red interrupts Blue and gains control at 0.42. On the left Red gets no control. The contact clock distinguishes a useful poke from a clean win.",
    ),
    (
        "0075-blue",
        0.44,
        "The cost of a missed check",
        "Look for Blue getting clear in front of Red. Red makes eleven abrupt reversals on the right and two on the left. It only holds the puck for eight ticks on either side.",
    ),
]

STUDY = lessonboard.Study(
    "netcover",
    "At the crease",
    "Can the defender keep it out and escape?",
    ("Two-way|Two-way", "Two-way|Cover"),
    "defender",
    "theirTargets strip flicks result",
    "All 152 starts count. Goals against fell from five to two. Each defender won eleven clean takeaways and completed two skating exits. Sharp reversals rose from 319 to 323. These seven examples include all three changed goals. The attacker and both goalies use the same models throughout.",
    PLAYS,
)


def validate(records):
    """Three goals changed. Include every one of them, even if a later check failed."""
    books = []
    for tag in ("slotG", "slotH"):
        q = json.loads((records / (tag + "All.json")).read_bytes())["byStart"]
        recount.check_set(q, tag)
        books.append(q)
    goals = [{k for k, v in book.items() if v["defender"]["ga"]} for book in books]
    if len(goals[0]) != 5 or len(goals[1]) != 2 or goals[0] ^ goals[1] != {k for k, *_ in PLAYS[:3]}:
        raise ValueError("Different goal list")


def prepare(a):
    """Reconstruct the films without any game installation."""
    from . import breakout, film

    if a.slot.exists() or a.cache.exists() or a.slot.resolve() == a.cache.resolve():
        raise FileExistsError("Use new folders")
    root = a.from_tapes
    tags = lessonboard.match(STUDY)
    recount.recount(root, a.slot, list(tags), [])
    a.cache.mkdir(parents=True)
    books = []
    for tag in tags:
        books.append(json.loads((a.slot / (tag + "All.json")).read_bytes())["byStart"])
        recount.write(a.cache, tag + "-breakout.json", breakout.audit(root, a.slot, tag))
        film.cache(root / tag, a.cache / ("film" + tag), partial=True)
    flags = recount.prefix.check(root / tags[0], root / tags[1])
    if len(flags) != 152:
        raise ValueError("Missing shifts")
    recount.table(a.slot, "netcover.csv", flags)
    recount.write(a.slot, "netcover.json", recount.compare.report(*books, False))


def build(a):
    if a.from_tapes:
        prepare(a)
    validate(a.slot)
    lessonboard.build(a, [STUDY])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("slot", "cache", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--from-tapes", type=Path)
    build(p.parse_args())
