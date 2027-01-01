"""A portable set of paired defensive reads and the answering carries."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import breakout, breakoutfilm, crossover, film, overview, recount

CHALLENGE = [
    (
        "0061-red",
        5.55,
        "Catch the blade, turn up ice",
        "Red keeps it to the end on the left. On the right the first different request is at 5.93. Blue checks at 7.62 and keeps it for 0.80 s. Does Blue still have room to skate?",
    ),
    (
        "0092-red",
        7.25,
        "Win it back from behind",
        "On the right Red slips ahead at 7.91. Blue breaks the carry at 8.02 and takes over at 8.09. The recording ends at 9.00. That leaves too little time to call this a full second of safety.",
    ),
    (
        "0008-red",
        0.76,
        "Three pokes, still no clean win",
        "Blue interrupts Red at 1.43, 1.95 and 2.19 on the right. Red scores at 3.06 on the left. Neither defender made a clean steal.",
    ),
    (
        "0014-red",
        2.17,
        "The same first takeaway",
        "Both sides win the first check at 0.74. Watch what happens after Red gets it back. Blue has to battle several more times on the right before getting a longer carry at 6.08.",
    ),
    (
        "0031-red",
        0.46,
        "A poke that gives the puck back",
        "On the right Blue checks at 1.41. Its first hold lasts only 0.31 s. Red gets it again at 2.79 and skates for more than three seconds. Watch where the puck goes after contact.",
    ),
]
ATTACK = [
    (
        "0043-blue",
        0.52,
        "Keep it through the second challenge",
        "The same Inside defender checks both rushes. On the right Blue regains the puck at 2.15 and holds it for 6.84 seconds. Look for the two full sweeps. On the left Red wins space.",
    ),
    (
        "0025-blue",
        0.02,
        "Leave with the puck",
        "Blue holds for only 0.24 seconds on the left. On the right Blue recovers at 0.77 and holds until 4.59. Follow the separation from Red's blade.",
    ),
    (
        "0075-red",
        0.66,
        "Red comes back for more",
        "Red loses its first hold earlier on the right. But it gets two more long carries at 3.05 and 6.03. Look at how close the blade stays to the puck during the turn.",
    ),
    (
        "0002-blue",
        0.53,
        "Turning into a check",
        "Blue gets a brief second chance on the right, then loses the puck at 1.83. Red gets a long carry out of it. Blue holds on for longer on the left.",
    ),
    (
        "0087-blue",
        0.43,
        "Losing the return race",
        "Red gains control at 0.91 on both sides. On the left Blue has the puck again at 2.57. On the right that second chance never comes.",
    ),
]


GRIP = [
    (
        "0043-blue",
        5.92,
        "Give it up and win it twice",
        "Red recovers the puck just before 6.37. On the right Blue wins it briefly. Red checks at 7.16 and again at 8.31. Watch the move between those two steals.",
    ),
    (
        "0002-blue",
        2.95,
        "Three full moves",
        "Red starts to turn differently at 3.40. The puck gets away on the left. On the right Red has 2.89 s of moving control across the shift. Look at both sweeps after 7.85.",
    ),
    (
        "0119-blue",
        0.0,
        "An extra eleven ticks",
        "The first check is at 0.36 on both sides. The first different skating request comes four ticks later. The hold lasts 0.46 s on the left and 0.57 s on the right. The puck still spends a long time loose.",
    ),
    (
        "0092-red",
        5.25,
        "A turn that costs a move",
        "Blue drops two full moves on the right. Even a recovery from behind at 7.02 cannot make up for the loss of control. Watch both holds after Red gets a second chance.",
    ),
]
COVER_SHOT = [
    (
        "0052-red",
        0.0,
        "Two keeper touches, one goal",
        "Red shoots at 0.91 on the left and at 0.88 on the right. Both shots reach the goalie. The left puck crosses the line at the end of the play. Neither defender gets credit for a clean check.",
    ),
    (
        "0036-red",
        0.0,
        "A rushed shot wide",
        "The checker on the left gets a touch at 0.90. Red releases on the right at 1.85 and misses. At 4.02 Blue collects and makes a full move while skating for 1.66 s.",
    ),
    (
        "0036-blue",
        0.0,
        "Both colours of the same rush",
        "On the right the shot now misses at 1.61. Red gains control late, drops it for two ticks and holds it for another 1.20 seconds. This pickup is separate from a steal.",
    ),
    (
        "0058-blue",
        0.92,
        "The puck goes the other way",
        "The first input change on the right is at 1.37. Red collects briefly in both plays, then loses the final carry and a full sweep on the right. Neither version scored.",
    ),
]


ATTACK_GRIP = [
    (
        "0052-red",
        0.0,
        "A clean change of side",
        "Follow the red blade just after the start, again at 1.38 and at 5.48. The right side gets three full sweeps and 6.58 s of moving control. The left gets 1.02 s.",
    ),
    (
        "0106-blue",
        2.85,
        "Two long holds after a scramble",
        "Blue regains control at 3.68 on the right. Look for the sweep at 3.70, the gap at 5.83 and the recovery at 5.93. Blue keeps skating with the puck until 7.95.",
    ),
    (
        "0060-blue",
        0.0,
        "Lose it and never get it back",
        "Blue loses control at 0.57 on the right. On the left Blue lasts until 0.82, picks it back up later and has 4.58 s of moving control with two full sweeps.",
    ),
    (
        "0062-blue",
        0.0,
        "A goal against",
        "Blue controls the puck from 0.04 to 0.50 on both sides. The first change in commands is at 0.47. Red goes on to score on the right. Watch where Blue goes once the puck comes free.",
    ),
    (
        "0013-blue",
        0.0,
        "Trade a goal for time",
        "Blue scores quickly on the left. On the right Blue gets 3.52 s of control, including a takeaway at 3.08, but never scores. Judge the first attack before comparing totals.",
    ),
    (
        "0113-blue",
        0.0,
        "A goal without a shot",
        "Blue scores on the right with only 0.90 s of control. Neither run earns a shot under the release test. Check how the puck crosses the line.",
    ),
]


@dataclass(frozen=True)
class Study:
    pair: str
    tab: str
    headline: str
    labels: tuple
    role: str
    main: str
    note: str
    cuts: list


STUDIES = [
    Study(
        "coverbase",
        "Take it away",
        "Can the checker skate away with it?",
        ("Switch|Switch", "Switch|Inside"),
        "defender",
        "strip sustained breakout result",
        "Inside takes the inside line earlier. Six more shifts have a clean takeaway, but one fewer has a full second of control after a check. Compare Blue's first stride on both sides.",
        CHALLENGE,
    ),
    Study(
        "insidepress",
        "Protect it",
        "Same checker, two ways past it",
        ("Switch|Inside", "Evade|Inside"),
        "carrier",
        "share escape lostClean result",
        "Evade faces the same trained defender. It gives up fewer clean steals and scores once more, but loses 35.66 seconds of its own control overall. These five examples include recoveries and costly turns.",
        ATTACK,
    ),
    Study(
        "stopturn",
        "When beaten",
        "Chase the puck or protect the middle?",
        ("Evade|Turn forecast", "Evade|Inside"),
        "defender",
        "lateWonFull lateClearFull strip result",
        "Four goals prompted the change to Inside. All four disappeared on these same starts. Check whether the defender took control. A goalie save and a takeaway have different meanings.",
        breakoutfilm.INSIDE,
    ),
    Study(
        "seize",
        "After contact",
        "Clear it or keep it?",
        ("Evade|Pursuit", "Evade|Seize"),
        "defender",
        "strip lateClearFull loose result",
        "Seize allows two fewer goals but has nine fewer shifts with a clean takeaway and leaves 31.22 extra seconds loose. These plays show why a successful emergency clear can still be a bad default.",
        breakoutfilm.SEIZE,
    ),
    Study(
        "gripreturn",
        "First stride",
        "Can the checker hang on after turning?",
        ("Switch|Line", "Switch|Balance"),
        "defender",
        "wins control moves flicks",
        "On the right a neural forecast can delay the first turn away with the puck. Against Line in the same role, Balance keeps 10.30 s more control in 246 shifts. It makes nine more sharp reversals. Check the misses too.",
        GRIP,
    ),
    Study(
        "insidefire",
        "Defend a shot",
        "What if the attacker shoots first?",
        ("Shooter|Switch", "Shooter|Inside"),
        "defender",
        "theirTargets strip flicks result",
        "Both attackers can shoot. Inside gives up one fewer goal. It also makes more sharp reversals, with no gain in shifts with a clean takeaway. A save can change the score without the defender touching the puck.",
        COVER_SHOT,
    ),
    Study(
        "gripcarry",
        "Turn under pressure",
        "When should the carrier turn to protect the puck?",
        ("Line|Switch", "Balance|Switch"),
        "carrier",
        "control moves flicks result",
        "Balance gets 9.99 s more control across 246 attacking starts. It also loses six full moves, makes 14 more sharp reversals and allows an extra goal. Compare the first two recoveries with the next two losses.",
        ATTACK_GRIP,
    ),
]


def figures(book, rows, role):
    result = breakout.tally(book, rows, role)
    whole = result["whole"]
    ticks = sum(r["ticks"] for r in book.values())
    if ticks <= 0 or whole["loose"] < 0:
        raise ValueError("Impossible control time")
    late = [crossover.late(v, role) for v in book.values()]
    return dict(
        share=round(100 * whole["control"] / ticks, 2),
        loose=round(0.01 * whole["loose"], 2),
        wins=result["events"]["held"],
        denials=whole["disruptions"],
        sustained=result["shifts"]["sustained"],
        breakout=result["shifts"]["breakout"],
        lateWonFull=sum(x["lateWonFull"] for x in late),
        lateClearFull=sum(x["lateClearFull"] for x in late),
    )


def enrich(summary, records, tags, reports, role):
    for tag, report in zip(tags, reports, strict=True):
        book, tape = breakoutfilm.read(report, records, tag)
        for kind, group in summary.items():
            rows = {k: r for k, r in book.items() if kind == "all" or r["meta"]["kind"] == kind}
            hits = [e for e in tape["rows"] if e["key"] in rows]
            if len(rows) != group["n"]:
                raise ValueError("Unexpected group size")
            for field, count in figures(rows, hits, role).items():
                group["score"].setdefault(field, []).append(count)
    return summary


def match(test):
    tags = [(a, b) for label, a, b in recount.PAIRS if label == test.pair]
    if len(tags) != 1:
        raise ValueError("Unregistered study")
    left, right = tags[0]
    who = {"carrier": 0, "defender": 1}[test.role]
    fixed = 1 - who
    labels = [s.split("|") for s in test.labels]
    if (
        recount.PLAYERS[left][fixed] != recount.PLAYERS[right][fixed]
        or recount.PLAYERS[left][who] == recount.PLAYERS[right][who]
        or labels[0][fixed] != labels[1][fixed]
        or labels[0][who] == labels[1][who]
    ):
        raise ValueError("Wrong player changed")
    return left, right


def prepare(a, test, clip):
    tags = match(test)
    slot = tags[0].startswith("slot")
    records = a.slot if slot else a.exchange
    reports = [a.cache / (tag + "-breakout.json") for tag in tags]
    focus = "attacking" if test.role == "carrier" else "defending"
    sets, _, picks, times = breakoutfilm.evidence(
        a.cache, records, tags, reports, test.pair, test.cuts, focus
    )
    opponent = test.labels[0].split("|")[1 if focus == "attacking" else 0]
    intro = (
        "Both skaters face "
        + opponent
        + ". The same opening plays on both sides. Freeze a check or hold using the buttons beneath the ice."
    )
    film.assemble(
        SimpleNamespace(
            sets=sets,
            labels=test.labels,
            pair=[(0, 1, test.tab)],
            clips=picks,
            highlights=None,
            reel=True,
            recoveries=times,
            partial=True,
            title=test.headline,
            intro=intro,
            note=test.note,
            view="hands",
            dest=clip,
        )
    )
    doc, clips = overview.recordings(clip)
    summary = overview.table(records, test.pair, test.role, doc["panels"], (0, 1), tags)
    group = enrich(summary, records, tags, reports, test.role)
    return dict(
        name=test.tab, doc=doc, pick=1, groups=[group], role=test.role, main=test.main.split()
    ), clips


def build(a, studies=STUDIES):
    trials, tracks = [], []
    with TemporaryDirectory() as directory:
        for j, test in enumerate(studies):
            item, clips = prepare(a, test, Path(directory) / (test.pair + ".html"))
            trials.append(item)
            tracks.extend(
                f'<script type="application/octet-stream" id="track-{j}-{i}-{k}">{s}</script>'
                for i, k, s in clips
            )
    overview.write(a.dest, trials, tracks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("exchange", "slot", "cache", "dest"):
        p.add_argument(name, type=Path)
    build(p.parse_args())
