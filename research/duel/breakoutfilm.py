"""The difference between clearing a puck, recovering it and starting up ice."""

import argparse
from pathlib import Path
import json
from types import SimpleNamespace

from . import breakout, crossfilm, film, recount

CUTS = [
    (
        "0035-blue",
        6.38,
        "Red turns the second poke into a rush",
        "Both meet the puck early. Watch the second battle. On the right Red comes back at 7.14, gains control at 7.43 and is two metres closer to goal at 7.99. On the left Blue gets it first.",
    ),
    (
        "0090-blue",
        4.37,
        "Knock it away, then chase",
        "On the right Red gets only two ticks of control at 5.06. Blue stays off the puck. Red catches up at 7.60. The earlier check counts as a clear.",
    ),
    (
        "0036-red",
        4.11,
        "The clear that costs possession",
        "On the right Blue knocks it off at 4.81 and keeps Red off for a second. On the left Blue already has it by 4.52 and keeps it through the end of the shift.",
    ),
    (
        "0018-blue",
        4.90,
        "Seven hundredths with no control",
        "Red disrupts the carry at 5.47 on both sides. On the right the puck gets out of reach from 6.06 to 6.13. That brief gap ends the original hold even though Blue never gets it back.",
    ),
    (
        "0079-red",
        1.16,
        "Two long holds, one clean exit",
        "Blue keeps the first recovery for over two seconds on both sides. On the left Blue opens a gap and advances by 2.21. The hold on the right never meets all the skating and separation conditions together.",
    ),
    (
        "0089-red",
        6.89,
        "Win it back a second time",
        "On the left Red takes control at 7.38 and 7.57. Blue keeps coming, knocks it free at 7.66 and carries from 7.76 through the horn. On the right Red gets the final hold.",
    ),
    (
        "0104-blue",
        0.28,
        "More control, less room",
        "On the right Red recovers quickly and holds for longer. On the left Red gets a full stride clear of the other player at 2.16. Keep the whole shift in view when judging the first exit.",
    ),
]

INSIDE = [
    (
        "0031-red",
        5.47,
        "Blue has to come back twice",
        "Red is carrying again by 5.37. On the right Blue knocks it free at 6.17 but loses it almost immediately. Red regains control at 6.57. Blue checks a second time at 6.88 and holds for 1.19 seconds. On the left Red keeps skating.",
    ),
    (
        "0054-red",
        2.48,
        "The emergency clear",
        "Blue is behind. On the right Blue knocks it away at 3.00. Red stays off the puck for a second. On the left Blue actually keeps it longer. A clear and a recovery solve different problems.",
    ),
    (
        "0015-blue",
        4.36,
        "A recovery we gave up",
        "On the left Red wins the second battle at 5.40 and holds to 6.63. On the right the late poke at 5.98 buys almost no time. Blue takes the puck back at 6.14.",
    ),
    (
        "0046-blue",
        4.19,
        "No goal, still in trouble",
        "The first new request is at 4.33. Blue scores at 5.72 on the left. On the right Blue carries all the way to 9.00. Red never controls the puck in either run. This is one of the four plays that prompted the change.",
    ),
    (
        "0063-blue",
        0.78,
        "Red catches up after a long chase",
        "Blue scores at 7.29 on the left. On the right Red is still chasing late and makes contact at 7.92. No single recovery lasts half a second. The first change was all the way back at 0.93.",
    ),
    (
        "0100-red",
        3.47,
        "Neither defender owns the puck",
        "The defending decision changes at 3.67. Red scores at 7.06 on the left. On the right Red loses control at 6.93 and never gets it back. Check the goalie and puck in the overhead view.",
    ),
    (
        "0117-red",
        1.10,
        "Get back and start again",
        "Red scores at 5.32 on the left. On the right Red loses the puck at 5.58. Blue first gains control at 6.80 and controls the last 0.62 seconds. This was another known failure.",
    ),
    (
        "0049-red",
        3.55,
        "Stay with the puck after contact",
        "Look at the handoffs in the scramble on the right. Blue wins it at 4.36 and holds until 6.25. After a one-tick gap Blue carries for another 1.10 seconds. On the left Red comes away with the puck late.",
    ),
]


SEIZE = [
    (
        "0097-blue",
        3.54,
        "Would you clear this one?",
        "Red has fallen behind Blue. On the left Red takes it off the stick at 4.26, recovers at 4.37 and carries for 1.30 s. On the right Red gets there four ticks earlier but only holds it for 0.23 s. Watch Red come back for another try at 6.73.",
    ),
    (
        "0088-red",
        4.71,
        "One tick of control can save a rush",
        "On the right Blue dislodges the puck at 5.45. Blue controls it for one tick. Red cannot get it back before time runs out. On the left Blue carries for nearly a second, but Red ends up with it.",
    ),
    (
        "0088-blue",
        2.16,
        "Red comes back for the loose puck",
        "On the right Red knocks it off at 2.87. Blue regains control, then Red takes over from 4.62 to 7.22. On the left Blue scores at the end of the rush. The first different input was at 1.77, well before the result.",
    ),
    (
        "0035-blue",
        5.97,
        "A counterattack lost",
        "Watch the second battle. The ordinary reach on the left wins the puck from Blue at 7.14. Red secures it at 7.43 and can skate away. On the right Blue keeps it until 8.23. The difference began much earlier at 1.03.",
    ),
    (
        "0109-red",
        7.36,
        "A last chance at the carrier",
        "On the right Red regains the puck at 8.13. Blue is already beaten but knocks it off at 8.40 and carries for 0.51 s. On the left Red has the puck until 8.75. The clock cuts this play short.",
    ),
]


def recoveries(book, results):
    if set(book) != set(results):
        raise ValueError("Missing tape")
    values = {}
    for key, row in book.items():
        if results[key]["meta"] != row["meta"] or results[key]["summary"] != film.summarize(row):
            raise ValueError("Wrong tape or count")
        values[key] = dict(attacking=[], defending=[])
    return values


def read(p, folder, source):
    result = json.loads(p.read_bytes())
    if result["tag"] != source:
        raise ValueError("Wrong player order")
    data = json.loads((folder / (source + "All.json")).read_bytes())["byStart"]
    recount.check_set(data, source)
    for role in ("carrier", "defender"):
        if breakout.tally(data, result["rows"], role) != result["summary"][role]:
            raise ValueError("Check event totals")
    return data, result


def evidence(cache, records, tags, reports, log, cuts, focus="defending"):
    sets = [cache / ("film" + k) for k in tags]
    columns = []
    counts = []
    for tag, folder, report in zip(tags, sets, reports, strict=True):
        book, result = read(report, records, tag)
        if tag == tags[0]:
            flags = crossfilm.log(records, log, book)
        info = recoveries(book, json.loads((folder / "list.json").read_bytes()))
        for e in result["rows"]:
            side = {"carrier": "attacking", "defender": "defending"}[e["role"]]
            info[e["key"]][side].append(e)
        for key, row in info.items():
            for role, view in (("carrier", "attacking"), ("defender", "defending")):
                if [v["tick"] for v in row[view]] != [
                    v["tick"] for v in book[key]["events"][role]["hits"]
                ]:
                    raise ValueError("Mismatched time")
        columns.append(info)
        counts.append(result["summary"]["defender"])
    picked = []
    for key, jump, title, note in cuts:
        if flags[key]["early"] or not flags[key]["acted"]:
            raise ValueError("Expected a matched change")
        picked.append(dict(key=key, title=title, note=note, jump=jump, role=focus, series=0))
    times = {key: [v[key] for v in columns] for key in columns[0]}

    return sets, counts, picked, times


def assemble(a):
    inside = a.inside
    tags, labels, log, cuts = (
        (("U", "AH"), ["Evade|Turn forecast", "Evade|Inside"], "stopturn", INSIDE)
        if inside
        else (("P", "Q"), ["Evade|Switch", "Evade|Pursuit"], "pursuitpress", CUTS)
    )
    if getattr(a, "seize", False):
        tags, labels, log, cuts = ("Q", "AJ"), ["Evade|Pursuit", "Evade|Seize"], "seize", SEIZE
    sets, counts, picked, times = evidence(
        a.cache, a.records, tuple("exchange" + tag for tag in tags), (a.left, a.right), log, cuts
    )

    def compare(k):
        return " and ".join(str(c["shifts"][k]) for c in counts)

    film.assemble(
        SimpleNamespace(
            sets=sets,
            labels=labels,
            pair=[(0, 1, "Defending against Evade")],
            clips=picked,
            highlights=None,
            reel=not a.all,
            recoveries=times,
            partial=True,
            title="Recover or clear?"
            if cuts is SEIZE
            else "Stay with the rush"
            if inside
            else "From a poke to a counterattack",
            intro="Same attacker. Two defenders. Use the time buttons to freeze both views on the same tick.",
            note=(
                f"Across all 246 openings the ordinary reach and the new check secured half-second takeaways in {compare('held')} shifts. Separate late clears that kept the attacker off for one second came in {compare('clear')} shifts. Goals against fell from six to four but loose time rose by 31.22 s. These five selected plays include wins and losses."
                if cuts is SEIZE
                else f"Across 246 shifts the two defenders conceded 7 and 3 goals. Four known breakdowns inspired this change. Those four goals disappeared, but the attacker still kept the puck in one of them. Each defender secured a half-second takeaway on 28 starts and a one-second recovery on 10. They advanced two metres on {compare('breakout')}. Eight plays were selected."
                if inside
                else f"On all 246 openings, Switch and Pursuit secured half-second takeaways in {compare('held')} shifts. They got clear in {compare('free')} and advanced two metres in {compare('breakout')}. Late clears that kept the opponent off for a second came in {compare('clear')}. They conceded three and six goals and scored none. Seven examples are selected. Watch the puck after the first touch."
            ),
            view="hands",
            dest=a.dest,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "cache", "left", "right", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--all", action="store_true")
    series = p.add_mutually_exclusive_group()
    series.add_argument("--seize", action="store_true", help="Compare Pursuit with Seize")
    series.add_argument("--inside", action="store_true", help="Compare the turn forecast with Inside")
    assemble(p.parse_args())
