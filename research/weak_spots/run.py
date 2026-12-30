"""Every number of the page: the habits of the house player and nine questions to all players.

    python -m research.weak_spots.run                                  # the tables, from results.json
    python -m research.weak_spots.run --exam local/tonight/exam        # nine questions to a brain: any folder that research/brain/exam.py can read
    python -m research.weak_spots.run --count --data local --fetch     # count again: two minutes, and 950 MB to download. Writes results.json and starts.json

Needs NumPy. The shifts are published recordings, checked by size and SHA-256. People: eight open games from packs 1 to 11.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

from research.weak_spots import habits, starts

HERE = Path(__file__).resolve().parent
SHORT = {
    "go": "free road to the net, taken", "keep": "alone against more, still not lost after 4 s", "hunt": "more men, lone carrier stopped in 3 s",
    "home": "ran back after a loss up front", "cover": "their free man at our net covered", "feed": "our free man at their net fed",
    "loose": "nearest to a loose puck and got it", "stuck": "free again after standing against something", "behind": "from behind the net to the front",
}


def results():
    return json.loads((HERE / "results.json").read_text(encoding="utf-8"))


def count(data, fetch=False, names=("stock", "link", "flow", "people")):
    rows = defaultdict(list)

    def also(film, s, side, who):
        if who == "people" or who == "house" and film.startswith(("stock", "link")):
            c, _ = habits.habits(s, side)
            rows["people" if who == "people" else habits.lineup(s, side)].append((film, s.start, c, []))
    tally, chosen = starts.count(data, fetch, names, also=also)
    return dict(habits={k: habits.line(habits.total(rows[k])) for k in sorted(rows)}, questions=tally), chosen


def ask(rows):
    """The nine questions to one side. rows: (exam.Shift, side). {question: [yes, asked]}, and the habits of the other side"""
    said, c = {q: [0, 0] for q in starts.QUESTIONS}, Counter()
    for s, side in rows:
        c.update(habits.habits(s, side)[0])
        for q, _, _, yes in starts.moments(s, side):
            if yes is not None:
                said[q][0], said[q][1] = said[q][0] + int(yes), said[q][1] + 1
    return said, c


def card(rows):
    """Lines to print: his answers, those of the other side in the same shifts, and the house player and people elsewhere"""
    (mine, c), (other, _), told = ask(rows), ask([(s, 1 - side) for s, side in rows]), results()["questions"]

    def theirs(who, q):
        cells = told[who].get(q, {}).values()
        yes, asked = sum(a for a, _ in cells), sum(b for _, b in cells)
        return f"{yes} of {asked}" if asked else "never"
    out = [f"{SHORT[q]}: {mine[q][0]} of {mine[q][1]}, the other side in the same shifts {other[q][0]} of {other[q][1]} "
           f"(elsewhere the house player {theirs('house', q)}, people {theirs('people', q)})" for q in starts.QUESTIONS]
    return out + [f"their long spells without a second man of ours: {c['alone']} of {c['their long spells']} (house player with more men 45 of 50, people 597 of 702)"]


GROUPS = {"1 : 1": ["1v1"], "1 : 2, 3 or 4": ["1v2", "1v3", "1v4"], "2, 3 or 4 : 1": ["2v1", "3v1", "4v1"], "2 : 2 and 3 : 3": ["2v2", "3v3"], "4 : 4": ["4v4"],
          "People, 4 : 4": ["people"]}
WHO = "house", "Gather", "Cradle Lines", "Link", "Flow", "people"


def rows_of_the_page(r):
    """The rows of the three tables of README.md. The test looks for them there"""
    from research.weak_spots import notice
    out = []
    for name, group in GROUPS.items():
        add = lambda key: sum(r["habits"][k][key] for k in group if k in r["habits"])
        pair = lambda a, b, unit="": f"{add(a):.0f} of {add(b):.0f}{unit}" if add(b) else "none"
        shifts = f"{add('minutes') / 2:.0f} minutes" if name[0] == "P" else f"{add('shifts')}"
        second = "" if name.startswith("1") else pair("alone", "their_long_spells")
        out.append(f"| {name} | {shifts} | {pair('road', 'half', ' s')} | {second} | {pair('free', 'man_at_net', ' s')} | {pair('open', 'losses_their_half')} |".replace("|  |", "| |"))
    for q in starts.QUESTIONS:
        cells = []
        for who in WHO:
            v = r["questions"].get(who, {}).get(q, {}).values()
            cells.append(f"{sum(a for a, _ in v)} of {sum(b for _, b in v)}" if v else "never")
        out.append(f"| {SHORT[q][0].upper()}{SHORT[q][1:]} | " + " | ".join(cells) + " |")
    for case in notice.ALL:
        cells = []
        for who in r.get("notice", {}):
            for group in ("with the puck", "without"):
                v = r["notice"][who][case].get(group)
                cells.append(f"{100 * v[0]:.0f}%" if v else "")
        out.append(f"| {notice.NAMES[case]} | " + " | ".join(cells) + " |")
    for name, told in r.get("brains", {}).items():
        out += [f"| {SHORT[q][0].upper()}{SHORT[q][1:]} | {a} of {b} | {c} of {d} |" for q, (a, b, c, d) in told["questions"].items()]
    return out


def show(r, by=False):
    head = "shifts", "they_have_it", "we_have_it", "road_share", "behind_share", "alone", "their_long_spells", "ran", "losses", "open", "losses_their_half", "free_share", "tired_share"
    print("Habits of the house player, his men against ours. Shares in percent.\n" + f"{'':8s}" + "".join(f"{h[:13]:>14s}" for h in head))
    for k, row in r["habits"].items():
        print(f"{k:8s}" + "".join(f"{str(row[h]) if row[h] is not None else '':>14s}" for h in head))
    print("\nNine questions: yes of asked")
    starts.show(r["questions"], by)


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exam", type=Path, help="a folder with shifts of a brain")
    p.add_argument("--keep", metavar="NAME", help="with --exam: write his answers and those of the other side into results.json")
    p.add_argument("--count", action="store_true")
    p.add_argument("--data", type=Path, default=Path("local"), help="the folder that holds stock/, link/ and flow/")
    p.add_argument("--fetch", action="store_true", help="download what is missing")
    p.add_argument("--by-lineup", action="store_true")
    p.add_argument("--page", action="store_true", help="the rows of the tables in README.md")
    a = p.parse_args()
    if a.page:
        return print("\n".join(rows_of_the_page(results())))
    if a.exam:
        from research.brain import exam
        rows = [(s, s.side) for s in exam.folder(a.exam)]
        print("\n".join("SUMMARY " + line for line in card(rows)))
        if a.keep:
            (mine, _), (other, _), r = ask(rows), ask([(s, 1 - side) for s, side in rows]), results()
            r.setdefault("brains", {})[a.keep] = dict(shifts=len(rows), questions={q: mine[q] + other[q] for q in starts.QUESTIONS})
            (HERE / "results.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        return
    if a.count:
        r, chosen = count(a.data, a.fetch)
        starts.write(chosen)
        r["starts"] = dict(number=len(chosen), solved=sum(c["recorded"] for c in chosen), sha256=hashlib.sha256((HERE / "starts.json").read_bytes()).hexdigest())
        old = results() if (HERE / "results.json").exists() else {}
        (HERE / "results.json").write_text(json.dumps(old | r, indent=1) + "\n", encoding="utf-8")
    show(results(), a.by_lineup)


if __name__ == "__main__":
    main()
