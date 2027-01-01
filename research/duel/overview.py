"""Put the public films and all-start paired reports in one offline review."""

import argparse
import base64
import json
from pathlib import Path
import re

from . import film

HERE = Path(__file__).resolve().parent
# File stem, tab, opening pick, precomputed pair, role changed, main measures
TRIALS = [
    (
        "check-twice",
        "Win it back",
        2,
        ["humancheck"],
        "defender",
        ["strip", "control", "escape", "result"],
    ),
    (
        "protect-the-puck",
        "Protect it",
        1,
        ["evadepress", "evadebase"],
        "carrier",
        ["escape", "moves", "flicks", "result"],
    ),
    ("pitch-study", "Reach low", 1, ["pitch"], "defender", ["direct", "strip", "danger", "result"]),
    ("release-or-lose", "Shoot", 1, ["shooting"], "carrier", ["targets", "shots", "moving", "result"]),
    (
        "defend-the-slot",
        "Defend the net",
        1,
        ["defendshot"],
        "defender",
        ["theirTargets", "strip", "danger", "result"],
    ),
    (
        "play-both-ways",
        "Switch roles",
        1,
        ["covernet", "carryout"],
        "defender",
        ["strip", "escape", "moves", "result"],
    ),
]
BOOKS = {
    "humancheck": ("exchangeA", "exchangeN"),
    "evadepress": ("exchangeG", "exchangeQ"),
    "evadebase": ("exchangeA", "exchangeP"),
    "pitch": ("exchangeA", "exchangeJ"),
    "shooting": ("slotA", "slotC"),
    "defendshot": ("slotC", "slotD"),
    "covernet": ("exchangeQ", "exchangeS"),
    "carryout": ("exchangeS", "exchangeT"),
}
SECONDS = {"control", "attackingTime", "moving", "skating", "pushing", "wall", "danger"}
KEYS = "control attackingTime moving skating pushing escape moves flicks direct strip lastResort danger wall shots targets gf ga".split()


def read(path):
    return json.loads(path.read_bytes())


def check_film(reports, panels, sides):
    for report, side in zip(reports, sides, strict=True):
        for panel in panels:
            row = report[panel["key"]]
            meta = row["meta"]
            if "1v1-" + panel["title"] != meta["opening"] or panel["kind"] != meta["kind"]:
                raise ValueError("Different film and scorecard starts")
            for team, role in (("attacking", "carrier"), ("defending", "defender")):
                card = panel["data"][side][team]
                for field in ("control", "strip", "moves", "gf", "ga", "shots", "targets"):
                    if card[field] != row[role][field]:
                        raise ValueError(f"Film result disagrees on {role} {field}")


def table(path, name, role, panels, sides, pair=None):
    old, new = BOOKS[name] if pair is None else pair
    source = read(path / (name + ".json"))
    reports = [read(path / (k + "All.json"))["byStart"] for k in (old, new)]
    other = "carrier" if role == "defender" else "defender"
    expected = 246 if old.startswith("exchange") else 82 if old.startswith("long") else 152
    if len(reports[0]) != expected or reports[0].keys() != reports[1].keys():
        raise ValueError("Incomplete pairing")
    for key in reports[0]:
        left, right = (r[key]["meta"] for r in reports)
        if any(left[k] != right[k] for k in ("seed", "seconds", "carrier", "index", "opening", "kind")):
            raise ValueError("Different opening conditions")
    check_film(reports, panels, sides)
    out = {}
    for kind in ("all", "facing", "close", "trailing"):
        part = source[kind]
        games = {
            r["meta"]["opening"].split("-")[1]
            for r in reports[0].values()
            if kind == "all" or r["meta"]["kind"] == kind
        }
        if len(games) != part["games"]:
            raise ValueError(f"Wrong source count for {name}")
        totals = {}
        for k in [*KEYS, "theirTargets", "lostClean"]:
            who = other if k in ("theirTargets", "lostClean") else role
            field = {"theirTargets": "targets", "lostClean": "strip"}.get(k, k)
            measured = part[who][field]
            values = []
            for tag, report in zip(("before", "after"), reports, strict=True):
                sample = [
                    r[who][field] for r in report.values() if kind == "all" or r["meta"]["kind"] == kind
                ]
                if len(sample) != part["n"] or sum(sample) != measured[tag]:
                    raise ValueError(f"Wrong data for {name} {field} {tag}")
                values.append(measured[tag])
            factor = 0.01 if k in SECONDS else 1
            totals[k] = [round(float(v) * factor, 2) for v in values]
        out[kind] = dict(n=part["n"], games=part["games"], score=totals)
    return out


def recordings(path):
    text = path.read_text(encoding="utf8")
    obj = re.search(r'<script type="application/json" id="payload">(.*?)</script>', text, flags=re.S)
    if not obj:
        raise ValueError("Expected an exported review")
    doc = json.loads(obj[1])
    found = re.findall(
        r'<script type="application/octet-stream" id="track-(\d+)-(\d+)">([0-9a-zA-Z+/=]+)</script>',
        text,
    )
    keys = {(int(i), int(j)) for i, j, _ in found}
    if len(found) != len(keys) or keys != {
        (i, j) for i in range(len(doc["panels"])) for j in range(len(doc["names"]))
    }:
        raise ValueError("Missing or repeated tape")
    for i, j, s in found:
        base64.b64decode(s, validate=True)
    return doc, found


def build(a):
    trials = []
    tracks = []
    for j, (file, label, pick, pairs, role, main) in enumerate(TRIALS):
        doc, clips = recordings(a.films / (file + ".html"))
        if len(pairs) != len(doc["pairs"]) or not 1 <= pick <= len(doc["highlights"]):
            raise ValueError("Wrong film")
        summaries = []
        for name, sides in zip(pairs, doc["pairs"], strict=True):
            records = a.slots if BOOKS[name][0].startswith("slot") else a.exchange
            summaries.append(table(records, name, role, doc["panels"], sides[:2]))
        trials.append(dict(name=label, doc=doc, pick=pick, groups=summaries, role=role, main=main))
        tracks.extend(
            f'<script type="application/octet-stream" id="track-{j}-{i}-{k}">{s}</script>'
            for i, k, s in clips
        )
    write(a.dest, trials, tracks)


def write(dest, trials, tracks):
    template = (HERE / "film.html").read_text(encoding="utf8")
    hub = (HERE / "overview.html").read_text(encoding="utf8")
    style, nav = hub.split("<!-- PANEL -->")
    template = (
        template.replace("</head>", style + "\n</head>")
        .replace("<main>", '<main><nav id="topics" aria-label="Compare skills"></nav>')
        .replace('id="deck"></p>', 'id="deck"></p>' + nav)
    )
    template = template.replace("<!-- SHIFTS -->", "\n".join(tracks))
    script = "\n".join(
        (HERE / f).read_text(encoding="utf8") for f in ("overview.js", "film.js", "clocks.js")
    )
    template = template.replace("/* PLAYER */", script).replace(
        "__PAYLOAD__", film.names(dict(studies=trials))
    )
    with dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(template)
    print(len(trials), "comparisons", len(tracks), "recordings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("films", "exchange", "slots", "dest"):
        p.add_argument(key, type=Path)
    build(p.parse_args())
