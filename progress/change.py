"""Watch the same paired start before and after an entry change, offline."""

import base64
import gzip
import hashlib
import json
from pathlib import Path

from phl_brains.ctu import cli, compare, hockey, series

from . import collect, movement, study

ROOT = Path(__file__).resolve().parent
SITE = ROOT.parent / "docs"


def load(source):
    """Accept an official local run with receipts or a reviewed JSON and film."""
    path = Path(source)
    doc = compare.read(path)
    if path.is_dir():
        films = []
        for j, leg in enumerate(doc["legs"]):
            receipt = series.load_receipt(path, doc["spec"], j)
            if leg != receipt["result"]:
                raise ValueError("Shift differs from the recorded receipt.")
            films.append(json.loads((path / receipt["directory"] / "rink.json").read_bytes()))
    else:
        with gzip.open(path.with_suffix(".json.gz"), "rb") as stream:
            encoded = stream.read(20_000_001)
        if len(encoded) > 20_000_000:
            raise ValueError("Oversized recording.")
        films = json.loads(encoded)
    collect.verify(doc, films)
    return doc, films


def focus(doc, films, j):
    leg = doc["legs"][j]
    side = 0 if doc["spec"]["solo"] else j % 2
    t = leg["tracking"]
    c = hockey.totals(t, side)
    captured = study.track(films[j], t["events"], c)
    skaters = leg["metrics"][side * 5 : side * 5 + 4]
    return dict(
        captured,
        roles=leg["roles"],
        goal=leg["goal"] * (1 - 2 * side),
        control=round(100 * c["possession"] / c["frames"], 1),
        blade=skaters[0]["controlTicks"] / 100,
        run=skaters[0]["longestSequence"],
        stops=sum(n for _, n in movement.stops(films[j], side)) / 30,
        attempts=sum(p["shots"] for p in skaters),
        onTarget=sum(p["targets"] for p in skaters),
        located=sum(p["placed"] for p in skaters),
    )


def first_difference(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def field(first, second):
    compare.compare(first, second)
    a, before = load(first)
    b, after = load(second)
    sa, sb = a["spec"], b["spec"]
    names = {cli.entry(x).digest: x.title() for x in ("edge", "rush", "house")}

    def label(team):
        return names.get(team, "Entry " + team[:8])

    shifts = []
    for j, (left, right) in enumerate(zip(before, after, strict=True)):
        if left[0] != right[0]:
            raise ValueError("Different opening coordinates.")
        shifts.append(
            dict(
                pair=[focus(a, before, j), focus(b, after, j)],
                changed=first_difference(left, right),
            )
        )
    return dict(
        comparison=True,
        shifts=shifts,
        mode=sa["mode"],
        build=sa["game"],
        solo=sa["solo"],
        repeat=sa["brains"] == sb["brains"],
        players=[label(sa["brains"][0]), label(sb["brains"][0]), label(sa["brains"][1])],
        schedule=[[p["start"], p["kind"]] for p in a["summary"]["pairs"]],
    )


def digest(text):
    return base64.b64encode(hashlib.sha256(text.encode("utf8")).digest()).decode("ascii")


def render(first, second):
    data = json.dumps(
        field(first, second), sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    # A single local HTML file needs no server, credentials or network access.
    # Include only project code. Keep every supplied value in inert JSON.
    script = (SITE / "study.js").read_text(encoding="utf8")
    styles = "\n".join((SITE / name).read_text(encoding="utf8") for name in ["bench.css", "study.css"])
    template = (ROOT / "change.html").read_text(encoding="utf8")
    if "</script" in script.lower() or "</style" in styles.lower():
        raise ValueError("Unexpected embedded markup.")
    page = template.replace("__SCRIPT_HASH__", digest(script)).replace("__STYLE_HASH__", digest(styles))
    page = page.replace("__SCRIPT__", script).replace("__STYLES__", styles)
    return page.replace("__DATA__", data.replace("<", "\\u003c")).encode("utf8")


def write(first, second, dest):
    if dest.suffix.lower() != ".html" or dest.exists():
        raise ValueError("Choose a new .html file for the comparison.")
    page = render(first, second)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(page)
