"""Single-camera playback of measured CTU long shifts with the two players' possession estimates."""

import argparse
import base64
import gzip
from pathlib import Path

from phl_brains.ctu import geometry, tracking

from . import breakout, film, longshift, recount, review, run

NAMES = {recount.BOTH_ENDS: "Two-way", recount.SHOOTING: "Shooter", recount.COMPOSURE: "Composure"}
HERE = Path(__file__).parent


def fixture(path, leg):
    if longshift.board(path) != recount.LONG_MANIFEST:
        raise ValueError("Unknown fixture list")
    return {
        key: dict(
            players=recount.LONG_ALL[leg],
            seconds=longshift.SECONDS,
            seed=seed,
            index=i,
            carrier=5 * side,
            kind=str(d["kind"][i]),
            opening=f"1v1-G{d['game'][i]:03d}-{d['tick'][i]}",
        )
        for d, i, side, key, seed in run.schedule(path, longshift.GROUP, True)
    }


def story(entry, view, contacts):
    """Events describe the whole recorded play. They are never sent to either skater."""
    rows = []

    def event(tick, side, title, detail="", *tags):
        if not 0 <= tick < entry["ticks"] or side not in (0, 1):
            raise ValueError("Invalid marker")
        rows.append(dict(t=int(tick), s=int(side), name=title, detail=detail, tags=list(tags)))

    side = int(entry["meta"]["carrier"] // 5)
    last = None
    spans = []
    for i, role in enumerate(("carrier", "defender")):
        us = side ^ i
        for a, b in entry["events"][role]["control"]:
            if b - a >= 50:
                spans.append((a, b, us))
        for a, b in view["rows"][us]["spans"]:
            event(a, us, "Full sweep", f"{(b - a + 1) * 10} ms", "sweep")
    for hit in contacts:
        slot = hit["us"] // 5
        how = {2: "Backhand", 3: "Forehand"}.get(view["rows"][slot]["hits"][hit["tick"]], "Stick")
        label = "Recovery" if hit["held"] else "Clear" if hit["clear"] else "Poke"
        if hit["beaten"]:
            label += " from behind"
        if hit["held"]:
            detail = f"{how} · {(hit['end'] - hit['start']) / 100:.2f} s hold"
        elif hit["clear"]:
            detail = how + " · no return for 1 s"
        else:
            detail = how + (" · opponent got it back" if hit["returned"] else " · no secured hold")
        tags = ["check"]
        if hit["beaten"]:
            tags.append("behind")
        if hit["held"]:
            tags.append("recovery")
            if how == "Backhand":
                tags.append("back")
        elif hit["clear"]:
            tags.append("clear")
        elif hit["returned"]:
            tags.append("return")
        event(hit["tick"], slot, label, detail, *tags)
        if hit["breakout"]:
            event(hit["breakoutAt"], slot, "Skates clear", "2 m up ice during the hold", "exit")
    for a, b, us in sorted(spans):
        if last != us:
            if not any(h["us"] == 5 * us and h["start"] == a for h in contacts):
                event(
                    a,
                    us,
                    "Takes control" if last is None else "Wins it back",
                    f"{(b - a) / 100:.2f} s hold",
                )
            last = us
    for shot in view["shots"]:
        if shot["actor"] in (0, 5):
            label = {
                "keeper": "Keeper touch",
                "goal": "Scoring shot",
                "plane": "On target",
                "blocked": "Blocked",
                "iron": "Frame",
                "wide": "Wide",
                "timeout": "End of shift",
            }.get(shot["result"], "Shot")
            event(
                shot["tick"],
                shot["actor"] // 5,
                "Shot · " + label,
                f"{shot['speed']:.1f} m/s from {abs(shot['depth']):.1f} m out",
                "shot",
            )
    if view["goal"]:
        event(entry["ticks"] - 1, int(view["goal"] < 0), "Goal", "Play ends here", "goal")
    return sorted(rows, key=lambda x: x["t"])


def pack(folder, fixture):
    recount.audit(folder)
    entry = review.leg(folder)
    if entry["meta"] != fixture:
        raise ValueError("Wrong source or player")
    view = film.card(folder, entry)
    seats = []
    for seat in range(2):
        side = seat ^ (fixture["carrier"] // 5)
        role = ("carrier", "defender")[side]
        row = entry[role]
        seats.append(
            dict(
                name=NAMES[fixture["players"][side]],
                control=row["control"],
                shots=row["shots"],
                targets=row["targets"],
                moves=row["moves"],
                checks=row["disruptions"],
            )
        )
    chapters = story(entry, view, list(breakout.shift(folder, entry)))
    payload = base64.b64encode(
        gzip.compress(film.names(view).encode(), compresslevel=5, mtime=0)
    ).decode("ascii")
    return dict(
        key=folder.name,
        source=fixture["opening"][4:],
        kind=fixture["kind"],
        sides=seats,
        length=entry["ticks"],
        events=chapters,
    ), payload


def write(a):
    manifest = fixture(a.course, a.leg)
    keys = a.keys or list(manifest)
    if len(set(keys)) != len(keys) or not keys or set(keys) - set(manifest):
        raise ValueError("Unknown or repeated games")
    slides = []
    tracks = []
    for i, key in enumerate(keys):
        row, trace = pack(a.root / a.leg / key, manifest[key])
        slides.append(row)
        tracks.append(f'<script type="application/octet-stream" id="shift{i}">{trace}</script>')
    page = (HERE / "shiftfilm.html").read_text(encoding="utf8")
    lines = (HERE / "shiftfilm.js").read_text(encoding="utf8")
    doc = dict(
        games=slides,
        total=len(manifest),
        leg=a.leg,
        net=geometry.NET,
        half=tracking.HALF,
        height=tracking.HEIGHT,
    )
    page = (
        page.replace("<!-- TAPES -->", "\n".join(tracks))
        .replace("/* CODE */", lines)
        .replace("__DATA__", film.names(doc))
    )
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(page)
    print(len(keys), "recorded shifts", sum(t["length"] for t in slides), "ticks", a.dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("course", "root", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--leg", default="longD", choices=recount.LONG_ALL)
    parser.add_argument("--keys", nargs="+")
    write(parser.parse_args())
