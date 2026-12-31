"""Watch both players through every first clean takeaway in one series."""

import argparse
import base64
import gzip
import json
from pathlib import Path
from . import film


def describe(r, end, other, ours, first, count):
    span = r["hold"]
    if end["why"] == ["end"]:
        explanation = "The skater holds until the end of the recording."
        text = "Keeps it to the end"
    else:
        words = {
            "reach": "blade gap reaches 88 cm",
            "speed": "speed difference reaches 8 m/s",
            "time": "last touch is over 0.30 s old",
            "height": "puck is at least 50 cm high",
            "opponent": "opposing blade touches",
            "body": "contact interrupts control",
            "fall": "skater falls",
            "goalie": "goalie touches",
        }
        explanation = "At %.2f s the %s." % (
            end["end"] * 0.01,
            " and the ".join(words[k] for k in end["why"]),
        )
        if end["why"] == ["time"]:
            explanation += " The blade is %.2f m away." % end["gap"]
        if first is None:
            explanation += " Neither skater gets control again before the recording ends."
            text = "Loose through the end"
        elif count:
            explanation += " %s has it again at %.2f s." % (ours, first * 0.01)
            text = "Recovers after a gap"
        else:
            explanation += " %s gets it back at %.2f s." % (other, first * 0.01)
            text = "Gives it back"
    return text, (
        "%s takes control at %.2f s and holds for %.2f s. " % (ours, r["start"] * 0.01, span * 0.01)
    ) + explanation


def select(key, entry, r, end, video):
    meta = entry["meta"]
    side = 1 - meta["carrier"] // 5
    data = video["rows"][str(side)]
    p = r["start"] + r["hold"]
    length = len(data["hold"])
    if (
        p != end["end"]
        or length != r["available"] + r["start"]
        or not all(data["hold"][r["start"] : p])
        or (p < length and data["hold"][p])
        or not data["hits"][r["hit"]]
        or not any(h["held"] and h["tick"] == r["hit"] for h in entry["summary"]["defending"]["breaks"])
    ):
        raise ValueError("Inconsistent giveaway")
    next_at = next((t for t in range(p, length) if data["hold"][t] or data["opp"][t]), None)
    ours = "Blue" if side else "Red"
    text, note = describe(
        r, end, "Red" if side else "Blue", ours, next_at, next_at is not None and data["hold"][next_at]
    )
    title = f"{key} · {r['hold'] * 0.01:.2f} s · {text}"
    scene = dict(
        key=key,
        title=title,
        note=note,
        series=0,
        role="defending",
        jump=max(0, r["hit"] - 35) * 0.01,
        marks=sorted({v for v in (r["hit"], r["start"], p, next_at) if v is not None and v < length}),
    )
    panel = dict(
        key=key,
        title=meta["opening"][4:],
        kind=meta["kind"],
        carrier=1 - side,
        data=[entry["summary"]],
        hit=r["hit"],
        start=r["start"],
        gap=p if p < length else None,
        next=next_at,
    )
    return panel, scene


def build(a):
    study = json.loads(a.transitions.read_bytes())
    rows = study["details"][study["series"].index(a.name)]
    incidents = json.loads(a.spills.read_bytes())[a.name]
    cache = json.loads((a.cache / "list.json").read_bytes())
    if (
        study["role"] != "defender"
        or len(cache) != study["shifts"]
        or set(rows) != set(incidents)
        or {k for k, v in cache.items() if v["summary"]["defending"]["strip"]} != set(rows)
        or not rows
        or len(a.first) != len(set(a.first))
        or set(a.first) - set(rows)
    ):
        raise ValueError("Need all clean takeaways by the starting defender")
    panels = []
    picks = []
    clips = []
    for key in a.first + sorted(rows.keys() - set(a.first)):
        src = (a.cache / (key + ".txt")).read_text("ascii")
        clip = json.loads(gzip.decompress(base64.b64decode(src, validate=True)))
        panel, scene = select(key, cache[key], rows[key], incidents[key], clip)
        panels.append(panel)
        picks.append(scene)
        clips.append(src)
    data = dict(
        headline="What happens after the steal?",
        title=f"{len(rows)} of {len(cache)} shifts produced a clean takeaway. Watch the first one in each shift from both sides.",
        description="The starting defender is on the left. The right follows the skater who lost the puck. Both views use the same recorded Puck and CTU play. Read shows the skater’s estimate before acting. Control uses contact, speed and blade distance after the action. A gap alone does not mean the opponent stole it.",
        panels=panels,
        view="hands",
        net=film.g.NET,
        half=film.tracking.HALF,
        height=film.tracking.HEIGHT,
        names=["Carrier|Defender"],
        pairs=[[0, 0, "Both sides"]],
        dual=True,
        highlights=picks,
    )

    def file(k):
        return (film.HERE / k).read_text(encoding="utf8")

    js = "\n".join(file(k) for k in ("turnfilm.js", "film.js", "clocks.js"))
    template = file("film.html").replace("/* PLAYER */", js).replace("__PAYLOAD__", film.names(data))
    first, last = template.split("<!-- SHIFTS -->")
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(first)
        for i, src in enumerate(clips):
            f.write(f'<script type="application/octet-stream" id="track-{i}-0">{src}</script>\n')
        f.write(last)
    print(a.dest.name, len(clips), a.dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    for k in ("cache", "transitions", "spills", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", nargs="+", default=[])
    build(p.parse_args())
