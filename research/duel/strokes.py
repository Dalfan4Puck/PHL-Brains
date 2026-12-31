"""Make an interactive wrist exercise from measured responses to the same ordinary player."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from . import film, hands, swing, lead, run

N = hands.N


def describe(k):
    if k == 0:
        return "Regular wrist"
    if k == N:
        return "Repeat regular wrist"
    i, offset = hands.ACTIONS[k].astype(int)
    return "Path " + str(i + 1) + {-1: " −", 0: "", 1: " +"}[offset]


def read(path, player=None):
    with np.load(path / "trial.npz", allow_pickle=False) as f:
        data = dict(f)
    y = data["scores"]
    if not swing.clean(y[None], data["drift"][None])[0]:
        raise ValueError("Unstable reference")
    codes = data["choices"]
    # Arrow labels and the value panel refer to measured outcomes from the
    # instant of the changed decision, without any credit for the approach.
    first = int(lead.timebase(int(data["step"]))[-1])
    movements = np.zeros((N + 1, 3, 2))
    movements[:N] = codes[:, [12, 13, 22, 23, 32, 33]].reshape(N, 3, 2)
    spans = np.rint(100 * movements).astype(int).tolist()
    cards = []
    src = []
    key = None
    who = int(data["side"])
    base = None
    seat = None
    for i in range(N + 1):
        root = path / str(i)
        item = json.loads((root / "list.json").read_bytes())
        (name,) = item
        meta = item[name]["meta"]
        if key is not None and (key != name or base != meta["opening"] or seat != meta["carrier"] // 5):
            raise ValueError("Different starts")
        base, key, seat = meta["opening"], name, meta["carrier"] // 5
        cards.append(item[name]["summary"])
        packed = (root / (key + ".txt")).read_text("ascii")
        video = json.loads(gzip.decompress(base64.b64decode(packed, validate=True)))
        control = sum(video["lengths"][: int(data["step"])])
        if control != first or sum(video["lengths"]) - first != int(y[i, swing.NAMES.index("clock")]):
            raise ValueError("Bad branch clock")
        if i == 0:
            ref = video
        for k in ("0", "1"):
            n = int(data["step"])
            if video["rows"][k]["cmd"][:n] != ref["rows"][k]["cmd"][:n]:
                raise ValueError("Different approach")
        src.append(packed)
    records = []
    for row in y:
        item = dict(zip(swing.NAMES, row))
        t = int(item["clock"])
        cases = dict(
            own=round(float(item["own"]) * t),
            rival=round(float(item["them"]) * t),
            clock=t,
            check=bool(item["direct"]),
            take=bool(item["clean"]),
            exit=bool(item["lateClear"]),
            goal=int(item["goal"]),
            move=bool(item["crossed"]),
        )
        records.append(cases)
    net = [r["own"] - r["rival"] for r in records]
    best = int(np.argmax(net[1:N])) + 1
    # A policy may subsequently use one of these motions. Holding a
    # particular example out is a property of the fit, not of this viewer.
    suggest = player(data["x"], codes)[0] if player else None
    role = "attacking" if seat == who else "defending"
    section = dict(
        key=key,
        title=base[4:],
        carrier=seat,
        kind="studio",
        data=cards,
        at=first,
        paths=spans,
        results=records,
        example=best,
        selected=suggest,
        chosen=suggest if suggest else best,
        seat=who,
    )
    mark = dict(
        key=key,
        title=("Blue" if who else "Red") + " · " + base[4:],
        jump=max(0, first - 27) / 100,
        series=0,
        role=role,
    )
    return section, mark, src


def build(a):
    player = None
    if a.skill:
        from . import actor

        pack = actor.load(a.skill)[32]
        if pack is None:
            raise ValueError("No selector")
        player = pack[1]
    panels = []
    cues = []
    blocks = []
    for folder in a.cases:
        panel, cue, src = read(folder, player)
        if panel["key"] in [r["key"] for r in panels]:
            raise ValueError("Duplicate example")
        panels.append(panel)
        cues.append(cue)
        blocks.append(src)
    names = [describe(j) for j in range(N + 1)]
    data = dict(
        headline="One rush, twelve wrist choices",
        title="Choose a motion to try on the right. The opponent reacts to the changed play. Compare the regular wrist on the left.",
        description="Recorded Puck + CTU practice. Both skaters make independent decisions. Up to four wrist requests change. The goalie inputs stay fixed. Numbers on the buttons are the change in our control time minus theirs, in seconds, from the decision onward. The reference repeats the same inputs up to the choice. Slight physics differences can grow even with the same policy. These examples were selected for study.",
        names=names,
        studio=True,
        view="hands",
        net=film.g.NET,
        half=film.tracking.HALF,
        height=film.tracking.HEIGHT,
        panels=panels,
        highlights=cues,
        pairs=[[0, 1, "Experiment"]],
        model=run.digest(a.skill) if a.skill else None,
    )

    def src(name):
        return (film.HERE / name).read_text("utf8")

    template = src("film.html")
    player = "\n".join(src(k) for k in ("strokes.js", "film.js", "clocks.js"))
    template = template.replace("/* PLAYER */", player).replace("__PAYLOAD__", film.names(data))
    first, last = template.split("<!-- SHIFTS -->")
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(first)
        for j, block in enumerate(blocks):
            for k, entry in enumerate(block):
                f.write(f'<script type="application/octet-stream" id="track-{j}-{k}">{entry}</script>\n')
        f.write(last)
    print(a.dest.name, len(panels), a.dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("cases", nargs="+", type=Path)
    p.add_argument("--skill", type=Path)
    build(p.parse_args())
