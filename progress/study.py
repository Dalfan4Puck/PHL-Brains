"""Pair 30 Hz films with the closest human opening in each schedule."""

import base64
import html
import json
import struct
from pathlib import Path

from phl_brains.ctu import hockey

from . import windows


def encode(frames):
    """Little-endian signed centimetres. Each frame is 43 consecutive shorts."""
    pack = struct.Struct("<43h").pack
    return base64.b64encode(b"".join(pack(*frame) for frame in frames)).decode("ascii")


def track(frames, events, counts):
    return dict(
        packed=encode(frames),
        n=len(frames) - 1,
        events=events,
        kept=counts["kept"],
        moves=counts["moves"],
        passes=counts["passes"],
        shots=counts["attempts"],
        targets=counts["targets"],
        placed=counts["placed"],
        loose=round(100 * counts["unresolved"] / counts["frames"], 1),
    )


def examples(run, doc, movies, human):
    stage = run["stage"]
    if stage not in windows.PUBLIC or run["game"] != windows.BUILD:
        return
    template = Path(__file__).with_name("study.html").read_text(encoding="utf8")
    schedule = [(p["start"], p["kind"]) for p in run["pairs"]]
    for i, (code, kind) in enumerate(schedule):
        match = human[code]
        if match["stage"] != stage:
            raise ValueError("Wrong schedule for this recording.")
        plays = []
        for j in (2 * i, 2 * i + 1):
            measures = doc["legs"][j]["tracking"]
            counts = hockey.totals(measures, 0) + hockey.totals(measures, 1)
            plays.append(track(movies[j], measures["events"], counts))
        other = track(match["track"], match["events"], match)
        item = dict(
            id=run["id"],
            start=code,
            kind=kind,
            stage=stage,
            schedule=schedule,
            pair=i,
            players=[run["candidate"], run["opponent"]],
            plays=plays,
            other=other,
            game=match["game"],
            interval=match["interval"],
            frame=match["frame"],
        )
        data = json.dumps(item, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        output = template.replace("__CODE__", html.escape(code)).replace(
            "__DATA__", data.replace("<", "\\u003c")
        )
        yield run["id"] + "-" + code + ".html", output.encode("utf8")
