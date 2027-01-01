"""Assemble an interactive comparison from all 49 recorded plays of each contest."""

import argparse
import base64
import gzip
from pathlib import Path
import json
import numpy as np
from phl_brains.ctu import geometry, tracking
from . import film

N = 7
LABEL = ["Original", "Wrist −", "Wrist +", "Carve −", "Carve +", "Both −", "Both +"]


def choices(data):
    """Find an illustrative contest in which both players have a meaningful choice."""
    value = np.array([v["margin"] for v in data]).reshape(N, N)
    # Prefer a successful second move by each side, not just the worst mismatch.
    swings = np.minimum(value[0, 0] - value[0, 1:][None], value[1:, 1:] - value[0, 1:][None])
    a, b = np.unravel_index(int(swings.argmax()), swings.shape)
    return [int(a + 1), int(b + 1)]


def pack(folder):
    meta = json.loads((folder / "index.json").read_bytes())
    key = meta["key"]
    with np.load(folder / "result.npz", allow_pickle=False) as f:
        y = f["scores"]
        assert y.shape[:3] == (N * N + 1, 2, 34) and np.isfinite(y).all()
        assert not f["changes"][[0, -1]].any()
        assert abs(y[0, :, 7] - y[-1, :, 7]).max() <= 0.08
        assert f["trigger"][1] == meta["clock"]
        assert f["trigger"][0] == (5 if key.endswith("blue") else 0)
        moves = f["changes"]
    values = []
    summaries = []
    prefix = []
    checks = set()
    for i in range(N * N):
        r = json.loads((folder / str(i) / "list.json").read_bytes())[key]
        tape = json.loads(
            gzip.decompress(
                base64.b64decode((folder / str(i) / (key + ".txt")).read_bytes(), validate=True)
            )
        )
        t = meta["clock"]
        n = list(np.cumsum(tape["lengths"])).index(t) + 1
        indices = [0, 1, 2] + [8 + 14 * w + j for w in range(4) for j in (0, 1, 2, 5, 6, 7, 8, 9, 10)]
        prefix.append(np.cumsum(tape["track"][:t], axis=0)[:, indices])
        checks.add(
            film.names(
                [
                    [side["cmd"][:n], side["contacts"][:t], side["hold"][:t]]
                    for side in tape["rows"].values()
                ]
            )
        )
        summaries.append(r["summary"])
        score = y[i]
        t = int(score[0, 22])
        carry, defend = [round(float(v) * t) for v in score[:, 7]]
        values.append(
            dict(
                margin=carry - defend,
                attack=carry,
                protect=defend,
                ticks=t,
                strip=bool(score[1, 1]),
                interrupt=bool(score[1, 2]),
                save=bool(score[1, 3]),
                clear=bool(score[1, 25]),
                changes=moves[i].tolist(),
            )
        )
    if len(checks) != 1 or np.ptp(np.array(prefix), axis=0).max() > 3:
        raise ValueError("Divergent approach on practice ice")
    return dict(
        key=key,
        title=f"G{meta['source']:03d} · Frame {meta['frame']}",
        kind=meta["kind"],
        carrier=int(key.endswith("blue")),
        data=summaries,
        cells=values,
        clock=meta["clock"],
        example=choices(values),
    )


def emit(dest, sources, obj, order):
    """Keep panel coordinates distinct from each exercise's storage order."""
    js = "\n".join(
        (film.HERE / f).read_text(encoding="utf8") for f in ["replies.js", "film.js", "clocks.js"]
    )
    template = (film.HERE / "film.html").read_text(encoding="utf8")
    template = template.replace("/* PLAYER */", js).replace("__PAYLOAD__", film.names(obj))
    first, last = template.split("<!-- SHIFTS -->")
    with dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(first)
        for i, (p, d) in enumerate(zip(obj["panels"], sources, strict=True)):
            for k, index in enumerate(order):
                b = (d / str(index) / (p["key"] + ".txt")).read_text(encoding="ascii")
                base64.b64decode(b, validate=True)
                f.write(f'<script id="track-{i}-{k}" type="application/octet-stream">{b}</script>\n')
        f.write(last)


def build(a):
    panels = [pack(p) for p in a.sources]
    if len(set(p["key"] for p in panels)) != len(panels):
        raise ValueError("Duplicate illustration")
    obj = dict(
        headline="One puck, two decisions",
        title="Try a check, then see if the carrier can beat it. Both skaters read the play again after every input.",
        description=(
            "Practice on CTU ice from human replay positions. These are deliberately tried options, not learned choices. "
            "The two skaters keep their own memories. No one gets the other player’s inputs. "
            "Goalie inputs stay fixed. Practice resets are checked to within 3 mm on the approach and may differ in spin. The seconds in the table start at the decision. The film above includes the approach. "
            "A clean takeaway needs a direct disruption and at least half a second of new control. "
            "The + and − signs refer to the skater’s stick hand. Opposite hands reverse the direction. "
            "Wrist changes aim over three decisions. Carve tries up to six skating decisions with sprint. Both combines a wider stroke with the carve. "
            "An option can end early if possession changes."
        ),
        net=geometry.NET,
        half=tracking.HALF,
        height=tracking.HEIGHT,
        panels=panels,
        names=[x + "|" + y for x in LABEL for y in LABEL],
        pairs=[[0, 0, "Challenge"]],
        replies=LABEL,
        highlights=[],
    )
    emit(a.dest, a.sources, obj, range(N * N))
    print("Wrote", len(panels), "x 49 plays", a.dest.stat().st_size)
    for p in panels:
        i, j = p["example"]
        print(p["key"], i, j, [p["cells"][k]["margin"] for k in (0, j, i * N + j)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    build(p.parse_args())
