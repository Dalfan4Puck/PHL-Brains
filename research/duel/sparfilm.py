"""Recover both skaters' decision clocks from an optional training tape. No re-simulation."""

from pathlib import Path
import argparse
import json
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
from phl_brains.ctu import protocol
from . import practicefilm, pool, rally, film


def decode(f):
    game, tick, focus = map(int, f["opening"])
    if game not in pool.GROUPS["learn"] or game % 7 == 0 or focus not in (0, 5):
        raise ValueError("Training only")
    n = len(f["commands"])
    ticks = f["ticks"]
    ends = np.cumsum([protocol.timing(j) for j in range(n)])
    if not n or ends[-1] != len(ticks) or len(f["f"]) != n + 1:
        raise ValueError("Unmatched practice clock")
    frames = [
        SimpleNamespace(f=x, b=y, spin=z) for x, y, z in zip(f["f"], f["b"], f["spin"], strict=True)
    ]
    meta = SimpleNamespace(roles=f["roles"], id=f"1v1-G{game:03d}-{tick}", focus=focus, name="practice")
    return SimpleNamespace(
        frames=frames, raw=np.split(ticks, ends[:-1]), commands=f["commands"], op=meta
    )


def panel(f, k, j, out, contact):
    stage = decode(f)
    _, step, stats = rally.measure(stage)
    if not np.array_equal(stats, f["results"]):
        raise ValueError("Different training outcomes")
    seed = int(f["route"][5])
    observations = {key: f[key] for key in ("read_0", "read_1")}
    if not 0 <= contact < step[-1]:
        raise ValueError("Invalid frame")
    row = practicefilm.cache(out, stage, k, seed, 0, j, observations=observations, duration=3)
    payload = (out / (k + ".txt")).read_text("ascii")
    decisions = [step[f[f"decision_{seat}"]].tolist() for seat in (0, 1)]
    meta = row["meta"]
    side = meta["carrier"] // 5
    shared = int(f["route"][4]) >= 2
    before = [t for t in decisions[1 - side] if t <= contact]
    at = before[-1] if before else max(contact - 10, 0)
    item = dict(
        key=k,
        title=meta["opening"][4:],
        kind="practice",
        carrier=side,
        data=[film.summarize(row)],
        hit=contact,
        decision=at,
        draws=decisions,
        shared=shared,
    )
    return payload, item


def build(a):
    choices = json.loads(a.examples.read_bytes())
    if not choices:
        raise ValueError("Pick a play")
    panels, cues, videos = [], [], []
    with TemporaryDirectory(dir=a.dest.parent) as temp:
        for j, clip in enumerate(choices):
            update, pos = clip["update"], clip["index"]
            if not (a.root / f"policy-{update:04d}.npz").exists():
                raise ValueError("Training update is incomplete")
            sources = list(a.root.glob(f"worker-*/samples/{update - 1:04d}-{pos:04d}.npz"))
            if len(sources) != 1:
                raise ValueError("Expected one copy")
            key = f"{update:04d}-{pos:04d}"
            dest = Path(temp) / key
            with np.load(sources[0], allow_pickle=False) as f:
                video, item = panel(dict(f), key, j, dest, int(clip["hit"]))
            if not item["shared"]:
                raise ValueError("Only use shared training plays")
            item["title"] = f"Update {update} · shift {pos + 1}"
            panels.append(item)
            cues.append(
                dict(
                    key=key,
                    title=clip["title"],
                    note=clip["note"],
                    role="defending",
                    series=0,
                    jump=max(0, item["hit"] - 48) / 100,
                )
            )
            videos.append(video)
    data = dict(
        headline=a.title,
        title="Two views of the same practice shift. Follow the check, then see who controls the puck.",
        description="Recorded Puck + CTU training. Both players sampled choices from the same neural policy. Left starts defending and right starts on the attack. The three percentages are each player's estimate before the decision. The bars below the rink show measured possession. Goalie inputs are held. These selected plays are not a match evaluation.",
        panels=panels,
        highlights=cues,
        names=["Carrier|Defender"],
        pairs=[[0, 0, "Both players"]],
        view="hands",
        dual=True,
        net=film.g.NET,
        half=film.tracking.HALF,
        height=film.tracking.HEIGHT,
    )

    def asset(k):
        return (film.HERE / k).read_text(encoding="utf8")

    js = "\n".join(asset(k) for k in ("sparfilm.js", "film.js", "clocks.js"))
    template = asset("film.html").replace("/* PLAYER */", js).replace("__PAYLOAD__", film.names(data))
    first, last = template.split("<!-- SHIFTS -->")
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(first)
        for j, video in enumerate(videos):
            f.write(f'<script type="application/octet-stream" id="track-{j}-0">{video}</script>\n')
        f.write(last)
    print(a.dest.name, len(videos), a.dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "examples", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--title", default="Take it back")
    build(p.parse_args())
