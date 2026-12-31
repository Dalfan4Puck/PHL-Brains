"""Compare both independent players' beliefs on the same ice. No web or game installation to watch."""

from pathlib import Path
import argparse
import base64
import gzip
import json
import numpy as np
import torch
from . import compete, film, forecast, lead, mind, run

# Buttons use physics ticks as bookmarks. Readings are computed on every
# decision before we join them to the highlighted moments for display.
EXAMPLES = [
    (
        "0036-red",
        310,
        "Split hold",
        "Blue catches the rush and gets two stretches of control. Red never regains it. At the read, compare the chance of denying Red with the chance of Blue controlling for half a second.",
    ),
    (
        "0085-red",
        252,
        "They both call it theirs",
        "Red returns at 2.67 s. Pause on the read at 2.63 s. Both players believe they have control. Check how the relative reach changes just before the return.",
    ),
    (
        "0045-red",
        711,
        "A deceptive takeaway",
        "Blue wins a strict half-second hold. Red gets it back at 7.67 s. The two estimates of control can be wrong, even as the forecast detects the threat.",
    ),
]


@torch.inference_mode()
def evaluate(folder, weights):
    with np.load(folder / "views.npz", allow_pickle=False) as f:
        x = f["obs"].transpose(1, 0, 2)
        r = np.stack([f["read_" + str(i)][:, :3] for i in (0, 1)])
    if r.shape != (*x.shape[:2], 3) or not np.isfinite(r).all():
        raise ValueError("Missing readout")
    bits = compete.features(*[mind.past(v, n) for v in (x, r) for n in (0, 1, 3)])
    p = forecast.predict(torch.from_numpy(bits), weights).numpy()
    reach = lead.gap(x)
    change = reach - mind.past(reach, 3)
    values = np.stack([r[..., 1], p[..., 0], p[..., 4], reach, change], -1)
    if not np.isfinite(values).all():
        raise ValueError("Invalid projection")
    return np.rint(values * np.array([1000, 1000, 1000, 100, 100])).astype(int)


def build(a):
    with np.load(a.model, allow_pickle=False) as f:
        weights = forecast.read(f, "lead")
    entries = json.loads((a.cache / "list.json").read_text())
    clips = []
    sections = []
    cues = []
    for key, hit, title, note in EXAMPLES:
        item = entries[key]
        meta = item["meta"]
        root = a.raw / key
        if json.loads((root / "duel.json").read_bytes()) != meta:
            raise ValueError("Different matchup")
        readings = evaluate(root, weights)
        src = (a.cache / (key + ".txt")).read_text("ascii")
        video = json.loads(gzip.decompress(base64.b64decode(src, validate=True)))
        for k, z in enumerate(readings):
            recorded = np.array(video["rows"][str(k)]["read"])
            if len(z) != len(video["lengths"]) or np.max(abs(recorded[:, 1] - z[:, 0] / 10)) > 0.56:
                raise ValueError("Recording disagrees with the view")
        clock = lead.timebase(readings.shape[1])
        first = int(np.searchsorted(clock, hit, side="right"))
        at = int(clock[first + 3])
        if not any(z["tick"] == hit for z in item["summary"]["defending"]["breaks"]):
            raise ValueError("Missing hit")
        sections.append(
            dict(
                key=key,
                title=meta["opening"][4:],
                kind=meta["kind"],
                carrier=meta["carrier"] // 5,
                data=[item["summary"]],
                forecast=readings.tolist(),
                hit=hit,
                decision=at,
            )
        )
        cues.append(
            dict(
                key=key, title=title, note=note, jump=max(0, hit - 46) / 100, series=0, role="defending"
            )
        )
        clips.append(src)
    data = dict(
        headline="Who gets the next touch?",
        title="One play, both views. Freeze the read to see what each skater could tell before the puck came back.",
        description="Blue defends the opening rush. Red starts on the puck. The probability of control comes from the player. The other two forecasts were added after the game using only that skater’s observations. They did not steer these skaters.",
        view="hands",
        panels=sections,
        net=film.g.NET,
        half=film.tracking.HALF,
        height=film.tracking.HEIGHT,
        names=["Carrier|Defender"],
        pairs=[[0, 0, "Both sides"]],
        highlights=cues,
        dual=True,
        model=run.digest(a.model),
    )

    def file(name):
        return (film.HERE / name).read_text(encoding="utf8")

    template = file("film.html")
    js = "\n".join(file(src) for src in ("voices.js", "film.js", "clocks.js"))
    template = template.replace("/* PLAYER */", js).replace("__PAYLOAD__", film.names(data))
    first, last = template.split("<!-- SHIFTS -->")
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(first)
        for i, c in enumerate(clips):
            f.write(f'<script type="application/octet-stream" id="track-{i}-0">{c}</script>\n')
        f.write(last)
    print(a.dest.name, len(clips), a.dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "cache", "model", "dest"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    build(p.parse_args())
