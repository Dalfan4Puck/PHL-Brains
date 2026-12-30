"""Turn one complete local native shift into a standalone dual-camera review."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
from phl_brains.ctu import score, geometry, tracking
from phl_brains.ctu.protocol import timing

HERE = Path(__file__).parent


def quantize(a):
    if not np.isfinite(a).all():
        raise ValueError("invalid snapshot")
    return np.rint(a * 1000).astype("i4").tolist()


def pack(name, tag, start, hz, k, at, slot, roles, poses, puck, event, owner, pace, why, control=None):
    # Separate actor list, never arbitrary text or IDs from a recording.
    ids = [int(slot)] + [j for j in range(10) if j != slot and roles[j]]
    timeline = np.column_stack([puck[:, :6], pace, poses[:, ids].reshape(len(puck), -1)])
    return dict(
        name=name,
        sub=tag,
        source=start,
        rate=hz,
        frame=int(k),
        offset=int(at),
        slots=ids,
        role=[int(roles[i]) for i in ids],
        track=quantize(timeline),
        hits=np.asarray(event, int).tolist(),
        hold=np.asarray(owner == slot, int).tolist(),
        goal=int(why),
        ctrl=None if control is None else np.rint(control).astype(int).tolist(),
    )


def native(folder, slot, frame, name, tag, before=1.0, after=1.8):
    folder = Path(folder)
    scorecard = json.loads((folder / "score.json").read_bytes())
    if not scorecard["roles"][slot]:
        raise ValueError("no skater")
    with np.load(folder / "tape.npz", allow_pickle=False) as z:
        b, f, t, c = (z[k] for k in ("b", "f", "ticks", "commands"))
    if not 0 <= frame < len(t):
        raise ValueError("frame")
    states = [SimpleNamespace(b=x, f=y) for x, y in zip(b, f, strict=True)]
    full, h = score.samples(states, t)
    contact = (h[:, slot, 0] > 0.5) & (h[:, slot, 1] > 0.001)
    face = 1 + (h[:, slot, 4] > 0).astype(int) + 2 * (h[:, slot, 5] > 0).astype(int)
    events = np.where(contact, face, 0)
    held = score.custody(t[:, 4:10], full, h)
    a = max(0, frame - round(before * 100))
    win = slice(a, frame + round(after * 100) + 1)
    body = full[win]
    puck = t[win, 4:10]
    root = body[..., 22:25] + geometry.rot(body[..., 25:29], [0, 0, -1.18])
    root[:, [4, 9]] = body[:, [4, 9], 22:25]
    blade = geometry.blade(body)[0]
    front = geometry.body_axes(body)[1]
    tip = geometry.rot(body[..., 25:29], [0, 0, 0.28])
    poses = np.concatenate([body[..., 4:7], front, root, blade, tip], axis=-1)
    pace = geometry.length(body[:, slot][:, [11, 13]])
    cmd = np.repeat(c[:, slot, :6], [timing(i) for i in range(len(c))], axis=0)
    return pack(
        name,
        tag,
        scorecard["start"],
        100,
        frame,
        frame - a,
        slot,
        scorecard["roles"],
        poses,
        puck,
        events[win],
        held[win],
        pace,
        scorecard["goal"],
        cmd[win],
    )


def page(dest, sections, headline, deck, desc):
    obj = dict(
        headline=headline,
        title=deck,
        description=desc,
        net=geometry.NET,
        half=tracking.HALF,
        height=tracking.HEIGHT,
        panels=sections,
    )
    payload = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "watch.html").read_text(encoding="utf-8")
    path = Path(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("__PAYLOAD__", payload))
    print(path.name, path.stat().st_size)


def review(folder, output):
    scorecard = json.loads((folder / "score.json").read_bytes())
    items = []
    solo = not scorecard["roles"][5]
    for i, name in [(0, "Red")] if solo else [(1, "Blue"), (0, "Red")]:
        row = scorecard["teams"][i]
        subject = "Carrier" if i * 5 in scorecard["controlled"] else "House"
        label = f"{name} · {subject}"
        clip = native(folder, i * 5, 0, label, f"{row['controlTicks'] / 100:.2f} s possession", 0, 30)
        clip["source"] = name
        count = int(scorecard["physics"]["ticks"])
        if len(clip["track"]) != count or clip["offset"]:
            raise ValueError("Only full, uncut shifts")
        shots = [e for e in scorecard["events"] if e["event"] == "shot" and e["actor"] == i * 5]
        note = [
            f"{name} had {row['shots']} shot"
            + ("" if row["shots"] == 1 else "s")
            + f", {row['targets']} on target and {row['gf']} goal"
            + ("." if row["gf"] == 1 else "s.")
        ]
        note += [f"{e['speed']:.1f} m/s from {e['depth']:.1f} m at {e['tick'] / 100:.2f} s." for e in shots]
        items.append(
            dict(title=label, shots=[e["tick"] / 100 for e in shots], note=" ".join(note), clips=[clip])
        )
    summary = (
        f"1v0 with goalie · {count / 100:.2f} seconds"
        if solo
        else f"1v1 with goalies · {count / 100:.2f} seconds · Blue {scorecard['teams'][1]['gf']} – Red {scorecard['teams'][0]['gf']}"
    )
    page(
        output,
        items,
        "One full shift, two views",
        summary,
        "Local CTU recording at 100 Hz with reconstructed cameras. The left follows the puck and the right follows the selected skater. Switch between first person and a closer look at the hands. Both views use the same game clock. Blade contact and possession come from the game tape.",
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shift", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    review(args.shift, args.out)


if __name__ == "__main__":
    main()
