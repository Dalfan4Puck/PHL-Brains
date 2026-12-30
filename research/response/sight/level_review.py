"""Build the offline Calibrated Ghosts comparison with the published LEVEL tapes."""

from io import BytesIO
import json
from pathlib import Path

import numpy as np

from phl_brains.ctu import geometry, tracking
from .first_touch import DIGESTS, archive, contacts, first_guest


def retouch(hit, who, slot, start, touch):
    """Locate the first repeat under the two-interval rule in first_touch."""
    if start < 0 or not contacts(hit, who, start, slot, quiet_frames=2)[2]:
        return -1, 0
    idx = np.flatnonzero(hit[touch : touch + 16, slot] > 0.003)
    gaps = np.diff(idx) - 1
    k = np.flatnonzero(gaps >= 2)[0]
    return int(touch + idx[k + 1]), int(gaps[k])


def pose(body, hand):
    # Only the blade centre is recorded. Approximate the shaft and the tip
    # for drawing. All touch times come from the original impulse table.
    front = body[..., 4:6]
    position = np.zeros_like(body[..., :3])
    position[..., [0, 2]] = body[..., :2]
    right = front[..., [1, 0]] * [1.0, -1.0]
    shaft = position.copy()
    shaft[..., 1] = 1.18
    shaft[..., [0, 2]] += 0.27 * front - 0.30 * hand[None, :, None] * right
    blade = body[..., 7:10]
    tip = blade - shaft
    tip = tip / np.maximum(geometry.length(tip)[..., None], 0.02) * 0.28
    return np.concatenate([position, front, shaft, blade, tip], -1)


def clip(q, tape, number, slot, start):
    side = q["ours"]
    our, opp = q["teams"][side], q["teams"][1 - side]
    body, puck = tape["body"], tape["puck"]
    roles = tape["roles"]
    ids = [slot] + [i for i in range(10) if i != slot and roles[i]]
    if not roles[slot] or len(body) != len(puck) or len(puck) != q["frames"] + 1:
        raise ValueError("Missing slot or mismatched time bases")
    poses = pose(body, tape["hand"])[:, ids]
    speed = geometry.length(body[:, slot, 2:4])
    raw = np.column_stack([puck[:, :6], speed, poses.reshape(len(puck), -1)])
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite trajectory")
    who, hit = tape["who"], tape["hit"]
    active = who > 0
    seat = np.where(active.any(1), active.argmax(1), -1)
    # Time labels refer to the start of the interval containing the impulse.
    # The pulse on the puck uses the measured pose at the end of that interval.
    hits = hit[:, slot] > 0.003
    idx = np.flatnonzero(active[:, slot] & hits)
    touch = int(idx[0]) if len(idx) else -1
    again, quiet = retouch(hit, who, slot, start, touch)
    guest = "Neural" if number == 2 else "Link"
    return dict(
        name=f"LEVEL {number} · {guest} pickup",
        sub=f"{our['controlTicks'] / 100:.2f} s control   ·   {our['targets']} on net   ·   {our['gf']}–{opp['gf']} final",
        source=q["start"],
        rate=30,
        frame=0,
        offset=0,
        slots=ids,
        role=roles[ids].astype(int).tolist(),
        track=np.rint(raw * 1000).astype("i4").tolist(),
        hits=np.r_[False, hits].astype(int).tolist(),
        hold=[0] * len(puck),
        goal=int(q["goal"]),
        ctrl=None,
        active=np.r_[seat, -1].astype(int).tolist(),
        touch=touch,
        again=again,
        quiet=quiet,
        outcome=["No goal", "Red goal", "Blue goal"][q["goal"]],
        guest=guest,
    )


def margin(q):
    s = q["ours"]
    return q["teams"][s]["controlTicks"] - q["teams"][1 - s]["controlTicks"]


def section(key, before, after):
    opening, side = key
    (qa, x), (qb, y) = before[key], after[key]
    with np.load(BytesIO(x), allow_pickle=False) as a, np.load(BytesIO(y), allow_pickle=False) as b:
        first = first_guest(a["who"], side, qa["guest"])
        if first != first_guest(b["who"], side, qb["guest"]):
            raise ValueError("Unmatched first assignment")
        for name in ("hand", "roles"):
            if not np.array_equal(a[name], b[name]):
                raise ValueError("Unmatched lineup")
        for name in ("puck", "body", "flag", "aim"):
            if not np.array_equal(a[name][0], b[name][0]):
                raise ValueError("Unmatched opening")
        n = min(len(a["who"]), len(b["who"]))
        changed = np.flatnonzero((a["commands"][:n] != b["commands"][:n]).any((1, 2)))
        time = int(changed[0]) if len(changed) else -1
        if time < 0 and (
            first or a.files != b.files or any(not np.array_equal(a[k], b[k]) for k in a.files)
        ):
            raise ValueError("The no-guest example must be identical")
        start, slot = first or (-1, side * 5)
        clips = [clip(q, z, j, slot, start) for j, (q, z) in enumerate(((qa, a), (qb, b)), 2)]
    delta = (margin(qb) - margin(qa)) / 100
    color = ["Red", "Blue"][side]
    lab = f"{color}  ·  {opening}   /   {delta:+.2f} s"
    note = f"{color} uses the guest for loose pucks. The other side plays the house system. The control margin changed by {delta:+.2f} s. "
    if time < 0:
        lab = "The goal with no guest input   /   3v1"
        note = "The 32 decisions and all 11 stored arrays match. Red scored before the experimental skater took a single turn. Both counters include that goal."
    elif opening == "5v5-G078-510" and side == 0:
        note += "Link’s last decision was at 15.63 s. Red scored at 26.57 s with the house skaters on the ice. The earlier recovery may have helped."
    else:
        note += f"First different command at {time / 30:.2f} s. The close cameras follow the first guest seat in the Link run."
    return dict(
        title=lab,
        note=note,
        clips=clips,
        change=time,
        side=color,
        opening=opening,
        margin=round(delta, 2),
    )


def build(folder):
    before, after = [archive(folder / f"level-{j}.zip", digest) for j, digest in enumerate(DIGESTS, 2)]
    common = before.keys() & after.keys()
    both = sorted(k for k, s in common if s == 0 and (k, 1) in common)
    five = [k for k in both if k.startswith("5v5-")]
    first = "5v5-G078-510"
    keys = [(k, s) for k in [first, *[x for x in five if x != first]] for s in (0, 1)]
    panels = [section(k, before, after) for k in [*keys, ("3v1-G092-24501", 0)]]
    if (
        len(both) != 82
        or len(panels) != 19
        or sum(c["again"] >= 0 for p in panels[:18] for c in p["clips"]) != 4
    ):
        raise ValueError("The published start list or follow-ups have changed")
    return dict(
        headline="Which decisions changed the game?",
        title="Calibrated Ghosts recount   /   Nine 5v5 openings, both colours   /   Original 30 Hz recordings",
        description="Recorded PHL-Brains development shifts with reconstructed cameras and approximate stick shafts. The amber ring marks the active guest. The close cameras follow one seat. The extra 3v1 shift is outside the nine 5v5 openings.",
        net=geometry.NET,
        half=tracking.HALF,
        height=tracking.HEIGHT,
        panels=panels,
    )


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    doc = Path(__file__).with_suffix(".html.in").read_text(encoding="utf8")
    payload = json.dumps(
        build(args.directory), ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(doc.replace("__PAYLOAD__", payload.replace("<", "\\u003c")))
    print(f"Wrote {args.output} with 19 paired replays.")


if __name__ == "__main__":
    main()
