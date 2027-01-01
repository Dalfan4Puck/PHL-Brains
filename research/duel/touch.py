"""Show measured puck and blade positions across matched 0.4 s interventions."""

import argparse
from pathlib import Path
import numpy as np
from phl_brains.ctu import geometry as g
from . import deflect, film, trajectory


def select(q, y):
    # These are curated, deliberately contrasting lessons on the training side.
    if np.any(q["route"][:, 0] % 7 == 0):
        raise ValueError("Training examples only")
    vals = {k: y[..., i] for i, k in enumerate(deflect.FIELDS[:18])}
    full = (vals["last"] == 40).all(1) & (vals["ended"] == 0).all(1)
    prior = vals["lateTheirs"]
    keep = vals["lateOwn"]
    own = vals["own"]
    total = own - vals["theirs"]
    gain = total - total[:, 0:1]
    took = (vals["exact"] > 0) & (keep >= 0.8) & (own >= 0.38)
    safe = (vals["clear"] > 0) & (keep < 0.01) & (prior < 0.01)
    pressure = trajectory.behind(q["raw"])
    checking = q["who"] == 2
    away = prior[:, 0] >= 0.6
    a = deflect.points(y)
    separation = g.length(a[:, 0:1, 3, [0, 2]] - a[:, :, 3, [0, 2]])
    close = g.length(a[:, :, -1, :3] - a[:, :, -1, 6:9]) < 0.40
    # Hold the plot scale useful for the positions being shown.
    ordinary = full & (g.length(a[:, 0, -1, :3] - a[:, -1, -1, :3]) < 0.06)
    original = np.abs(total[:, 0] - total[:, -1]) < 0.06
    good = ordinary & original
    options = [
        ("Steal and hold", checking & away & good, took & close, gain),
        ("Clear from behind", checking & pressure & away & good, safe, gain),
        ("Keep it away", ~checking & away & good, (keep >= 0.8) & close, gain),
        ("Lose a good catch", checking & good & took[:, 0], prior >= 0.6, -gain),
        ("Lose the carry", ~checking & good & (keep[:, 0] > 0.8), prior >= 0.6, -gain),
        ("A longer deflection", checking & good, vals["ownHit"] > 0, separation),
    ]
    used = set()
    for name, positions, mask, merit in options:
        mask = mask.copy() & positions[:, None]
        mask[:, [0, -1]] = False
        if used:
            mask[list(used)] = False
        choices = np.flatnonzero(mask.any(1))
        if not len(choices):
            continue
        # Use the first eligible example in each category. Show the
        # highest-margin admissible alternative and let the reader try all.
        i = int(choices[0])
        k = int(np.where(mask[i], merit[i], -np.inf).argmax())
        used.add(i)
        yield name, i, k


def example(q, y, rig, i, k, name):
    z = deflect.points(y[i])
    seat = int(q["seat"][i])
    a = rig[q["indices"][i]]
    sign = 1 - 2 * seat
    start = q["disk"][i, 4:7]

    def dots(slot, col):
        zero = g.blade(a[slot])[0] if slot is not None else start
        trace = np.concatenate([np.broadcast_to(zero, (len(z), 1, 3)), z[..., col : col + 3]], 1)
        return np.rint((trace - start)[..., [0, 2]] * sign * 1000).astype(int).tolist()

    if not (y[i, :, deflect.FIELDS.index("last")] == 40).all():
        raise ValueError("Short shift")
    stats = np.column_stack(
        [
            y[i, :, deflect.FIELDS.index(j)]
            for j in ("own", "theirs", "exact", "clear", "lateOwn", "lateTheirs")
        ]
    )
    stats = np.rint(stats * np.array([40, 40, 1, 1, 10, 10])).astype(int)
    keys = deflect.commands(q, i)
    applied = np.rint((keys[:, :3] - q["prior"][i]) * 100).astype(int).tolist()
    return dict(
        name=name,
        key=int(q["indices"][i]),
        game=int(q["route"][i, 0]),
        hand=int(q["raw"][i, 10]),
        checking=bool(q["who"][i] == 2),
        pick=k,
        timeline=[dots(None, 0), dots(5 * seat, 6), dots(5 - 5 * seat, 9)],
        gap=np.rint(g.length(z[:, :, 6:9] - z[:, :, :3]) * 100).astype(int).tolist(),
        stats=stats.tolist(),
        wrist=applied + [applied[0]],
    )


def build(source, folder, dest):
    q, y, _ = trajectory.gather(source, folder, True)
    with np.load(source, allow_pickle=False) as f:
        rig = f["rig"]
    data = [example(q, y, rig, i, k, title) for title, i, k in select(q, y)]
    if len(data) < 2:
        raise ValueError("Need at least two contrasting examples")
    here = Path(__file__).parent
    template = (here / "touch.html").read_text("utf-8")
    html = template.replace("/* script */", (here / "touch.js").read_text("utf-8"))
    html = html.replace("/* payload */", film.names(data))
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(html)
    for row in data:
        j = row["pick"]
        print(row["name"], row["key"], j, row["stats"][0], row["stats"][j])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder", "dest"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
