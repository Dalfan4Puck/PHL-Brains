"""Watch all nine responses to a single challenge, including deliberate mistakes."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from phl_brains.ctu import geometry, tracking
from . import contestice as ice, duelnet, film, matchups, pool, replyclock

N = ice.N
ORDER = tuple(d * N + c for c in range(N) for d in range(N))
ATTACK = ["Original", "Pull −", "Pull +"]
DEFENSE = ["Original", "Gather", "Clear"]


def useful(cells):
    """Show a defender's disruption and a carrier's answer if there is one."""
    c = np.array([v["carry"] for v in cells]).reshape(N, N)
    margin = np.array([v["margin"] for v in cells]).reshape(N, N)
    reduction = c[0, 0] - c[0, 1:]
    response = c[1:, 1:] - c[0, 1:]
    merit = np.minimum(reduction, response)
    best = np.unravel_index((merit + 0.001 * (margin[1:, 1:] - margin[0, 1:])).argmax(), merit.shape)
    return [int(best[0] + 1), int(best[1] + 1)]


def load(folder):
    with np.load(folder / "trial.npz", allow_pickle=False) as q:
        game, tick, slot, trial = map(int, q["route"])
        if game not in pool.GROUPS["learn"] or game % 7 == 0:
            raise ValueError("Only show learning games here")
        if not np.array_equal(q["roles"], [2, 1]):
            raise ValueError("These labels require a shared reading")
        data, changes = q["scores"], q["changes"]
        if not duelnet.stable(data[None], q["drift"].reshape(1))[0]:
            raise ValueError("Unstable practice repeats")
        if changes.shape != ice.ACTIONS.shape or changes[ice.ACTIONS == 0].any():
            raise ValueError("Unexpected change to reference")
        step = int(q["step"])
    if not np.isfinite(data).all() or slot not in (0, 5):
        raise ValueError("Unknown practice")
    duelnet.views(data[None])
    y = data.reshape(len(ice.OPTIONS), 2, -1)
    if not (y[:, 1, ice.COLS.index("owner")] == 1).all():
        raise ValueError("Need an existing carry")
    key = f"{trial:04d}-" + ("blue" if slot else "red")
    clock = int(replyclock.clock(step)[-1])
    return game, tick, slot, key, clock, step, y, changes


def panel(folder):
    game, tick, slot, key, t, step, rows, changes = load(folder)
    cells, summary, positions = [], [], []
    prefix, resets = set(), set()
    for j in (*ORDER, len(ORDER)):
        folder_i = folder / str(j)
        saved = json.loads((folder_i / "list.json").read_bytes())[key]
        movie = json.loads(
            gzip.decompress(base64.b64decode((folder_i / (key + ".txt")).read_bytes(), validate=True))
        )
        if sum(movie["lengths"][:step]) != t or saved["meta"]["carrier"] != slot:
            raise ValueError("Wrong seat or clock")
        indexes = [0, 1, 2] + [8 + 14 * w + k for w in range(4) for k in (0, 1, 2, 5, 6, 7, 8, 9, 10)]
        positions.append(np.cumsum(movie["track"][:t], axis=0)[:, indexes])
        resets.add(saved["initial"])
        prefix.add(
            film.names(
                [
                    [saved["meta"][name] for name in ("opening", "seed", "carrier", "index")],
                    [
                        [r["cmd"][:step], r["contacts"][:t], r["hold"][:t]]
                        for r in movie["rows"].values()
                    ],
                ]
            )
        )
        d, a = rows[j]
        col = ice.COLS.index
        length = int(a[col("clock")])
        attack = int(round(length * a[col("own")]))
        protect = int(round(length * d[col("own")]))
        hold = movie["rows"][str(slot // 5)]["hold"]
        kept = int(np.argmax(np.r_[np.asarray(hold[t : t + 100]) == 0, True]))
        if kept != a[col("current")] or len(hold) != length + t or sum(hold[t:]) != attack:
            raise ValueError("Hold duration is not supported by the film")
        if j == len(ORDER):
            continue
        summary.append(saved["summary"])
        cells.append(
            dict(
                attack=attack,
                protect=protect,
                carry=kept,
                margin=attack - protect,
                ticks=length,
                changes=changes[j, ::-1].tolist(),
                strip=bool(d[col("clean")]),
                interrupt=bool(d[col("direct")]),
                save=bool(d[col("emergency")]),
                clear=bool(d[col("lateClear")]),
                gf=int(a[col("goal")] > 0),
                ga=int(a[col("goal")] < 0),
            )
        )
    if len(prefix) != 1 or np.ptp(positions, axis=0).max() > 3:
        raise ValueError("Mismatched approach")
    return dict(
        key=key,
        title=f"G{game:03d} · Frame {tick}",
        kind="practice",
        carrier=slot // 5,
        data=summary,
        cells=cells,
        resets=len(resets),
        clock=t,
        example=useful(cells),
    )


def earlier(folder, root):
    """Attach the original table. A rerun with the same proposals can give different results."""
    with np.load(folder / "trial.npz", allow_pickle=False) as f:
        now = {k: f[k] for k in ("route", "x", "keys", "roles", "step", "scores")}
    with np.load(folder.parent / "b-00000.npz", allow_pickle=False) as f:
        if (
            len(f["attempts"]) != 1
            or not np.array_equal(f["route"][0], now["route"])
            or not np.array_equal(f["scores"][0], now["scores"])
        ):
            raise ValueError("Use an independent single-example recording")
        stamp = {k: f[k] for k in ("models", "seed", "actions", "fields", "horizon")}
    found = None
    for path in root.glob("practice-*/b-*.npz"):
        with np.load(path, allow_pickle=False) as f:
            if now["route"][-1] not in f["attempts"]:
                continue
            if (
                found is not None
                or "route" not in f
                or path.resolve() == (folder.parent / "b-00000.npz").resolve()
            ):
                raise ValueError("Ambiguous source")
            matches = np.flatnonzero((f["route"] == now["route"]).all(1))
            if len(matches) != 1 or not all(np.array_equal(f[k], v) for k, v in stamp.items()):
                raise ValueError("Same game, time and players required")
            n = int(matches[0])
            if not all(np.array_equal(f[k][n], now[k]) for k in ("step", "roles")) or not all(
                np.allclose(f[k][n], now[k], atol=0.01, rtol=0) for k in ("x", "keys")
            ):
                raise ValueError("Different decision or proposals")
            if not duelnet.stable(f["scores"][n : n + 1], f["drift"][n : n + 1])[0]:
                raise ValueError("Unstable original controls")
            duelnet.views(f["scores"][n : n + 1])
            found = f["scores"][n].reshape(len(ice.OPTIONS), 2, -1)
    if found is None or not (found[:, 1, ice.COLS.index("owner")] == 1).all():
        raise ValueError("Need an earlier matching carry")

    def item(y):
        d, a = y
        col = ice.COLS.index
        clock = int(a[col("clock")])
        net = int(round(clock * a[col("own")])) - int(round(clock * d[col("own")]))
        return dict(
            carry=int(a[col("current")]),
            margin=net,
            clear=bool(d[col("lateClear")]),
            strip=bool(d[col("clean")]),
        )

    return [item(found[i]) for i in ORDER]


def emphasize(cells, prior):
    """Pick a real clearance or a repeatable answer. All nine outcomes stay visible."""
    clear = [k for k in range(1, N) if cells[k]["clear"] and prior[k]["clear"]]
    if clear:
        d = clear[0]
        a = max(range(1, N), key=lambda i: cells[i * N + d]["margin"])
        return [a, d], "Clear from behind"
    choices = []
    for a in range(1, N):
        for d in range(1, N):
            change = [
                (g[a * N + d]["carry"] - g[d]["carry"], g[a * N + d]["margin"] - g[d]["margin"])
                for g in (cells, prior)
            ]
            delta = min(v[0] for v in change)
            gains = min(v[1] for v in change)
            choices.append((delta > 0 and gains > 0, delta, gains, a, d))
    improved, gap, _, a, d = max(choices)
    if gap > 0:
        return [a, d], "Longer hold in both" if improved else "Different finish"
    return useful(cells), "Replayed challenge"


def build(dest, sources, reference=None):
    panels = [panel(p) for p in sources]
    if reference is not None:
        for row, case in zip(panels, sources, strict=True):
            row["prior"] = earlier(case, reference)
            row["example"], heading = emphasize(row["cells"], row["prior"])
            row["title"] = heading + " · " + row["title"]
    if len({v["key"] for v in panels}) != len(panels):
        raise ValueError("Duplicate recording")
    obj = dict(
        headline="Protect the puck or win it back",
        title="Pick a check for the defender. Then try pulling the puck past that same check. Each square plays a recorded attempt on CTU practice ice.",
        description=(
            "These are selected training examples. Each option was requested for practice. "
            "Both skaters kept reacting, with normal skating and fixed goalie inputs. "
            "The pulls favour opposite sides in stick-hand coordinates. Gather attempts a controlled takeaway. Clear attempts a harder sweep. "
            "The chart starts at the decision. The film includes the approach. "
            "Practice resets differ in raw state. The lead-in matches on recorded commands, contacts and possession, with up to 3 mm tolerance on position. Puck spin can differ. "
            "A player can recover the puck later and still lose the first carry."
        ),
        net=geometry.NET,
        half=tracking.HALF,
        height=tracking.HEIGHT,
        panels=panels,
        names=[a + "|" + d for a in ATTACK for d in DEFENSE],
        pairs=[[0, 0, "Challenge"]],
        replies=ATTACK,
        defenseNames=DEFENSE,
        carryClock=True,
        highlights=[],
        view="hands",
    )
    if reference is not None:
        obj["description"] += (
            " The first run is a separate set of measurements for the same opening, choices and seed. The video is the second run. Small differences in the approach can change the finish."
        )
    matchups.emit(dest, sources, obj, ORDER)
    print(len(panels), "situations", len(panels) * N * N, "recordings", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--reference", type=Path, help="Original collection for newly filmed repeats")
    args = p.parse_args()
    build(args.dest, args.sources, args.reference)
