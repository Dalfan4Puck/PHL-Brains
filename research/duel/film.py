"""Build a self-contained local two-player film room. No images, internet or game files required.
Only numeric simulated match tapes are read. Every scheduled shift remains selectable.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from phl_brains.ctu import finish, geometry as g, score, tracking
from phl_brains.ctu.protocol import timing
from . import compare, review

HERE = Path(__file__).parent
SLOTS = [0, 4, 5, 9]


def delta(values):
    x = np.rint(values * 1000).astype(np.int32)
    x[1:] = np.diff(x, axis=0)
    return x.tolist()


def names(s):
    return json.dumps(s, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def card(folder, entry):
    with np.load(folder / "tape.npz", allow_pickle=False) as z:
        b, f, t, u = [z[k] for k in ("b", "f", "ticks", "commands")]
    ticks = len(t)
    if ticks != entry["ticks"] or ticks > 100 * entry["meta"]["seconds"] or len(b) != len(u) + 1:
        raise ValueError("Check film clock")
    frames = [SimpleNamespace(b=x, f=y) for x, y in zip(b, f, strict=True)]
    poses, h = score.samples(frames, t)
    owner = score.custody(t[:, 4:10], poses, h)
    body = poses[:, SLOTS]
    root = body[..., 22:25] + g.rot(body[..., 25:29], [0, 0, -1.18])
    root[:, [1, 3]] = body[:, [1, 3], 22:25]
    shaft = g.rot(body[..., 25:29], [0, 0, 0.28])
    people = np.concatenate(
        [body[..., 4:7], g.body_axes(body)[1], root, g.blade(body)[0], shaft], axis=-1
    )
    speed = g.length(g.flat(body[:, [0, 2], 11:14]))
    coords = np.column_stack([t[:, 4:10], speed, people.reshape(ticks, -1)])
    pulse = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    hands = 1 + (h[:, :, 4] > 0).astype(int) + 2 * (h[:, :, 5] > 0).astype(int)
    rows = {}
    with np.load(folder / "views.npz", allow_pickle=False) as views:
        for s in (0, 1):
            slot = s * 5
            key = f"read_{s}"
            read = None
            if key in views:
                v = views[key]
                if len(v) != len(u):
                    raise ValueError("Unaligned decisions")
                # Chase adds three readouts, poise seven and sweep five.
                if v.shape[1] not in (
                    20,
                    22,
                    23,
                    28,
                    30,
                    35,
                    39,
                    45,
                    49,
                    53,
                    57,
                    61,
                    65,
                    69,
                    73,
                    77,
                    81,
                    85,
                    89,
                    93,
                    97,
                    101,
                    105,
                    109,
                    114,
                    118,
                ):
                    raise ValueError("Unknown log width")
                info = v[:, [0, 1, 2, 4, 12, 14, 15, 16, 18]]
                if v.shape[1] == 22:
                    info = np.column_stack([info, np.zeros((len(v), 3)), v[:, 21]])
                elif v.shape[1] >= 23:
                    reach = (
                        v[:, 34]
                        if v.shape[1] >= 35
                        else v[:, -1]
                        if v.shape[1] == 28
                        else np.zeros(len(v), "f")
                    )
                    info = np.column_stack([info, v[:, 22], reach])
                    if v.shape[1] >= 39:
                        info = np.column_stack([info, v[:, 38] * (1 - 2 * v[:, 35])])
                    if v.shape[1] >= 45:
                        sign = np.where(v[:, 41] == 1, 1, -1)
                        info = np.column_stack([info, v[:, 40], v[:, 44] * sign])
                if v.shape[1] in (114, 118):
                    info = np.column_stack([info, v[:, 45:109], v[:, 110:]])
                elif v.shape[1] >= 49:
                    info = np.column_stack([info, v[:, 45:]])
                read = np.rint(100 * info).astype(int).tolist()
            role = "carrier" if slot == entry["meta"]["carrier"] else "defender"
            a = entry["events"][role]
            total = entry[role]
            if total["control"] != int((owner == slot).sum()):
                raise ValueError("Control labels changed")
            actions = u[:, slot, :8].copy()
            actions[:, 6:8] *= 100
            hits = np.where(pulse[:, slot], hands[:, slot], 0)
            both = hits.astype(bool).astype(int) + 2 * pulse[:, 5 - slot]
            rows[s] = dict(
                read=read,
                cmd=np.rint(actions).astype(int).tolist(),
                spans=a["spans"],
                hits=hits.tolist(),
                contacts=both.tolist(),
                hold=(owner == slot).astype(int).tolist(),
                opp=(owner == 5 - slot).astype(int).tolist(),
                control=total["control"],
                moves=total["moves"],
                pokes=total["disruptions"],
                sustained=total["pushing"],
            )
    lens = [timing(i) for i in range(len(u))]
    if sum(lens) != ticks:
        raise ValueError("Unaligned substeps")
    shots = list(finish.attempts(t, poses, h))
    return dict(track=delta(coords), rows=rows, lengths=lens, goal=int(f[-1, 11]), shots=shots)


def stats(r, role):
    row = r[role]
    meta = r["events"][role]
    a = {
        key: row[key]
        for key in (
            "hold",
            "durable",
            "direct",
            "strip",
            "urgent",
            "escape",
            "moves",
            "skating",
            "control",
            "danger",
            "under",
            "shots",
            "gf",
            "ga",
            "stalls",
            "pressureMoves",
            "pushing",
            "targets",
            "wall",
            "back",
        )
    }
    a.update(
        origin=meta["origin"],
        priorLoss=meta["priorLoss"],
        first=meta["first"],
        long=meta["long"],
        breaks=meta["hits"],
        escapes=meta["escape"],
        spans=meta["spans"],
    )
    return a


def summarize(t):
    return dict(attacking=stats(t, "carrier"), defending=stats(t, "defender"))


def cache(source, output, partial=False):
    manifest = {}
    output.mkdir(exist_ok=True, parents=True)
    book = review.report(source)["byStart"]
    if not partial:
        compare.pairs(book, book, True)
    for name, v in book.items():
        payload = card(source / name, v)
        manifest[name] = dict(meta=v["meta"], initial=v["initial"], summary=summarize(v))
        compressed = gzip.compress(names(payload).encode(), compresslevel=3, mtime=0)
        with (output / (name + ".txt")).open("xb") as f:
            f.write(base64.b64encode(compressed))
    with (output / "list.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f)
    print("Prepared", len(book), "shifts")


def assemble(a):
    packs = [json.loads((p / "list.json").read_text()) for p in a.sets]
    if not 2 <= len(packs) <= 6 or len(a.labels) != len(packs):
        raise ValueError("Specify a label for each series")
    keys, _ = compare.pairs(packs[0], packs[1], not a.partial)
    for b in packs[2:]:
        compare.pairs(packs[0], b, not a.partial)
    selections = getattr(a, "clips", [])
    if a.highlights:
        selections = json.loads(a.highlights.read_text(encoding="utf8"))
    if (a.highlights and not selections) or any(s["key"] not in keys for s in selections):
        raise ValueError("Unknown play")
    if a.reel:
        if not selections:
            raise ValueError("Provide the highlights first")
        keys = list(dict.fromkeys(v["key"] for v in selections))
    pairs = []
    for first, last, title in getattr(a, "pair", None) or []:
        left, right = int(first), int(last)
        if left == right or not all(0 <= k < len(packs) for k in (left, right)):
            raise ValueError("Invalid comparison")
        pairs.append([left, right, title])
    if pairs and any(not 0 <= int(h["series"]) < len(pairs) for h in selections):
        raise ValueError("Unknown highlight comparison")
    if not pairs and len(packs) > 4:
        raise ValueError("Give pairs for extended studies")
    panels = []
    for k in keys:
        m = packs[0][k]["meta"]
        if m["seconds"] not in (3, 6, 9, 12, 24):
            raise ValueError("Expected a recorded shift of 3, 6, 9, 12 or 24 seconds")
        panels.append(
            dict(
                key=k,
                title=m["opening"][4:],
                kind=m["kind"],
                carrier=m["carrier"] // 5,
                data=[v[k]["summary"] for v in packs],
            )
        )
    if getattr(a, "recoveries", None):
        for panel in panels:
            panel["recoveries"] = a.recoveries[panel["key"]]
    obj = dict(
        headline=a.title,
        title=a.intro,
        view=getattr(a, "view", "hands"),
        description=a.note,
        net=g.NET,
        half=tracking.HALF,
        height=tracking.HEIGHT,
        panels=panels,
        names=a.labels,
        pairs=pairs,
        highlights=selections,
    )
    template = (HERE / "film.html").read_text(encoding="utf8")
    js = (HERE / "film.js").read_text(encoding="utf8")
    js += "\n" + (HERE / "clocks.js").read_text(encoding="utf8")
    if getattr(a, "cross", None):
        obj["cross"] = a.cross
        js += "\n" + (HERE / "crossfilm.js").read_text(encoding="utf8")
        style = (HERE / "crossfilm.css").read_text(encoding="utf8")
        template = template.replace("</style>", style + "\n</style>")
    template = template.replace("/* PLAYER */", js).replace("__PAYLOAD__", names(obj))
    first, last = template.split("<!-- SHIFTS -->")
    with a.dest.open("x", encoding="utf8", newline="\n") as f:
        f.write(first)
        for i, k in enumerate(keys):
            for j, p in enumerate(a.sets):
                s = (p / (k + ".txt")).read_text("ascii")
                base64.b64decode(s, validate=True)
                f.write(f'<script type="application/octet-stream" id="track-{i}-{j}">{s}</script>\n')
        f.write(last)
    print(a.dest.name, len(keys), len(a.sets), a.dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    task = p.add_subparsers(dest="verb", required=True)
    c = task.add_parser("cache")
    c.add_argument("matches", type=Path)
    c.add_argument("folder", type=Path)
    c.add_argument("--partial", action="store_true")
    q = task.add_parser("build")
    q.add_argument("dest", type=Path)
    q.add_argument("sets", nargs="+", type=Path)
    q.add_argument("--pair", nargs=3, action="append", metavar=("LEFT", "RIGHT", "LABEL"))
    q.add_argument("--labels", nargs="+", required=True)
    q.add_argument("--partial", action="store_true")
    q.add_argument("--view", choices=("hands", "eyes", "ice", "height"), default="hands")
    q.add_argument("--highlights", type=Path)
    q.add_argument("--reel", action="store_true")
    q.add_argument("--title", default="Who wins the puck?")
    q.add_argument(
        "--intro", default="Follow the teal blade. Compare the same rush with different decisions."
    )
    q.add_argument(
        "--note",
        default="Inferred possession is read before the action. Bars show measured control after the action. This local viewer contains recorded Puck + CTU practice, with both goalies active.",
    )
    a = p.parse_args()
    if a.verb == "cache":
        cache(a.matches, a.folder, a.partial)
    else:
        assemble(a)
