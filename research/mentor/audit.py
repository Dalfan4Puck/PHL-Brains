"""Build an independent recount packet. Include every scheduled seat and no local logs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

from .play import schedule, NIGHT3
from .handling import read, tally
from research.response.compare import metrics
from research.response.sight.evidence import paths, compare

FILES = ("response.json", "score.json", "tape.npz")


def describe(path):
    key, meta, m = metrics(path)
    x = json.loads((path / "response.json").read_bytes())
    if x["opening"] != key or meta[2] != (5 if x["side"] == "blue" else 0):
        raise ValueError("Bad seat")
    with np.load(path / "tape.npz", allow_pickle=False) as tape:
        motion = tally(read(tape, meta[2]))
        if m["faceChanges"] != motion.pop("original"):
            raise ValueError("Original count mismatch")
        yaw = tape["commands"][:, meta[2], 7]
        diff = np.diff(yaw)
        d = diff[diff != 0]
        reverse = d[1:] * d[:-1] < 0
        large = np.abs(d) > 20
        if x["variant"] != "link" and np.any(tape["wrists"][:, meta[2], 0]):
            raise ValueError("Unexpected extra wrist commands")
    result = {
        k: int(m[k])
        for k in (
            "controlledHitShift",
            "heldFromHitShift",
            "won2s",
            "secured2s",
            "control",
            "moving",
            "their",
            "faceChanges",
            "sweeps",
            "jumps",
            "shots",
            "targets",
            "gf",
            "ga",
        )
    }
    result.update(motion)
    result.update(
        reversals=int(reverse.sum()), largeReversals=int((reverse & large[1:] & large[:-1]).sum())
    )
    return result


def planned(root, group):
    # The public packet is sufficient to recount without replay arrays or CTU.
    manifest = root / "manifest.json"
    if group in ("fresh", "challenge", "replication", "comparison") and manifest.exists():
        from .fresh import GROUPS

        numbers, seed, mix = GROUPS[group]
        size = sum(mix.values())
        rows = json.loads(manifest.read_bytes())["schedule"][group]
        names = sorted({r["opening"] for r in rows})
        if len(rows) != 2 * size or len(names) != size:
            raise ValueError(f"Expected {size} paired starts")
        if group in ("replication", "comparison"):
            from .fresh import check_games

            check_games([(int(x[5:8]), int(x[9:])) for x in names])
        for j, name in enumerate(names):
            pair = [r for r in rows if r["opening"] == name]
            if not name.startswith(tuple(f"1v1-G{i:03d}-" for i in numbers)) or not name[9:].isdigit():
                raise ValueError("Wrong fresh games")
            if (
                len(pair) != 2
                or {r["folder"] for r in pair} != {"focus", "other"}
                or {r["slot"] for r in pair} != {0, 5}
            ):
                raise ValueError("Expected both seats")
            for r in pair:
                if r["seconds"] != 7 or r["seed"] != seed + j:
                    raise ValueError("Wrong schedule")
                yield name, r["seed"], r["folder"], r["slot"]
        return
    for p, seed, folder, slot in schedule(group):
        yield p.id, seed, folder, slot


def summary(root, variant, group):
    allrows = {}
    total = Counter()
    for opening, seed, seat, slot in planned(root, group):
        path = root / variant / group / seat / opening
        x = json.loads((path / "response.json").read_bytes())
        if (x["seed"], x["seconds"], x["opening"], x["side"]) != (
            seed,
            7,
            opening,
            "blue" if slot else "red",
        ):
            raise ValueError("Unexpected start")
        seatkey = opening + ":" + x["side"]
        allrows[seatkey] = describe(path)
        total.update(allrows[seatkey])
    return dict(total=dict(total), bySeat=allrows)


def check(root, group, players):
    result = {p: summary(root, p, group) for p in players}
    base = players[0]
    for p in players:
        totals = result[p]["total"]
        if p != base:
            pair = compare(paths([root / base / group]), paths([root / p / group]))
            if pair["divergedBeforeInput"] or pair["unchangedInputsDifferentPhysics"]:
                raise ValueError("Physics drift")
            result[p]["pair"] = pair
            table = [[0, 0], [0, 0]]
            for k, v in result[p]["bySeat"].items():
                table[result[base]["bySeat"][k]["heldFromHitShift"]][v["heldFromHitShift"]] += 1
            result[p]["firstHoldMatrix"] = table
        print(
            group,
            p,
            totals["heldFromHitShift"],
            totals["moving"],
            totals["control"] - totals["their"],
            totals["faceChanges"],
            totals["combined"],
            totals["reversals"],
            totals["shots"],
            totals["gf"],
            totals["ga"],
            result[p].get("firstHoldMatrix"),
        )
    return result


def put(z, key, raw):
    z.writestr(key, json.dumps(raw, allow_nan=False, indent=2) + "\n")


def pack(root, players, groups, info, target):
    plan = dict(info, players=players, night3=NIGHT3, schedule={})
    reports = {}
    for group in groups:
        plan["schedule"][group] = [
            dict(opening=p.id, seed=seed, folder=seat, slot=slot, seconds=7)
            for p, seed, seat, slot in schedule(group)
        ]
        reports[group] = check(root, group, players)
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        put(z, "manifest.json", plan)
        put(z, "counts.json", reports)
        for player in players:
            for group in groups:
                for o in plan["schedule"][group]:
                    sub = Path(player, group, o["folder"], o["opening"])
                    for name in FILES:
                        data = (root / sub / name).read_bytes()
                        z.writestr((sub / name).as_posix(), data)
    print(target.name, sha256(target.read_bytes()).hexdigest(), target.stat().st_size)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("--players", nargs="+", required=True)
    a.add_argument(
        "--groups",
        nargs="+",
        choices=["loose", "rush", "transfer", "fresh", "challenge", "replication", "comparison"],
        default=["loose", "rush"],
    )
    a.add_argument("--out", type=Path)
    a.add_argument("--manifest", type=Path)
    args = a.parse_args()
    if args.out:
        if not args.manifest:
            a.error("Provide student provenance")
        pack(args.root, args.players, args.groups, json.loads(args.manifest.read_bytes()), args.out)
    else:
        for group in args.groups:
            check(args.root, group, args.players)
