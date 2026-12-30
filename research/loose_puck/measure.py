"""Count loose puck approaches, misses and clean pickups from a CTU exam and games G085–089.

    python -m research.loose_puck.measure --exam local/tonight/exam --human --out local/approaches

No training. No private game installation required. Drop --human to count only CTU.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import re

import numpy as np

from phl_brains.ctu import tracking
from research import replays
from .arrivals import HZ, SKATERS, approaches, human, norm, recorded
from . import contacts

CHECK = tuple(f"G{i:03}" for i in range(85, 90))


def films(exam, check, arrays=None):
    """Two views per leg, including the comparison side that actually played."""
    if check:
        if arrays is not None:
            replays.ARRAYS = Path(arrays)
        for key in CHECK:
            yield from human(replays.load(key))
    if exam is not None:
        count = 0
        for mark in sorted(Path(exam).glob("*-D*-*.json")):
            info = json.loads(mark.read_bytes())
            name = info["folder"]
            if not re.fullmatch(r"[1-5]v[1-5]-D0[1-6]-(red|blue)-[1-9][0-9]*", name):
                raise ValueError("Unexpected exam folder")
            folder = Path(exam) / name
            if not folder.resolve().is_relative_to(Path(exam).resolve()):
                raise ValueError("Folder is outside the exam")
            play = recorded(folder)
            if play.side != info["side"] or play.group != info["start"] or not info["game"]:
                raise ValueError("Expected a matching native exam leg")
            count += 1
            yield play
        if count == 0:
            raise ValueError("No exam markers, point --exam at the unpacked exam folder")


def source(play, side):
    if play.side == -1:
        return "people"
    return ("brain" if play.side == side else "house") + ("-seen" if play.group > "D02" else "")


def easy(row):
    """Secondary breakdown, not the main denominator. Low, slow and in front."""
    return (row["nearest"] and row["ahead"] > 0 and row["height"] < .50
            and row["puck_speed"] < 8)


def counters(rows):
    """Missing control is a miss. Short pickups near a shift end are right-censored."""
    rows = list(rows)
    c = Counter()
    for row in rows:
        c["entries"] += 1
        c["blade"] += int(row["near"] is not None)
        c["won"] += int(row["control"] is not None)
        c["missWide"] += int(row["control"] is None and row["near"] is None)
        c["missNear"] += int(row["control"] is None and row["near"] is not None)
        c["kept"] += int(row["held"] > 15)
        c["short"] += int(0 < row["held"] <= 15 and not row["censored"])
        c["unknown"] += int(row["censored"])
        c["high"] += int(row["high_all"])
        if "recorded_start" in row:
            c["recorded_start"] += int(row["recorded_start"])
    medians = {k: round(float(np.median([q[k] for q in rows])), 3)
               for k in ("blade_gap", "blade_y", "across", "across_5", "best_gap", "speed", "puck_speed")} if rows else {}
    return {**c, **contacts.describe(rows), "medians": medians}


def scan(plays, native=None):
    totals, rows, releases = {}, [], []
    for play in plays:
        n = len(play.puck)
        if not n:
            continue
        p, b = [np.rint(x.astype(float) * 1000) / 1000 for x in (play.puck, play.body)]
        raw = np.zeros((n, 10, 20))
        raw[..., :13], raw[..., 19] = b, play.flags[..., 3]
        result = tracking.track(p, raw, play.roles, details=True)
        for side in (0, 1):
            c = totals.setdefault(source(play, side), Counter())
            c.update(frames=n, shifts=1, loose=result["loose"])
            if play.side != -1:
                c["goals"] += int(play.goal == 1 - 2 * side)
            for i in SKATERS:
                if i // 5 == side and play.roles[i]:
                    c.update(result["skaters"][i])
                    c["playerFrames"] += n
        for event in result["events"]:
            if event["kind"] != "shot":
                continue
            t = event["frame"] + 1
            speed = float(norm(p[t, [3, 5]]))
            releases.append(dict(who=source(play, event["actor"] // 5), play=play.label,
                                 slot=event["actor"], frame=t, speed=speed, depth=event["depth"],
                                 target=event["target"], placed=event["placed"]))
        arrivals = list(approaches(play))
        if native is not None and play.side >= 0 and arrivals:
            with np.load(Path(native) / play.label / "tape.npz", allow_pickle=False) as tape:
                contacts.add(arrivals, tape)
        if play.side == -1 and play.touch is not None:
            for row in arrivals:
                t, i = row["frame"], row["slot"]
                row["recorded_start"] = bool(play.touch[t:t + 16, i, 0].any())
        for row in arrivals:
            row["who"] = source(play, row["slot"] // 5)
            row["easy"] = bool(easy(row))
            row["censored"] = bool(row["control"] is not None and row["held"] <= 15
                                   and row["frame"] + row["control"] + row["held"] == n)
            rows.append(row)
    return totals, rows, releases


def summary(totals, rows, shots):
    report = {}
    for name, c in sorted(totals.items()):
        events = [r for r in rows if r["who"] == name]
        opened = [r for r in events if r["open"]]
        slow = [r for r in opened if r["easy"]]
        speeds = [s["speed"] for s in shots if s["who"] == name]
        report[name] = dict(
            totals=dict(c), medianShotMps=float(np.median(speeds)) if speeds else None,
            open=counters(opened), easy=counters(slow),
            afterStart=counters(r for r in slow if r["frame"] >= HZ),
            opening=counters(r for r in slow if r["frame"] < HZ),
            boards=counters(r for r in slow if r["wall"] < 3),
            pressure=counters(r for r in events if not r["open"]),
            groups={g: counters(r for r in opened if r["group"] == g)
                    for g in sorted({r["group"] for r in opened})},
        )
    return report


def write_csv(path, items):
    with path.open("x", newline="", encoding="utf-8") as f:
        if items:
            fields = dict.fromkeys(k for row in items for k in row)
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exam", type=Path)
    p.add_argument("--human", action="store_true")
    p.add_argument("--contacts", action="store_true", help="cross-check against 100 Hz CTU blade contacts")
    p.add_argument("--arrays", type=Path, help="optional existing replay cache")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not a.exam and not a.human:
        p.error("Choose --exam or --human or both")
    if a.out.exists():
        p.error("Choose a new output folder")
    totals, rows, shots = scan(films(a.exam, a.human, a.arrays), a.exam if a.contacts else None)
    report = summary(totals, rows, shots)
    a.out.mkdir(parents=True)
    (a.out / "counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(a.out / "approaches.csv", rows)
    write_csv(a.out / "shots.csv", shots)
    for name, d in report.items():
        def wins(key):
            v = d[key]
            return f"{v.get('won', 0)}/{v.get('entries', 0)}"
        g = d["totals"].get("goals", "unavailable")
        print(f"{name:12} open {wins('open'):10} easy {wins('easy'):10} boards {wins('boards'):10} goals {g}")


if __name__ == "__main__":
    main()
