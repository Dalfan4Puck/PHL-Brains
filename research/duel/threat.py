"""Which swing became a measured shot? Compare with the defending stick on the same clock."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from phl_brains.ctu.protocol import timing
from . import recount, review


def finish(events, actor):
    shots = [e for e in events if e["event"] == "shot" and e["actor"] == actor]
    target = [e for e in shots if e["onTarget"]]
    return dict(
        shots=len(shots),
        targets=len(target),
        thrown=sum(e["distant"] for e in shots),
        onFromEight=sum(e["distant"] for e in target),
        placed=sum(e["placed"] for e in target),
        corners=sum(e["corner"] for e in target),
        saves=sum(e["result"] == "keeper" for e in target),
        blocked=sum(e["result"] == "blocked" for e in shots),
        shotGoals=sum(e["result"] == "goal" for e in target),
        speed=sum(e["speed"] for e in shots),
    )


def swings(read, actor, events, hits, ticks):
    if read.shape[1] < 105:
        return []
    phases = read[:, 103]
    first = np.flatnonzero(phases == 1)
    stops = np.cumsum([0] + [timing(i) for i in range(len(read))])
    if len(read) == 0 or not stops[-2] < ticks <= stops[-1]:
        raise ValueError("Unaligned shot clock")
    rows = []
    for i in first:
        start, end = int(stops[i]), min(int(stops[min(len(read), i + 14)]), ticks)
        shots = [
            e
            for e in events
            if e["event"] == "shot" and e["actor"] == actor and start <= e["tick"] < end
        ]
        first_shot = min((e["tick"] for e in shots), default=end)
        pokes = [e for e in hits if start <= e["tick"] < first_shot]
        rows.append(
            dict(
                tick=start,
                end=end,
                changed=bool((read[i : i + 14, 104] > 0.5).any()),
                shot=bool(shots),
                target=any(e["onTarget"] for e in shots),
                checked=bool(pokes),
                stripped=any(e["held"] for e in pokes),
                earlyEnd=bool(i + 14 > len(read) or ticks < stops[min(len(read), i + 14)]),
            )
        )
    return rows


def attribution(read, actor, events, hits, ticks, goals):
    """Partition the engine's attempts. Temporal association cannot establish causation."""
    moves = swings(read, actor, events, hits, ticks)
    used = []
    if moves:
        offsets = np.cumsum([0] + [timing(i) for i in range(len(read))])
        # The first changed request within a motion may follow its nominal start.
        change = offsets[:-1][(read[:, 103] > 0) & (read[:, 104] > 0.5)]
        for row in moves:
            valid = change[(change >= row["tick"]) & (change < row["end"])]
            row["firstChanged"] = int(valid[0]) if len(valid) else None

    for e in events:
        if e["event"] != "shot" or e["actor"] != actor:
            continue
        at = e["tick"]
        near = [r for r in moves if r["tick"] <= at < r["end"]]
        if len(near) > 1:
            raise ValueError("Overlapping shot motions")
        start = near[0]["firstChanged"] if near else None
        used.append(
            dict(
                tick=int(at),
                during=start is not None and start <= at,
                beforeFirst=bool(moves and at < moves[0]["tick"]),
                onTarget=e["onTarget"],
                result=e["result"],
            )
        )
    scores = [u for u in used if u["result"] == "goal"]
    if len(scores) > goals:
        raise ValueError("More scoring releases than goals")
    extra = dict(
        beforeFirstSwing=sum(u["beforeFirst"] for u in used),
        duringSwing=sum(u["during"] for u in used),
        onDuringSwing=sum(u["onTarget"] and u["during"] for u in used),
        goalDuringSwing=sum(u["during"] for u in scores),
        goalOtherShot=sum(not u["during"] for u in scores),
        goalNoScoringRelease=goals - len(scores),
    )
    return moves, used, extra


def report(path):
    by_start = review.report(path)["byStart"]
    recount.check_set(by_start, path.name)
    total = {"carrier": Counter(), "defender": Counter()}
    examples = {}
    for key, row in by_start.items():
        root = path / key
        recount.audit(root)
        score = json.loads((root / "score.json").read_bytes())
        events = score["events"]
        with np.load(root / "views.npz", allow_pickle=False) as z:
            for role, other in (("carrier", "defender"), ("defender", "carrier")):
                seat = row["meta"]["carrier"]
                actor = seat if role == "carrier" else 5 - seat
                q = finish(events, actor)
                for field in ("shots", "targets", "placed", "corners"):
                    if q[field] != score["teams"][actor // 5][field]:
                        raise ValueError("Check the shot log")
                a = row[role]
                q.update(
                    {
                        k: a[k]
                        for k in (
                            "gf",
                            "ga",
                            "control",
                            "moving",
                            "skating",
                            "pressureMoves",
                            "moves",
                            "flicks",
                            "strip",
                            "direct",
                            "lastResort",
                            "escape",
                            "wall",
                            "net",
                            "pushing",
                        )
                    }
                )
                readings = z[f"read_{actor // 5}"]
                details, associations, detail = attribution(
                    readings, actor, events, row["events"][other]["hits"], row["ticks"], q["gf"]
                )
                q.update(detail)
                q.update(
                    swings=len(details),
                    **{
                        "swing_" + k: sum(e[k] for e in details)
                        for k in ("changed", "shot", "target", "checked", "stripped", "earlyEnd")
                    },
                )
                total[role].update(q)
                if details or q["shots"] or q["gf"]:
                    examples.setdefault(key, {})[role] = dict(
                        swings=details,
                        associations=associations,
                        shots=[e for e in events if e["event"] == "shot" and e["actor"] == actor],
                        goals=int(q["gf"]),
                    )
    for t in total.values():
        t["meanSpeed"] = round(t["speed"] / t["shots"], 3) if t["shots"] else None
        del t["speed"]
    return dict(shifts=len(by_start), total=total, examples=examples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    result = report(a.path)
    if not a.show:
        result.pop("examples")
    print(json.dumps(result, indent=2, allow_nan=False))
