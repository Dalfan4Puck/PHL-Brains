"""Check what the skater did immediately before and after a change of control.

The CTU samples decide who has control. Policy estimates, including the
position of a late runner, only help explain requests. Nothing here steers play.
"""

from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
from phl_brains.ctu.protocol import timing
from . import recount


def ownership(plays, seat, n):
    status = np.zeros(n, "i1")
    other = "carrier" if seat == "defender" else "defender"
    for code, name in enumerate((seat, other), 1):
        for a, b in plays[name]["control"]:
            if a < 0 or b > n or b <= a or status[a:b].any():
                raise ValueError("Bad control interval")
            status[a:b] = code
    return status


def count(d, key, record, role):
    j = record["meta"]["carrier"] // 5 ^ int(role == "defender")
    t = record["ticks"]
    plays = record["events"]
    owned = ownership(plays, role, t)
    p = d / key
    if json.loads((p / "duel.json").read_bytes()) != record["meta"]:
        raise ValueError("Wrong matchup")
    with np.load(p / "views.npz", allow_pickle=False) as f:
        obs = f["obs"][:, j]
        trace = f[f"read_{j}"] if f"read_{j}" in f else None
    with np.load(p / "tape.npz", allow_pickle=False) as f:
        cmd = f["commands"][:, 5 * j, :8]
    # The last completed sample precedes the command, including a hold at tick zero.
    ticks = np.cumsum([0] + [timing(k) for k in range(len(obs))])
    if ticks[-1] != len(owned) or len(cmd) != len(obs):
        raise ValueError("Bad clock")
    at = ticks[:-1]
    prior = np.r_[0, owned][at]
    hits = plays[role]["hits"]
    breaks = [x for x in hits if x["beaten"]]
    escaped = [x for x in breaks if x["separated"]]
    win = [x for x in escaped if x["held"]]
    loose = [x for x in escaped if not x["held"]]
    got_away = []
    for event in loose:
        start = event["tick"]
        if start + 100 <= t and not (owned[start : start + 100] == 2).any():
            got_away.append(start)
    counts = Counter(
        shifts=1,
        offStick=len(hits),
        behind=len(breaks),
        intercept=bool(breaks),
        recovered=bool(win),
        cleared=bool(loose),
        clearAndRecovery=bool(win and loose),
        noReturn1s=bool(got_away),
        emergency=bool(escaped),
        recoveryEvents=len(win),
        clearEvents=len(loose),
        clearEventsNoReturn1s=len(got_away),
        clearInTie=sum(h["simultaneous"] for h in loose),
    )
    if counts["emergency"] != record[role]["urgent"]:
        raise ValueError("Lost event")
    # Restraint while chasing. Large changes and abrupt reversals are two
    # diagnostics. Neither by itself proves whether the action looked natural.
    motion = np.diff(cmd[:, 6:8], axis=0)
    chasing = (prior[1:] == 2) & (obs[1:, 17] > 4)
    counts["farDecisions"] = int(chasing.sum())
    counts["farSwings"] = int((chasing & (abs(motion) > 8).any(-1)).sum())
    counts["farRoll"] = int((chasing & (cmd[1:, 5] != cmd[:-1, 5])).sum())
    if trace is None:
        return counts
    if len(trace) != len(obs) or trace.shape[-1] not in (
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
    ):
        raise ValueError("Unknown reader")
    if trace.shape[-1] in (22, 45, 49, 53, 57, 61, 65):
        poised = trace[:, 21 if trace.shape[-1] == 22 else 40] > 0.15
        counts["ready"] = int(poised.sum())
        counts["readyRival"] = int((poised & (prior == 2)).sum())
        counts["readyNear"] = int((poised & (obs[:, 17] < 3.4)).sum())
    runs = trace[:, 22] > 0.5 if trace.shape[-1] >= 23 else np.zeros(len(at), bool)
    sweep = (
        trace[:, 34]
        if trace.shape[-1] >= 35
        else trace[:, -1]
        if trace.shape[-1] == 28
        else np.zeros(len(at), "f")
    )
    if trace.shape[-1] >= 45:
        for who, mode in (("rankProtect", 1), ("rankPoke", 2)):
            changed = (trace[:, 41] == mode) & (trace[:, 44] > 0)
            counts[who] = int(changed.sum())
            counts[who + "Right"] = int((changed & (prior == mode)).sum())
            counts[who + "Shifts"] = int(changed.any())
    if trace.shape[-1] >= 39:
        for label, code in (("protectHand", 0), ("contestHand", 1)):
            high = (trace[:, 38] > 0.05) & (trace[:, 35] == code)
            counts[label] = int(high.sum())
            counts[label + "Shifts"] = int(high.any())
            counts[label + "Correct"] = int((high & (prior == code + 1)).sum())
    for col, name, expected in (
        (45, "approach", 2),
        (49, "outlet", 1),
        (53, "newGrip", 1),
        (57, "shortCarry", 1),
        (57, "shortCheck", 2),
        (61, "pursuit", 2),
    ):
        if trace.shape[1] < col + 4:
            continue
        changed = trace[:, col + 3] > 0
        if col == 57:
            changed &= (trace[:, col] > 0) if expected == 1 else (trace[:, col] < 0)
        counts[name] = int(changed.sum())
        counts[name + "Shifts"] = int(changed.any())
        counts[name + "Correct"] = int((changed & (prior == expected)).sum())
        counts[name + "WrongTeam"] = int((changed & (prior == 3 - expected)).sum())
    protected = trace[:, 14] > 0.5
    guard = trace[:, 4] > 0.5
    contest = sweep > 0.1
    if trace.shape[-1] >= 49:
        choice = trace[:, 45] > 0
        active = trace[:, 48] > 0
        counts["optionPlays"] = int(choice.any())
        counts["optionStarts"] = int((choice & (trace[:, 47] == 1)).sum())
        counts["optionActual"] = int(active.sum())
        counts["optionShifts"] = int(active.any())
        counts["optionOurs"] = int((active & (prior == 1)).sum())
        counts["optionTheirs"] = int((active & (prior == 2)).sum())
    if trace.shape[-1] >= 53:
        carrying = trace[:, 49] > 0
        changed = trace[:, 52] > 0
        counts["outletPlays"] = int(carrying.any())
        counts["outletStarts"] = int((carrying & (trace[:, 51] == 1)).sum())
        counts["outletActual"] = int(changed.sum())
        counts["outletShifts"] = int(changed.any())
        counts["outletOurs"] = int((changed & (prior == 1)).sum())
        counts["outletTheirs"] = int((changed & (prior == 2)).sum())
        counts["bothTurns"] = int(changed.any() and (trace[:, 48] > 0).any())
        if ((trace[:, 48] > 0) & changed).any():
            raise ValueError("Two active steering decisions")
    if trace.shape[-1] >= 57:
        active = trace[:, 56] > 0
        decisions = trace[:, 55] == 1
        counts["transferChances"] = int(decisions.sum())
        counts["transferPicks"] = int((decisions & (trace[:, 53] > 0)).sum())
        counts["transferInputs"] = int(active.sum())
        counts["transferShifts"] = int(active.any())
        counts["transferOurs"] = int((active & (prior == 1)).sum())
        counts["transferTheirs"] = int((active & (prior == 2)).sum())
    counts["bothWays"] = int((guard | contest).any() and protected.any())
    if trace.shape[-1] >= 45:
        defense = guard | contest
        wrist = (trace[:, 41] == 1) & (trace[:, 44] > 0)
        counts["pressAndTouch"] = int(defense.any() and wrist.any())
        counts["pressThenTouch"] = int((wrist & np.maximum.accumulate(defense)).any())
        counts["touchThenPress"] = int((defense & np.maximum.accumulate(wrist)).any())
    for label, mask, goal in [
        ("press", guard, 2),
        ("pursuit", runs, 2),
        ("sweep", contest, 2),
        ("cover", protected, 1),
    ]:
        current = mask & (at > 0)
        counts[label + "Decisions"] = int(current.sum())
        counts[label + "Shifts"] = int(mask.any())
        counts[label + "RightSide"] = int((current & (prior == goal)).sum())
        counts[label + "WrongWay"] = int((current & (prior == 3 - goal)).sum())
        counts[label + "TooFar"] = int((current & (obs[:, 17] > 4)).sum())
    # Count a recent reach once at the instant of each direct disruption.
    for event in hits:
        idx = np.searchsorted(at, event["tick"], side="right") - 1
        if contest[max(0, idx - 5) : idx + 1].any():
            counts["recentSweep"] += 1
            counts["recentSweepBehind"] += int(event["beaten"])
            counts["recentSweepHeld"] += int(event["held"])
    for start, end in plays[role]["control"]:
        if end - start < 50:
            continue
        active = (at > start + 10) & (at <= start + 50)
        counts["secureRuns"] += 1
        counts["stillSweeping"] += int(contest[active].any())
        counts["stillPressing"] += int(guard[active].any())
    return counts


def report(source, records, series):
    out = {}
    for k in series:
        doc = json.loads((records / (k + "All.json")).read_bytes())["byStart"]
        recount.check_set(doc, k)
        out[k] = {}
        for role in ("defender", "carrier"):
            total = Counter()
            for key, row in doc.items():
                total.update(count(source / k, key, row, role))
            out[k][role] = dict(total)
        print(
            k,
            *(
                out[k]["defender"][x]
                for x in ("intercept", "emergency", "recovered", "cleared", "noReturn1s")
            ),
            flush=True,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "records", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--sets", nargs="+", default=list(recount.SCREEN))
    a = p.parse_args()
    rows = report(a.source, a.records, a.sets)
    with a.dest.open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
