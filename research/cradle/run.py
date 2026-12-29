"""Why does Gather lose the puck when nobody is near? Read it from the 100 Hz recordings of real matches.

Needs numpy and the four recordings of examples/rink.py that have Gather or Route in them. Takes well under a minute once they are there.
Run python -m research.cradle.run --fetch from the repository root. The table uses D01 to D04. D05 and D06 are a check.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np

from examples.rink import DEFAULT, readings
from phl_brains import compile_brain
from phl_brains.ctu.geometry import blade, body_axes
from phl_brains.ctu.openings import schedule
from phl_brains.ctu.protocol import Frame
from phl_brains.ctu.score import custody, samples
from phl_brains.ctu.skater import Pair

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "progress" / "runs"
PACKS = "gather-1v1", "pickup-duel", "route-gather", "route-duel"
SAME_HANDS = "Gather", "Route"              # Route skates another way to the puck and has the same stick rule
CLOSE, FAST, LOW = 0.88, 8, 0.5             # control: blade to puck in metres, their speed apart in m/s, puck height in metres
RIVAL_BLADE, RIVAL_BODY = 1.25, 3           # metres from the puck. Farther than both: nobody near
CAUSES = dict(still="Puck lies beside the blade and the blade does not touch it", past="Skated past a slower puck",
              side="Puck slid off to the side", ahead="Puck was knocked ahead", turned="Feet turned away from a slow puck",
              drift="Puck drifted off slowly")
BANDS = (-90, 0, 15, 30, 50, 95)            # degrees between straight ahead and the stick, seen from the top hand


class Shift:
    """One recorded shift. Right and ahead are seen from the skater, and right is always his stick side."""

    def __init__(self, info, tape):
        ticks = tape["ticks"].astype(float)
        state = ticks[:, 19:619].reshape(-1, 10, 60)
        self.info, self.n = info, len(ticks)
        self.puck, self.puck_speed = ticks[:, 4:7], ticks[:, 7:10]
        self.body, self.speed = state[:, :, [4, 6]], state[:, :, [11, 13]]
        self.right, self.front = (np.asarray(v, float) for v in body_axes(state.astype("f4")))
        tip, _ = blade(state[..., :48].astype("f4"))
        self.tip = np.asarray(tip, float)
        self.gap = np.linalg.norm(self.tip - self.puck[:, None], axis=-1)
        apart = np.linalg.norm(self.speed - self.puck_speed[:, None, [0, 2]], axis=-1)
        self.control = (self.gap < CLOSE) & (apart < FAST) & (self.puck[:, None, 1] < LOW)
        # The touch counter starts again with every decision, after 3, 4 and 3 ticks in turn.
        steps = np.array([(3, 4, 3)[i % 3] for i in range(len(tape["commands"]))])
        self.decision = np.repeat(np.arange(len(steps)), steps)[:self.n]
        fresh = np.r_[True, np.diff(self.decision) > 0]
        before = np.where(fresh[:, None], 0, np.r_[np.zeros((1, 10)), state[:-1, :, 50]])
        self.touch = state[:, :, 50] - before > 0.5

    def seen(self, who, flat):
        return np.stack([(flat * self.right[:, who]).sum(-1), (flat * self.front[:, who]).sum(-1)], -1)


def in_reach(spot):
    """Can the blade get there without the feet? 0.45 to 2.35 m from the top hand, and not behind it."""
    x, y = spot[:, 0] + 0.5, spot[:, 1] - 0.3
    far = np.hypot(x, y)
    return (far > 0.45) & (far < 2.35) & (y > -0.05)


def why(stays, slip, turning):
    side, ahead = slip
    if stays:
        return "still"
    if np.hypot(side, ahead) < 1.5:
        return "turned" if abs(turning) >= 0.8 else "drift"
    if abs(ahead) >= abs(side):
        return "past" if ahead < 0 else "ahead"
    return "side"


def carries(s):
    """One row for every carry of the match report in which the skater touched the puck."""
    out = []
    for me, name in ((0, s.info["red"]), (5, s.info["blue"])):
        rival = 5 - me
        puck = s.seen(me, s.puck[:, [0, 2]] - s.body[:, me])
        stick = s.seen(me, s.tip[:, me][:, [0, 2]] - s.body[:, me])
        slip = s.seen(me, s.puck_speed[:, [0, 2]] - s.speed[:, me])
        turning = np.zeros(s.n)
        turning[10:] = np.arcsin(np.clip((s.front[10:, me] * s.right[:-10, me]).sum(-1), -1, 1)) * 10
        touches = np.flatnonzero(s.touch[:, me])
        for e in s.info["events"]:
            if e["event"] != "carry" or e["actor"] != me:
                continue
            start, end = e["tick"], min(e["end"], s.n - 1)
            mine = touches[(touches >= start - 30) & (touches <= end)]
            if not len(mine):
                continue
            first, last = int(mine[0]), int(mine[-1])
            after = min(last + 3, s.n - 1)
            reach = in_reach(puck[last:last + 60])
            later = [x for x in s.info["events"] if x["event"] == "carry" and x["tick"] > end]
            nearest = min(later, key=lambda x: x["tick"]) if later else None
            angle = np.degrees(np.arctan2(stick[:, 0] + 0.5, stick[:, 1] - 0.3))
            alone = (not e["pressure"] and s.gap[end, rival] > RIVAL_BLADE
                     and np.linalg.norm(s.body[end, rival] - s.puck[end, [0, 2]]) > RIVAL_BODY)
            stays = s.gap[end:end + 20, me].max() < CLOSE and s.control[end, me]
            out.append(dict(
                pack=s.info["pack"], leg=s.info["leg"], start=s.info["start"], check=s.info["check"], who=me, name=name,
                tick=start, end=end, outcome=e["outcome"], alone=bool(alone), last=last, angle=float(angle[last]),
                first_angle=float(angle[first]), slip=slip[after].round(2).tolist(),
                reach=(int(np.argmin(reach)) if not reach.all() else len(reach)) / 100,
                again=(nearest["tick"] - end) / 100 if nearest and nearest["actor"] == me else None,
                cause=why(stays, slip[after], turning[last])))
    return out


def distinct(rows):
    """The same two brains from the same start can play the same shift twice. Count such a carry once."""
    kept = {}
    for r in rows:
        kept.setdefault((r["start"], r["tick"], r["end"], *r["slip"]), r)
    return list(kept.values())


def losses(rows, minutes):
    ours = [r for r in rows if r["name"] in SAME_HANDS]
    loose = [r for r in ours if r["outcome"] == "loose"]
    free = [r for r in loose if r["alone"]]
    table = []
    for key, n in Counter(r["cause"] for r in free).most_common():
        some = [r for r in free if r["cause"] == key]
        table.append(dict(cause=CAUSES[key], losses=n, gather=sum(r["name"] == "Gather" for r in some),
                          stick_degrees=round(float(np.median([r["angle"] for r in some]))),
                          puck_ahead_speed=round(float(np.median([r["slip"][1] for r in some])), 1) + 0.0,
                          puck_side_speed=round(float(np.median([r["slip"][0] for r in some])), 1),
                          seconds_to_own_next_carry=round(sum(r["again"] or 0 for r in some), 1)))
    waiting = sum(r["again"] or 0 for r in free)
    return dict(minutes=round(minutes, 1), carries=len(ours), ends=dict(Counter(r["outcome"] for r in ours)), loose_nobody_near=len(free),
                by_start=dict(sorted(Counter(r["start"] for r in free).items())),
                in_reach_after_015=sum(r["reach"] >= 0.15 for r in free), in_reach_after_030=sum(r["reach"] >= 0.3 for r in free),
                seconds_until_he_has_it_again=round(waiting, 1), the_same_per_minute=round(waiting / minutes, 1),
                same_skater_next=sum(r["again"] is not None for r in free), causes=table)


def first_touch(rows):
    """Does a carry last longer when the stick is out to the side at the first touch?"""
    out = []
    for low, high in zip(BANDS, BANDS[1:]):
        long = [(r["end"] - r["tick"]) / 100 for r in rows if low <= r["first_angle"] < high]
        out.append(dict(degrees=[low, high], carries=len(long), median=round(float(np.median(long)), 2),
                        half_second=round(float(np.mean(np.array(long) >= 0.5)), 2)))
    return out


def listen(folder, rows, check=0):
    """Show Cradle the recorded matches of Gather against Rush. It decides, and nothing it says is played."""
    brain = compile_brain((HERE / "cradle.brain.json").read_bytes())
    count, on, after = Counter(), {}, []
    for leg, info, tape in readings("gather-1v1", folder):
        if info["check"] != check:
            continue
        s, pair = Shift(info, tape), Pair(schedule([info["start"]], "1v1-g")[0], [brain, brain], 900)
        frames = [Frame(*v) for v in zip(*(tape[x] for x in ("f", "spin", "b", "extra")), strict=True)]
        owner = custody(tape["ticks"][:, 4:10], *samples(frames, tape["ticks"]))
        ends = np.cumsum(np.bincount(s.decision)) - 1
        for k in range(len(tape["commands"])):
            def note(j, seen, said):
                hands = seen["goal.distance"] > 22 and {"pitch", "roll"} <= set(said.assigned)
                on[leg, 5 * j, k] = hands, seen["goal.distance"]
                has = int(owner[ends[k - 1]]) if k else -1
                count["decisions"] += 1
                if hands:
                    who = "he has" if has == 5 * j else "nobody has" if has < 0 else "a rival has"
                    count["hands on"] += 1
                    count[f"hands on, {who} the puck"] += 1
                    count["hands on, puck at the stick of a goalie"] += bool(k and s.control[ends[k - 1], [4, 9]].any())
            pair.apply(frames[k], tape["commands"][k], {}, k, note)
        for r in rows:
            if (r["pack"], r["leg"]) == ("gather-1v1", leg) and r["name"] == "Gather" and r["outcome"] == "loose" and r["alone"]:
                k = int(s.decision[r["last"]])
                span = [on[leg, r["who"], i] for i in range(k, k + 12) if (leg, r["who"], i) in on]
                after.append(dict(start=r["start"], who="blue" if r["who"] else "red", at=r["last"] / 100,
                                  share_on=round(float(np.mean([x[0] for x in span])), 2), to_net=round(span[min(2, len(span) - 1)][1], 1)))
    return dict(**count, losses=len(after), came_on=sum(x["share_on"] > 0 for x in after), after=after)


def watch():
    """The two places to look at in the published match of Gather against Gather."""
    legs = json.loads((RUNS / "pickup-duel.json").read_text(encoding="utf-8"))["legs"]
    red = next(x for x in legs if x["start"] == "D04")["events"]
    quick = next(x for x in legs if x["start"] == "D01")["events"]
    return dict(d04_red=[dict(at=e["tick"] / 100, seconds=round((e["end"] - e["tick"]) / 100, 2), ends=e["outcome"])
                         for e in red if e["event"] == "carry" and e["actor"] == 0 and 390 <= e["tick"] <= 1000],
                d01_blue_first_shot=next(e["tick"] / 100 for e in quick if e["event"] == "shot" and e["actor"] == 5))


def main():
    ask = ArgumentParser(description=__doc__)
    ask.add_argument("--tapes", type=Path, default=DEFAULT, help="Folder with the zip files of examples/rink.py")
    ask.add_argument("--fetch", action="store_true", help="Download the recordings that are missing")
    a = ask.parse_args()
    rows, played = [], {}
    for pack in PACKS:
        for _, info, tape in readings(pack, a.tapes, fetch=a.fetch):
            s = Shift(info, tape)
            rows += carries(s)
            for me, name in ((0, info["red"]), (5, info["blue"])):
                if name in SAME_HANDS:                      # once for a shift that was played twice, as with the carries
                    played[info["start"], s.n, me, *s.puck[-1].round(2)] = info["check"], s.n / 6000
    fit, check = (distinct([r for r in rows if r["check"] == c]) for c in (0, 1))
    minutes = [sum(m for c, m in played.values() if c == part) for part in (0, 1)]
    out = {"D01 to D04": losses(fit, minutes[0]), "D05 and D06": losses(check, minutes[1]), "first touch, D01 to D04": first_touch(fit),
           "Cradle listens, D01 to D04": listen(a.tapes, fit), "to watch": watch()}
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name in ("D01 to D04", "D05 and D06"):
        x = out[name]
        print(f"\n{name}: {x['carries']} carries, {x['ends']}. Lost with nobody near: {x['loose_nobody_near']}")
        for c in x["causes"]:
            print(f"{c['losses']:4d}  {c['cause']}. Stick {c['stick_degrees']} degrees, {c['seconds_to_own_next_carry']} s until his next carry")
    print("The rest is in results.json")


if __name__ == "__main__":
    main()
