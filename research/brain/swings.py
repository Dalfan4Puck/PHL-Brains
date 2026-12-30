"""Training host for the apprentice's optional 12-decision demonstrations (#23).

The house makes its usual decisions once per frame. The host follows a verified release
from its first command, at the student's 30 Hz interface, leaving its other seats alone.
No privileged signals go into the student. The marker arrays are only for auditing lessons.
"""
import numpy as np

from .house import CLEAN, SEATS

LENGTH = 12
KINDS = {2: "passes", 6: "shots"}


def assigned(k, ways):
    """One opening in two, both ways together. Keep every eighth opening (OLD) unassisted."""
    return k // ways % 4 in (1, 2)


def eligible(roles, ours):
    """House-taught student seats. A lone skater learns from Link after the shift."""
    active = np.isin(np.asarray(roles)[SEATS], (1, 2))
    return active & ours & (active.sum(1, keepdims=True) > 1)


class Lesson:
    """One training leg, with its own clock. An unassisted leg only records opportunities."""

    def __init__(self, play, ticks, players, guided):
        if play.id in CLEAN or play.id.startswith("EXAM"):
            raise ValueError("No teaching at exam starts")
        self.scheduled = guided
        self.seats = eligible(play.roles, np.array([[p is not None] for p in players]))
        self.guided = guided and bool(self.seats.any())     # a Link-only line has no house-taught seats
        self.phase = np.zeros((ticks, 2, 4), "i1")
        self.began = [None, None]
        self.t = -1
        self.players = tuple(_Line(p) if self.guided and self.seats[side].any() else p for side, p in enumerate(players))

    def hear(self, t, skating, orders):
        """Called immediately after house.step. At the launch on decision t, bench.sent is t
        and bench.tick already t + 1. The bench clears release when writing its LAST row."""
        if t != self.t + 1 or t >= len(self.phase):
            raise ValueError("Missing or duplicate house decision")
        self.t = t
        for side, seats in enumerate(self.seats):
            if not seats.any():
                continue
            bench = skating.benches[side]
            if bench.tick != t + 1:
                raise ValueError("House clock differs from the training clock")
            for j in np.flatnonzero(seats):
                i = SEATS[side][j]
                kind = int(skating.plan[i, 10])
                if kind not in KINDS:
                    continue
                start = getattr(bench, "sent", -1)
                age = t - start
                if age == 0:
                    release = bench.release
                    if (release is None or release.actor != i or len(release.controls) != LENGTH
                            or (release.receiver < 0) != (kind == 6) or kind == 6 and bench.swung != t):
                        continue
                    self.began[side] = (i, kind, start)
                elif (not 0 < age < LENGTH or self.began[side] != (i, kind, start)
                      or self.phase[t - 1, side, j] != age):
                    continue                    # no takeover in the middle of somebody else's plan
                self.phase[t, side, j] = age + 1
            if self.guided:
                take = self.phase[t, side] > 0
                self.players[side].offer(t, take, orders[5 * side:5 * side + 4, :8][take])

    def review(self, sheet):
        """Check against what reached the rink, after Link and house.sheet's usual mask."""
        if self.t + 1 != len(sheet["mask"]):
            raise ValueError("Wrong number of decisions in the training tape")
        phase = self.phase[:self.t + 1]
        if self.guided and not np.array_equal(sheet["played"][phase > 0], sheet["controls"][phase > 0]):
            raise ValueError("The rink did not receive the demonstrated controls")
        counts, _ = evidence(phase, sheet["busy"], sheet["mask"])
        return dict(scheduled=self.scheduled, guided=self.guided, swings=dict(seats=int(self.seats.sum()), **counts)), dict(
            busy=sheet["busy"], **({"demo": phase} if self.guided else {}))


class _Line:
    """The outer host, never the deployed player. Shift still checks the resulting actions
    and removes every house substep wrist packet on this side, including in a demonstration."""

    def __init__(self, student):
        self.student = student

    def reset(self):
        self.student.reset()
        self.t, self.when = 0, -1
        self.take = self.controls = None

    def offer(self, t, take, controls):
        """Only this side's demonstrated rows for the current decision."""
        self.when, self.take, self.controls = t, take, controls

    def step(self, obs, roles):
        from research.teamplay import checked
        if self.t != self.when:
            raise ValueError("Out-of-step demonstration")
        # Advance memory and dice even on a demonstrated action. Give the policy only its
        # normal observations. Check its own proposal before replacing a single row.
        u = checked(self.student.step(obs, roles.copy()), roles)
        u[self.take] = self.controls
        self.t += 1
        return u

def evidence(phase, busy, mask):
    """Count launches and genuinely observed 12-frame sequences. No repairing the per-step mask."""
    if (phase.shape != mask.shape or busy.shape != mask.shape or phase.dtype != np.int8
            or busy.dtype != np.int8 or mask.dtype != bool or not 0 < len(mask) <= 900):
        raise ValueError("Bad demonstration arrays")
    active = phase != 0
    continued = phase[1:] > 1
    if (np.any((phase < 0) | (phase > LENGTH)) or np.any(phase[0] > 1) or np.any(active.sum(-1) > 1)
            or not np.isin(busy[active], list(KINDS)).all()
            or np.any(continued & ((phase[1:] != phase[:-1] + 1) | (busy[1:] != busy[:-1])))):
        raise ValueError("Missing or inconsistent demonstration steps")
    counts, starts = {}, []
    for kind, name in KINDS.items():
        doing = active & (busy == kind)
        whole = np.argwhere(doing & (phase == LENGTH))
        valid = [int(t) + 1 - LENGTH for t, side, seat in whole if mask[t + 1 - LENGTH:t + 1, side, seat].all()]
        starts.extend(valid)
        opened = np.nonzero(doing & (phase == 1))[0]
        counts[name] = dict(starts=len(opened), room=int((opened + LENGTH <= len(mask)).sum()),
                            whole=len(whole), valid=len(valid), decisions=int(doing.sum()), usable=int((doing & mask).sum()))
    return counts, starts


def check(sheet, facts, demo, busy):
    """Fail closed when the record disagrees with the executed orders, seat or counts."""
    if sheet["ours"].shape != (2, 4) or sheet["ours"].dtype != bool:
        raise ValueError("Invalid student seats")
    seats = eligible(sheet["roles"], sheet["ours"])
    counts, starts = evidence(demo, busy, sheet["mask"])
    take = demo != 0
    if (facts.get("scheduled") is not True or not seats.any() or (take & ~seats).any()
            or not np.array_equal(sheet["played"][take], sheet["controls"][take])
            or facts.get("swings") != dict(seats=int(seats.sum()), **counts)):
        raise ValueError("Contradictory demonstration")
    return starts


def report(part):
    """Local training audit. These are planned releases in student seats, never game events."""
    out = []
    for guided in (True, False):
        here = [r["swings"] for r in part if "swings" in r and r["guided"] == guided]
        if not here:
            continue
        held = sum(any(s[name]["starts"] for name in KINDS.values()) for s in here)
        pieces = [f"Shifts reserved for demonstrations {len(here)}, with an intervention {held}" if guided else
                  f"Unassisted shifts {len(here)}, with a house release planned in our seats {held}"]
        for name in KINDS.values():
            n = lambda key: sum(s[name][key] for s in here)
            pieces.append(f"planned {name} {n('starts')}, {n('room')} with time, {n('whole')} whole, "
                          f"{n('valid')} valid throughout, {n('usable')}/{n('decisions')} usable decisions")
        out.append(" | ".join(pieces))
    skipped = sum(1 for r in part if r.get("scheduled") and not r.get("guided"))
    if skipped:
        out.append(f"Scheduled shifts with only lone students {skipped}. These stayed unassisted.")
    return out
