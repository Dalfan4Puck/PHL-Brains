"""Teach a carrier on two continuations of the same pressure, with independent replies."""

from collections import Counter, deque
from types import SimpleNamespace
from phl_brains.ctu import skater
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
import argparse
import numpy as np
import torch
from research.brain import openings
from . import pool, melee, escape, run, scrimmage, outlet

N = len(escape.ACTIONS)
STOP = 19
FIELDS = outlet.FIELDS + ["interventions", "keyChanges"]


def check_players(base, new):
    import json

    with np.load(new, allow_pickle=False) as f:
        meta = json.loads(f["settings"].tobytes())
    if meta["lane"]["parent"] != run.digest(base):
        raise ValueError("Challenger must add only a learned approach to the same skater")


def prepare(ice, op, team, models, seed):
    seat = int(op.focus) // 5

    def fresh():
        people = [team.new(models[k ^ seat], seed + k) for k in range(2)]
        people[seat].steer = escape.Options(carry=lambda x: (0, 0.0), once=True)
        for player in people:
            player.reset()
        return people

    people = fresh()
    first = scrimmage.prefix(ice, op, people, people[seat].steer, 180, STOP)
    if first is None:
        return None
    step, x = people[seat].steer.first
    if step < escape.EYES or len(first.raw) != step + 1:
        raise ValueError("Bad decision clock")
    path, clone = restore(op, first, step, fresh)
    return x, path, clone


def restore(op, first, step, fresh):
    # Restore state from exactly the same observations. A duplicate live approach
    # can drift by a fraction of a millimetre and pick a different turn. The
    # first turn itself and its consequences are not included in this history.
    path = SimpleNamespace(
        commands=first.commands[:step], raw=first.raw[:step], frames=first.frames[: step + 1]
    )
    people = fresh()
    lag = deque(op.b[-skater.LAG - 1 : -1], maxlen=skater.LAG)
    for n in range(step):
        pose = path.frames[n]
        for slot in (0, 5):
            view = skater.view(
                pose.b, lag[0], pose.f[4:10], op.roles, slot, pose.hold()[slot, :8], n, 180
            )
            obs = np.zeros((4, 152), "f")
            obs[0] = [view[k] for k in skater.FIELDS[:152]]
            u = people[slot // 5].step(obs, scrimmage.ROLES)[0]
            if not np.array_equal(u, path.commands[n][slot, :8]):
                raise ValueError("Cannot reconstruct approach")
        lag.append(pose.b.copy())
    return path, scrimmage.snapshots(people)


def run_table(ice, op, team, models, seed, capture=None):
    state = prepare(ice, op, team, models, seed)
    if state is None:
        return None, "outside"
    x, path, clone = state
    start = sum(map(len, path.raw))
    seat = int(op.focus) // 5
    scores = np.zeros((N + 1, 2, len(FIELDS)), "f")
    changes = np.zeros((N + 1, 2), "i1")
    drift = 0.0
    # For every change by the carrier, let the rival react freely. In half
    # the branches only, withdraw the late option to change defensive line.
    order = np.random.default_rng(seed + 2261).permutation(2 * (N + 1))
    for k in order:
        move, approach = divmod(int(k), 2)
        turn = move % N
        icepath = scrimmage.Ice(ice, op, 180)
        if not melee.repeat(icepath, path):
            return None, "prefix"
        team_now = clone()
        bot = team_now[seat]
        rival = team_now[1 - seat]
        if not approach:
            rival.lane = None
        bot.steer.carry = lambda values, m=turn: (m, 0.0)
        switches = 0
        for t in range(escape.HORIZON):
            end = icepath.step(team_now)
            if t == 0:
                first = bot.steer.first
                if first is None or first[0] != len(path.raw):
                    return None, "reading"
                drift = max(drift, float(np.max(abs(first[1] - x))))
                if drift > 0.20:
                    return None, "drift"
            if rival.lane is not None:
                switches += int(rival.lane.output[-1])
            if end:
                break
        raw = np.concatenate(icepath.raw)
        summary = outlet.outcome(icepath.frames, raw, start, seat * 5)
        commands = np.stack(icepath.commands)[len(path.raw) :, seat * 5, :5]
        steps = int(np.any(np.diff(commands, axis=0) != 0, axis=-1).sum())
        scores[move, approach] = np.r_[summary, switches, steps]
        changes[move, approach] = bot.steer.changes
        if capture is not None:
            capture(move, approach, icepath)
    if not np.isfinite(scores).all() or changes[[0, -1]].any() or scores[:, 0, -2].any():
        raise ValueError("Invalid control")
    return dict(
        scores=scores, x=x, changes=changes, drift=np.float32(drift), step=np.int32(len(path.raw))
    ), "used"


def collect(a):
    from research.flight.local import open_ice

    if not 0 <= a.shard < a.parts or a.start < 0 or min(a.count, a.batch) < 1:
        raise ValueError("Invalid partition")
    defense = getattr(a, "rush", False)
    if defense:
        from . import stridechoice

        stridechoice.check_players(a.carrier, a.defender)
        collect_row = stridechoice.table
        fields = stridechoice.FIELDS
    else:
        check_players(a.carrier, a.defender)
        collect_row = run_table
        fields = FIELDS
    torch.set_num_threads(1)
    q = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    spec = [run.digest(k) for k in (a.brain, a.wrist, a.carrier, a.defender, a.source)]
    models = (str(a.carrier), str(a.defender))
    todo = np.random.default_rng(a.seed).permutation(len(q["game"]))[a.start : a.start + a.count][
        a.shard :: a.parts
    ]
    folder = a.dest / f"practice-{a.shard:02d}"
    folder.mkdir(parents=True, exist_ok=a.resume)
    began = monotonic()
    tally = Counter()
    with ExitStack() as stack, torch.inference_mode():

        def fresh():
            return stack.enter_context(
                open_ice(folder / ("ice-" + str(len(list(folder.glob("ice-*"))))))
            )

        ice = fresh()
        for z in range(0, len(todo), a.batch):
            f = folder / f"b-{z:05d}.npz"
            part = todo[z : z + a.batch]
            if a.resume and f.exists():
                with np.load(f, allow_pickle=False) as old:
                    if not (
                        np.array_equal(old["attempts"], part)
                        and int(old["seed"]) == a.seed
                        and np.array_equal(old["models"], spec)
                        and np.array_equal(old["actions"], escape.ACTIONS)
                        and list(old["fields"]) == fields
                        and old["horizon"] == escape.HORIZON
                    ):
                        raise ValueError("Different practice settings")
                continue
            if (a.dest / "stop").is_file():
                break
            trials = []
            for j in part:
                op = openings.built(q, j)
                tally["attempted"] += 1
                try:
                    r, why = collect_row(ice, op, team, models, a.seed + int(j) * 2)
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    tally["unstable"] += 1
                    continue
                tally[why] += 1
                if r is None:
                    continue
                r["route"] = np.array([q["game"][j], q["tick"][j], op.focus, int(j)], "i8")
                trials.append(r)
                v = r["scores"]
                if defense:
                    stridechoice.count(tally, v)
                else:
                    tally["repeat"] += int(np.max(abs(v[0, :, 7] - v[-1, :, 7])) > 0.08)
                    tally["choice"] += int(np.ptp(v[:, 1, 7] - v[:, 1, 8]) > 0.18)
                    tally["line"] += int(v[:, 1, -2].max() > 0)
                    tally["escape"] += int(v[:, 1, 1].max() > 0)
            data = {k: np.stack([r[k] for r in trials]) for k in trials[0]} if trials else {}
            with f.with_suffix(".part").open("xb") as file:
                np.savez_compressed(
                    file,
                    **data,
                    attempts=part,
                    models=spec,
                    seed=a.seed,
                    actions=escape.ACTIONS,
                    fields=fields,
                    horizon=escape.HORIZON,
                )
            f.with_suffix(".part").rename(f)
            print(z, dict(tally), round(monotonic() - began, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("brain", "wrist", "carrier", "defender", "source", "dest"):
        p.add_argument(field, type=Path)
    for key, default in [
        ("seed", 853455),
        ("start", 0),
        ("count", 100000),
        ("shard", 0),
        ("parts", 1),
        ("batch", 5),
    ]:
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rush", action="store_true", help="Compare a defender's initial stride")
    collect(p.parse_args())
