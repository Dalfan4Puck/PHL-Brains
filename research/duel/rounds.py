"""Greedy checkpoint scrimmages. Native development practice on different source games."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep
import numpy as np
import torch
from phl_brains.ctu import runner
from research.brain import openings
from . import layout, rally, pool, scrimmage, run, melee, practicefilm, secondlook

STATS = "control attackingTime pressureMoves skating pushing escape direct strip durable lastResort danger beatenTicks moves flicks gf ga".split()


def positions(sources, n, seed):
    """Separate games from the policy update. Count a read and its rotation as a pair."""
    seen = {}
    rng = np.random.default_rng(seed)
    candidates = []
    for i, d in enumerate(sources):
        for j in rally.index(d, True):
            candidates.append((i, int(j), int(d["game"][j]), int(d["tick"][j])))
    result = []
    for idx in rng.permutation(len(candidates)):
        i, j, g, t = candidates[idx]
        before = seen.setdefault(g, [])
        if any(abs(t - k) < 90 for k in before):
            continue
        before.append(t)
        result.append((i, j, g, t))
        if len(result) == n:
            return result
    raise ValueError("Insufficient distinct practice positions")


def check(first, stage, slot):
    """Report early physics drift separately if the policies agree on all earlier requests."""
    n = min(len(first.commands), len(stage.commands))
    pair = [np.stack(v.commands[:n])[:, [0, 5], :8] for v in (first, stage)]
    different = np.max(abs(pair[0] - pair[1]), axis=-1) > 0.001
    when = int(np.flatnonzero(np.r_[different.any(-1), True])[0])
    change = bool(when < n and different[when, slot])
    rival = bool(when < n and different[when, 1 - slot])
    initial = runner.state_hash(first.frames[0]) == runner.state_hash(stage.frames[0])
    early = not initial or rival or (when == n and len(first.commands) != len(stage.commands))
    if when:
        early = early or not melee.aligned(
            np.concatenate(first.raw[:when]), np.concatenate(stage.raw[:when])
        )
    return dict(decision=when, change=change, early=bool(early), initial=initial)


def decisions(read, prefix):
    """A changed input before any intended alteration is a failed repeat, too."""
    if read.shape[1] in (61, 85) and (read[:, 57] != 0).any():
        # A short conditional stroke can be added on top of ordinary skating.
        altered = read[:, 60] > 0.5
        opted = np.zeros((len(read), 3), bool)
        opted[:, 2] = read[:, 57] != 0
    elif read.shape[1] == 93:
        # The hands-only experiment occupies slots 89 to 92.
        altered = read[:, 92] > 0.5
        opted = np.zeros((len(read), 3), bool)
        opted[:, 2] = read[:, 89] != 0
    elif read.shape[1] in (97, 101, 105, 109):
        opted = read[:, 93:96] != 0
        altered = read[:, 96] > 0.5
    else:
        return {}
    alternative = read[:, 100] > 0.5 if read.shape[1] >= 101 else np.zeros(len(read), bool)
    shooting = read[:, 104] > 0.5 if read.shape[1] >= 105 else np.zeros(len(read), bool)
    waiting = read[:, 108] > 0.5 if read.shape[1] == 109 else np.zeros(len(read), bool)
    first = int(np.flatnonzero(np.r_[altered | alternative | shooting | waiting, True])[0])
    if prefix["change"] and first > prefix["decision"]:
        prefix["early"] = True
    return dict(
        first=first,
        adjusted=int(altered.sum()),
        **({"alternative": int(alternative.sum())} if read.shape[1] >= 101 else {}),
        **({"shooting": int(shooting.sum())} if read.shape[1] >= 105 else {}),
        **({"waiting": int(waiting.sum())} if read.shape[1] == 109 else {}),
        lateral=int(opted[:, 0].sum()),
        drive=int(opted[:, 1].sum()),
        wrist=int(opted[:, 2].sum()),
    )


def matched(meta, plays, sources, partial):
    expected = {f"{n:04d}-{color}" for n in range(meta["count"]) for color in ("red", "blue")}
    if not plays or not set(plays).issubset(expected) or (not partial and set(plays) != expected):
        raise ValueError("Incomplete or unexpected practice")
    for k, rows in plays.items():
        start = rows[0]["meta"]
        if any(u["key"] != k or u["meta"] != {**start, "players": u["meta"]["players"]} for u in rows):
            raise ValueError("Unpaired practice")
        if start["index"] != int(k[:4]) or start["carrier"] != (5 if k.endswith("blue") else 0):
            raise ValueError("Unexpected starting player")
        if sources[k][0] not in pool.GROUPS["learn"] or sources[k][0] % 7:
            raise ValueError("Practice was not held out")
        a = k[:5]
        if a + "red" in plays and a + "blue" in plays and sources[a + "red"] != sources[a + "blue"]:
            raise ValueError("Paired starts are from different sources")


def interval(plays, sources, arm, seed=630909):
    """Cluster the two colours and repeated starts by source game for a rough interval."""
    games = {}
    for k, v in plays.items():
        g = sources[k][0]
        games.setdefault(g, []).append(v[arm]["outcome"] - v[0]["outcome"])
    if not games:
        return None
    totals = np.array([sum(v) for v in games.values()])
    counts = np.array([len(v) for v in games.values()])
    boot = np.random.default_rng(seed).integers(len(games), size=(3000, len(games)))
    margin = totals[boot].sum(1) / counts[boot].sum(1)
    return dict(
        games=len(games),
        delta_ticks=float(totals.sum() / counts.sum()),
        interval=np.quantile(margin, [0.025, 0.975]).round(2).tolist(),
    )


def play(host, team, pair, seed, op):
    people = [team.new(pair[k], seed + k) for k in (0, 1)]
    for p in people:
        p.reset()
    stage = scrimmage.Ice(host, op, 180)
    log = [[], []]
    for t in range(90):
        done = stage.step(people)
        for k in range(2):
            log[k].append(people[k].info.copy())
        if done:
            break
    return stage, {f"read_{k}": np.stack(m) for k, m in enumerate(log)}


def publish(draft, path):
    """Windows can hold the completed directory open during a simultaneous read."""
    for retry in range(8):
        if path.exists():
            raise FileExistsError(path)
        try:
            draft.rename(path)
            return
        except PermissionError as err:
            if getattr(err, "winerror", None) not in (5, 32) or retry == 7:
                raise
            sleep(0.05 * 2**retry)


def collect(a):
    from research.flight.local import open_ice

    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    data = list(layout.games(a.source, a.dest / "poses"))
    used = positions(data, a.count, a.seed)
    parts = [a.brain, a.wrist, a.parent, a.opponent, *a.players, *a.source]
    tags = [run.digest(p) for p in parts]
    if not 0 <= a.shard < a.parts or a.count < 1:
        raise ValueError("Bad partition")
    folder = a.dest / f"part-{a.shard:02d}"
    folder.mkdir(exist_ok=a.resume, parents=True)
    spec = dict(
        inputs=tags,
        count=a.count,
        seed=a.seed,
        parts=a.parts,
        seat=a.seat,
        models=len(a.players) + 1,
        host="cold",
    )
    if (folder / "input.json").exists():
        if json.loads((folder / "input.json").read_bytes()) != spec:
            raise ValueError("Mismatched inputs")
    else:
        with (folder / "input.json").open("x") as f:
            json.dump(spec, f)
    start = monotonic()
    with torch.inference_mode():
        for m in range(a.shard, len(used) * 2, a.parts):
            i, j, game, tick = used[m // 2]
            d, at = layout.frame(data[i], j, m % 2)
            op = openings.built(d, at)
            key = f"{m // 2:04d}-" + ("blue" if op.focus else "red")
            slot = int(op.focus) // 5
            if a.seat == "defender":
                slot = 1 - slot
            seed = a.seed + 100 + m * 2
            path = folder / key
            if a.resume and (path / "report.json").exists():
                continue
            draft = folder / f"draft-{key}-{len(list(folder.glob('draft-*')))}"
            draft.mkdir()
            rows = []
            pair = [str(a.opponent)] * 2
            first = None
            for arm, player in enumerate([a.parent, *a.players]):
                pair[slot] = str(player)
                # Reusing a warmed host changed the initial fingerprint even
                # between two copies of the unmodified player.
                with open_ice(draft / f"ice-{arm}") as host:
                    stage, log = play(host, team, pair, seed, op)
                if first is None:
                    first = stage
                row = practicefilm.cache(
                    draft / str(arm), stage, key, seed, arm, m // 2, observations=log, duration=3
                )
                row["prefix"] = check(first, stage, slot)
                row["choices"] = decisions(log[f"read_{slot}"], row["prefix"])
                me = row[a.seat]
                me.update(secondlook.counts(row, a.seat))
                row["outcome"] = me["control"] - me["attackingTime"]
                row["key"] = key
                rows.append(row)
            with (draft / "report.json").open("x") as f:
                json.dump(dict(key=key, source=[game, tick], rows=rows), f, allow_nan=False)
            publish(draft, path)
            print(
                m,
                key,
                *[v["outcome"] for v in rows],
                sum(v["prefix"]["early"] for v in rows),
                round(monotonic() - start, 2),
                flush=True,
            )


def summary(folder, partial=False):
    specs = [json.loads(f.read_bytes()) for f in folder.glob("part-*/input.json")]
    if not specs or any(x != specs[0] for x in specs):
        raise ValueError("Mixed or absent practice inputs")
    meta = specs[0]
    arms = meta["models"]
    seat = meta["seat"]
    plays = {}
    sources = {}
    for f in sorted(folder.glob("part-*/????-*/report.json")):
        obj = json.loads(f.read_bytes())
        key = obj["key"]
        if (
            key in plays
            or len(obj["rows"]) != arms
            or int(obj["source"][0]) % 7
            or not f.parent.name == key
        ):
            raise ValueError("Mixed starts")
        plays[key] = obj["rows"]
        sources[key] = obj["source"]
    matched(meta, plays, sources, partial)
    stats = STATS + ["all_oursAtEnd", "late_sustained", "all_heldAtEnd"]

    def table(rows):
        result = []
        for i in range(arms):
            v = [q[i] for q in rows]
            d = np.array([q[i]["outcome"] - q[0]["outcome"] for q in rows])
            if not v:
                return []
            result.append(
                dict(
                    n=len(v),
                    changed=sum(int(u["prefix"]["change"]) for u in v),
                    gain=int(d.sum()),
                    up=int((d > 0).sum()),
                    choices={
                        k: sum(u["choices"].get(k, 0) for u in v)
                        for k in ("adjusted", "lateral", "drive", "wrist", "alternative")
                    },
                    down=int((d < 0).sum()),
                    **{k: sum(z[seat][k] for z in v) for k in stats},
                )
            )
        return result

    early = [k for k, values in plays.items() if any(v["prefix"]["early"] for v in values)]
    return dict(
        meta=meta,
        all=table(list(plays.values())),
        aligned=table([v for k, v in plays.items() if k not in early]),
        early=early,
        uncertainty=[interval(plays, sources, i) for i in range(arms)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(required=True, dest="action")
    t = s.add_parser("collect")
    for name in ("brain", "wrist", "parent", "opponent", "dest"):
        t.add_argument(name, type=Path)
    t.add_argument("--players", type=Path, nargs="+", required=True)
    t.add_argument("--source", type=Path, nargs="+", required=True)
    t.add_argument("--seat", choices=("carrier", "defender"), required=True)
    for k, v in [("parts", 1), ("shard", 0), ("count", 40), ("seed", 638064)]:
        t.add_argument("--" + k, default=v, type=int)
    t.add_argument("--resume", action="store_true")
    z = s.add_parser("show")
    z.add_argument("folder", type=Path)
    z.add_argument("--partial", action="store_true")
    a = p.parse_args()
    if a.action == "collect":
        collect(a)
    else:
        print(json.dumps(summary(a.folder, a.partial), allow_nan=False))
