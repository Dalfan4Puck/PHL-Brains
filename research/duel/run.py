"""Play two independent, legal skater policies in Puck with the normal house goalies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from research.brain import openings, net, apprentice, player
from research.mentor import student
from research.mentor.play import NIGHT3
from research.teamplay.play import leg
from . import pool

SIX = "4d0c9d6ec7353b404029b437721aec6f10b8ba5d8544d4c469873a9c69affae0"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Team:
    def __init__(self, brain, wrist):
        if digest(brain) != NIGHT3 or digest(wrist) != SIX:
            raise ValueError("Expected Night 3 and Student 6")
        self.brain, self.wrist = net.load(brain), student.load(wrist)
        self.read = {}

    def new(self, model, seed):
        plain = player.Player(
            self.brain, seed=seed, style=apprentice.style("teacher"), **apprentice.NIGHT
        )
        if model == "six":
            return student.Student(plain, self.wrist)
        if model == "night":
            return plain
        from .actor import Defender, load

        if model not in self.read:
            self.read[model] = load(Path(model))
        return Defender(plain, self.wrist, self.read[model])


def schedule(source, group, both=False):
    d = pool.load(source, group)
    if not np.isin(d["kind"], pool.KINDS).all():
        raise ValueError("Practice only. Use unaltered starts for scoring")
    for mirror in range(1 + int(both)):
        r = pool.opposite(d, slice(None)) if mirror else d
        for i in range(len(r["game"])):
            a = int(r["focus"][i]) // 5
            key = f"{i:04d}-" + ("blue" if a else "red")
            yield r, i, a, key, pool.SEEDS[group] + i * 4 + mirror * 2


def run(args):
    torch.set_num_threads(1)
    team = Team(args.brain, args.wrist)
    players = [args.carrier, args.defender]
    hashes = [x if x in ("six", "night") else digest(Path(x)) for x in players]
    requested = getattr(args, "only", None)
    pending = set(requested or [])
    start = perf_counter()
    for n, (d, i, a, key, seed) in enumerate(schedule(args.source, args.group, args.both)):
        if n % args.parts != args.shard or i >= args.count or i < args.start:
            continue
        if requested:
            if key not in pending:
                continue
            pending.remove(key)
        if (args.dest / "stop").exists():
            break
        out = args.dest / key
        check = dict(
            players=hashes,
            seconds=args.seconds,
            seed=seed,
            index=i,
            carrier=5 * a,
            opening=f"1v1-G{d['game'][i]:03d}-{d['tick'][i]}",
            kind=str(d["kind"][i]),
        )
        tag = out / "duel.json"
        if tag.exists():
            if json.loads(tag.read_text()) != check or not (out / "score.json").is_file():
                raise ValueError("Wrong cached match")
            continue
        if out.exists():
            raise FileExistsError(out)
        op = openings.built(d, i)
        if op.id != check["opening"]:
            raise ValueError("Bad opening")
        observers = [[], []]
        decisions = [[], []]

        def collect(t, side, obs, roles, actions):
            observers[side].append(obs[0])
            status = getattr((red, blue)[side], "info", None)
            if status is not None:
                decisions[side].append(status.copy())

        # Multiple offline processes can race during startup on Windows.
        # Only retry an empty launch, before the first observation of either player.
        for attempt in range(3):
            # The teamplay interface calls reset before starting the host.
            # Reuse would advance both players' random streams on an empty launch.
            red, blue = [team.new(players[t ^ a], seed + (t ^ a)) for t in (0, 1)]
            try:
                result = leg(out, op, args.seconds, red, blue, record=collect)
                break
            except RuntimeError as err:
                if (
                    not str(err).startswith("Offline host failed to start.")
                    or any(observers)
                    or attempt == 2
                    or (out.exists() and any(out.iterdir()))
                ):
                    raise
                if out.is_dir():
                    out.rename(out.with_name(out.name + f".empty-{attempt}"))
                print("Retrying empty host", key, attempt + 1, flush=True)
        with (out / "views.npz").open("xb") as f:
            logs = {f"read_{side}": np.stack(row) for side, row in enumerate(decisions) if row}
            np.savez_compressed(f, obs=np.stack(observers, axis=1), **logs)
        with tag.open("x", encoding="utf8") as f:
            json.dump(check, f, indent=2)
        A, B = result["teams"][a], result["teams"][1 - a]
        print(
            key,
            check["kind"],
            A["controlTicks"],
            B["controlTicks"],
            A["shots"],
            B["shots"],
            A["gf"],
            B["gf"],
            round(perf_counter() - start, 1),
            flush=True,
        )

    if pending:
        raise ValueError(f"Keys outside selected partition {sorted(pending)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("group", choices=pool.GROUPS)
    p.add_argument("brain", type=Path)
    p.add_argument("wrist", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--carrier", default="six")
    p.add_argument("--defender", default="six")
    p.add_argument("--both", action="store_true")
    p.add_argument("--only", nargs="+", help="Cold repeats of the specified shift keys only")
    p.add_argument("--seconds", type=int, default=6)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=100000)
    p.add_argument("--start", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.shard < a.parts:
        raise ValueError("Bad worker index")
    run(a)
