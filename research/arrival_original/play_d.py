"""Repeat only the original 40 D01 and D02 shifts with an optional learned wrist correction.

Run from the pinned run 1 checkout, using its original observations and controller.
This tool requires a configured local CTU install. It has no network client.
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from research.brain import exam
from research.brain.player import factory
from research.teamplay.play import leg
from phl_brains.ctu import openings
from .reach_net import Arrival

ORIGINAL = "ab8b531379c0933da4ceda83b2e23e074ea611a7072f74c6e54ebe4c8ab1d15e"
WRIST = "c99b83490ae26b8aa1ce7530a4c2606a9897582c430a61f02135b3777fd9ba85"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(root, public, output, weights, stop_after):
    output = Path(output)
    output.mkdir(exist_ok=True,parents=True)
    base = Path(root)
    if digest(base) != ORIGINAL or weights is not None and digest(weights) != WRIST:
        raise ValueError("Need the exact forecast weights")
    variant = "control" if weights is None else WRIST
    key = dict(network=ORIGINAL, wrist=variant, runner=digest(__file__),
               wrapper=digest(Path(__file__).with_name("reach_net.py")))
    lock = output / "method.json"
    if lock.exists():
        if json.loads(lock.read_bytes()) != key:
            raise ValueError("Different player or implementation in output folder")
    else:
        exam.write(lock,key)
    make = {hide:factory(base,hide=hide) for hide in (False, True)}
    rows = [(name, start, side) for name,start,side in exam.plan() if start in ("D01","D02")]
    assert len(rows) == 40 and len(set(rows)) == 40
    by_id = {}
    for name,start,side in rows:
        mark = f"{name}-{start}-{exam.COLOURS[side]}"
        previous = json.loads((Path(public) / (mark + ".json")).read_bytes())
        if not previous["game"] or previous["brain"] != ORIGINAL or previous["hide"] != (start=="D01"):
            raise ValueError("Wrong reference")
        by_id[mark] = json.loads((Path(public)/previous["folder"]/"score.json").read_bytes())
    for j, (name, start, side) in enumerate(rows, 1):
        if (output/"stop").exists() or j > stop_after:
            break
        stem = f"{name}-{start}-{exam.COLOURS[side]}"
        dest = output / (stem+".json")
        if dest.exists():
            saved = json.loads(dest.read_bytes())
            if (saved["brain"],saved["wrist"]) != (ORIGINAL,variant) or not (output/saved["folder"]/"tape.npz").is_file():
                raise ValueError("Inconsistent finished shift")
            continue
        out=next(output/f"{stem}-{idx}" for idx in range(1,100) if not (output/f"{stem}-{idx}").exists())
        hidden = start=="D01"
        model = make[hidden]()
        before = model.shifts
        agent = model if weights is None else Arrival(model, weights)
        assert model.shifts == before
        opening = openings.schedule([start],exam.mode(name))[0]
        tic = time.perf_counter()
        report = leg(out,opening,30,*((None,agent) if side else (agent,None)))
        assert model.shifts == before+1
        if any(report[k] != by_id[stem][k] for k in ("initial","roles","controlled","pose","mode")):
            raise ValueError("The opening, side or roster moved")
        with np.load(out/"tape.npz",allow_pickle=False) as tape:
            first = tape["commands"][0,5*side:5*side+4,:6]
        src = json.loads((Path(public)/(stem+".json")).read_bytes())["folder"]
        with np.load(Path(public)/src/"tape.npz",allow_pickle=False) as tape:
            ref = tape["commands"][0,5*side:5*side+4,:6]
        if not np.array_equal(first,ref):
            raise ValueError("First foot or roll sample differs from the original")
        record = dict(format="phl.wrist.measure.v1",lineup=name,start=start,side=side,brain=ORIGINAL,
                      wrist=variant,hide=hidden,game=True,seconds=30,folder=out.name,goal=report["goal"],
                      frames=report["frames"],roles=report["roles"])
        exam.write(dest, record)
        print("leg",j,stem,"identical reset and first keys",round(time.perf_counter()-tic,1),"s",flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("brain",type=Path)
    p.add_argument("original_exam",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--limit",type=int,default=40)
    a = p.parse_args()
    run(a.brain, a.original_exam, a.out, a.weights, a.limit)
