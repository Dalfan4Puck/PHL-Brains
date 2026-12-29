"""Paired results on a fixed set of replay races. Rerun on clean main to verify."""

from __future__ import annotations

from importlib.resources import files
from statistics import mean, median
import hashlib
import json

from .archive import DEFAULT, catalog, races

from .. import compile_brain
from .data import clips, fingerprint
from .race import Race, run

VERSION = "pickup-v1"
REFERENCE = "cac139744d7340c67913d6dbfd9d0a586b552cc4ca9cecc11d558a1fe853146f"
DATA = "8873ebe9c75b99e1116679eb6367f1c0555d9c8d2079aa220ed9a16ed46bcab7"
TAGS = ("boards", "pressure", "fast", "off_side")


def reference():
    brain = compile_brain(files("phl_brains").joinpath("starters", "rush.brain.json").read_bytes())
    if brain.digest != REFERENCE or fingerprint() != DATA:
        raise ValueError("The v1 reference or pack has changed. Restore them from Git.")
    return brain


def summary(scores):
    return dict(n=len(scores),
                gap_m=round(mean(s.gap for s in scores), 6),
                median_m=round(median(s.gap for s in scores), 6),
                clean=sum(s.clean for s in scores),
                blocked=sum(s.blocked for s in scores),
                wall=sum(s.wall for s in scores),
                traffic=sum(s.traffic for s in scores),
                net=sum(s.net for s in scores),
                route_m=round(mean(s.body_error for s in scores), 6),
                speed_mps=round(mean(s.speed for s in scores), 6))


def paired(rows):
    ref = summary([r for _, r, _ in rows])
    new = summary([s for _, _, s in rows])
    return dict(reference=ref, candidate=new,
                gained=sum(int(s.clean and not r.clean) for _, r, s in rows),
                lost=sum(int(r.clean and not s.clean) for _, r, s in rows),
                delta_m=round(new["gap_m"]-ref["gap_m"], 6))


def case(outcome):
    return dict(gap_m=round(outcome.gap, 6), clean=outcome.clean,
                route_m=round(outcome.body_error, 6), speed_mps=round(outcome.speed, 6),
                flags=[k for k in ("wall", "traffic", "net") if getattr(outcome, k)])


def evaluate(brain=None, split="dev", *, recent=False, directory=DEFAULT):
    ref = reference()
    brain = brain or ref
    rows = []
    if recent:
        if split not in ("dev", "test"):
            raise ValueError("The recent transfer check supports only dev and test.")
        parts = [p for p in catalog()["packs"] if p["split"] == split]
        pack_hash = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        tracks = (c for p in parts for c in races(p["pack"], directory))
    else:
        pack_hash = DATA
        tracks = clips(split)
    for clip in tracks:
        race = Race.load(clip)
        baseline = run(race, ref).score
        decision = baseline if brain.digest == ref.digest else run(race, brain).score
        rows.append((race, baseline, decision))
    pair = paired(rows)
    before, after = pair["reference"], pair["candidate"]
    groups = sorted({r.group for r, _, _ in rows})
    games = {g: paired([row for row in rows if row[0].group == g]) for g in groups}
    slices = {tag: paired([row for row in rows if tag in row[0].tags]) for tag in TAGS}
    checks = dict(ten_percent=after["gap_m"] <= .90*before["gap_m"],
                  clean=after["clean"] >= before["clean"],
                  blocked=after["blocked"] <= before["blocked"],
                  route=after["route_m"] <= before["route_m"] + .05)
    return dict(benchmark="pickup-recent-v1" if recent else VERSION, split=split,
                data_sha256=pack_hash,
                reference_sha256=ref.digest, brain_sha256=brain.digest, name=brain.name,
                overall=pair, checks=checks, meets_target=all(checks.values()),
                games=games, slices=slices,
                cases=[dict(id=r.id, tags=list(r.tags), reference=case(a), candidate=case(b))
                       for r, a, b in rows])


def display(report):
    pair = report["overall"]
    a, b = pair["reference"], pair["candidate"]
    print(f"{report['benchmark']} / {report['split']} / {b['n']} races / {report['name']}")
    print("Brain SHA-256", report["brain_sha256"])
    print(f"{'Group':<11} {'N':>4}   Rush gap   Your gap   Clean arrivals   Blocked")
    for label, row in [("All", pair), *report["games"].items(), *report["slices"].items()]:
        x, y = row["reference"], row["candidate"]
        print(f"{label:<11} {y['n']:4}   {x['gap_m']:6.3f} m   {y['gap_m']:6.3f} m"
              f"    {x['clean']:3} -> {y['clean']:3}       {x['blocked']:2} -> {y['blocked']:2}")
    if report["brain_sha256"] == report["reference_sha256"]:
        print("This is Rush against itself, so every change is zero. Bench your own brain to see a difference.")
    print(f"Blade gap change {pair['delta_m']:+.3f} m (lower is better). "
          f"Body error {a['route_m']:.3f} -> {b['route_m']:.3f} m.")
    for word, clean in (("gained", True), ("lost", False)):
        # Biggest change first. Those are the easiest to see in a replay.
        moved = sorted((c for c in report["cases"]
                        if c["candidate"]["clean"] == clean != c["reference"]["clean"]),
                       key=lambda c: -abs(c["candidate"]["gap_m"] - c["reference"]["gap_m"]))
        print(f"Clean arrivals {word}: {pair[word]}" +
              (". Watch " + ", ".join(c["id"] for c in moved[:5]) if moved else ""))
    for name, words in (("ten_percent", f"Gap at most {a['gap_m']*.90:.6f} m, 10% below Rush"),
                        ("clean", "As many clean arrivals"), ("blocked", "As few blocked races"),
                        ("route", "Body error at most 0.05 m worse")):
        print(f"{words}: {'yes' if report['checks'][name] else 'not yet'}")
    worst = sorted(report["cases"], key=lambda c: -c["candidate"]["gap_m"])[:3]
    print("Largest misses", ", ".join(f"{c['id']} ({c['candidate']['gap_m']:.2f} m)" for c in worst))
    print("This is an approach drill. The rest of the rink follows the replay.")
