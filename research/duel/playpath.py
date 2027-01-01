"""Can an estimate of a human's next touch improve a neural stick decision?"""

import json
import numpy as np

from . import duelnet as d, matchpath

ARMS = ("check", "straight", "protect")
DIMS = dict(inputs=175, options=57, outputs=len(d.PLAY))


def extend(bundle, x, keys, role):
    expected = matchpath.predict(bundle, x, role)
    return matchpath.residual(keys, expected)


def decide_score(data, use, moves, role, against):
    actual = d.play(data["matrix"], moves[role], moves[against])
    score = d.details(actual[use])
    moved = d.play(data["made"], moves[role], moves[against])
    score["requested"] = int((moves[role][use] != 0).sum())
    score["changed"] = int(moved[use].sum())
    return score


def compare(data, original, basecfg, a):
    hand, report, dest = a.human
    with np.load(hand, allow_pickle=False) as f:
        spec = json.loads(f["trackcfg"].tobytes())
        match = matchpath.read(f, spec)
        stored = {k: f[k] for k in f if k.startswith("track.")}
    path = extend(match, data["x"], data["keys"], data["role"])
    assisted = dict(data, keys=path)
    actions, nets, cfg, used = d.fit(assisted, a)
    if cfg["config"] != DIMS or basecfg["config"]["options"] != 42:
        raise ValueError("Wrong action table")
    use = ~data["held"] if a.preview else data["held"]
    if not np.array_equal(use[::2], use[1::2]):
        raise ValueError("Split a competition")
    initial = d.score(data, actions, use)
    for name in ("ordinary", *ARMS):
        for foe in ("ordinary", *ARMS):
            initial[name][foe] = decide_score(data, use, actions, name, foe)
    all_moves = dict(actions, **{"base" + k: v for k, v in original.items() if k != "ordinary"})
    comparisons = {}
    passed = []
    allowed = d.qualifies(initial)
    for k in ARMS:
        other = "check" if k == "protect" else "ordinary"
        before = decide_score(data, use, all_moves, "base" + k, other)
        after = initial[k][other]
        check = d.paired(data, all_moves, use, k, other, "base" + k, a.seed + 917)
        if (
            k in allowed
            and after["changed"] >= 10
            and after["margin"] > before["margin"]
            and after["swings"] <= before["swings"]
            and not a.preview
        ):
            passed.append(k)
        comparisons[k] = dict(against=other, before=before, after=after, interval=check)
        print(
            "PHL motion",
            k,
            after["changed"],
            [r["margin"] for r in (before, after)],
            [r["clean"] for r in (before, after)],
            [r["carry"] for r in (before, after)],
            flush=True,
        )
    cfg.update(human=spec, info=data["info"], accepted=passed, trainingResponses=used)
    record = dict(settings=cfg, measured=initial, againstOriginal=comparisons, originalCriteria=allowed)
    with report.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print("Using human paths", passed, flush=True)
    if passed:
        for name in passed:
            stored.update(nets[name].pack("encounter." + name))
        if not all(np.isfinite(v).all() for v in stored.values()):
            raise ValueError("Invalid weights")
        with dest.open("xb") as f:
            np.savez_compressed(
                f, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **stored
            )
