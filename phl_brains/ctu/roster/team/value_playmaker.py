from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.tactics as tactics
import phl_brains.ctu.roster.team.value_data as data
import phl_brains.ctu.roster.team.value_policy as policy

REPORT = {
    "mateChance": "teammateChance",
    "mateThreat": "teammateThreat",
    "mateScore": "teammateGoal",
    "mateGain": "teammateProgress",
    "newShot": "teammateShot",
    "newThreat": "teammateOnNet",
    "shotOffer": "teammateOpening",
    "turn": "turnGain",
    "move": "movingGain",
    "progress": "netward",
    "exit": "wallExit",
    "danger": "opponentChance",
    "kept": "cleanCatch",
}


def augment(base, frame, scene, i, menu, d, age, teachers):
    from . import value_after as after
    from . import value_creator as creator
    from . import value_repeat as repeat

    intent = np.asarray([[d.details["intent"][key] for key in data.ACTIONS]], "f")
    future = np.asarray([[d.details["future"][key] for key in data.FUTURE]], "f")
    pointer = np.asarray(d.details["recipients"], "f")[None]
    row = repeat.features(
        frame, scene, i, menu, (), base.adaptive.link.space, base.launch, intent, pointer, future, age
    )
    current, paths = after.prior(frame, scene, i, menu, (), teachers, age)
    return creator.tensors(row["view"], row["moves"], row["operation"], current, paths)


def revise(d, batch, z, profile, style):
    from . import value_creator as creator

    benefit = creator.bonus(z, batch, profile)[0].tolist()
    fields = [creator.FIELDS.index(k) for k in REPORT]
    estimates = z["probability"][0, :, fields].tolist()
    retention = {k: dict(d.details["retention"][k]) for k in data.ACTIONS[:3]}
    passes = [dict(o) for o in d.details["passes"]]
    options = list(retention.values()) + passes
    if len(options) != len(benefit):
        raise ValueError("Action and credit options differ")
    for j, opt in enumerate(options):
        opt.update(zip(REPORT.values(), estimates[j]))
        opt["priorValue"] = opt["value"]
        opt["creation"] = benefit[j]
        opt["value"] += benefit[j]
    merit = {k: options[j]["value"] for j, k in enumerate(data.ACTIONS[:3])}
    indices = {}
    for label, proposals in (("pass", passes), ("shoot", d.details["shots"])):
        if proposals:
            best = int(np.argmax([v["value"] for v in proposals]))
            indices[label] = best
            merit[label] = proposals[best]["value"]
    values, probabilities, action = policy.weights(style, merit)
    details = dict(
        d.details,
        indices=indices,
        retention=retention,
        passes=passes,
        priorAction=d.action,
        priorIndex=d.index,
        profile=profile if isinstance(profile, str) else list(profile),
    )
    return tactics.Decision(action, indices.get(action, -1), values, probabilities, details)
