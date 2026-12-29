from __future__ import annotations

import numpy as np

METRICS = (
    "scored",
    "gaveGoal",
    "xGoal",
    "xAgainst",
    "shot",
    "gaveShot",
    "threat",
    "exposure",
    "futureGoal",
    "futureRisk",
    "futureShot",
    "futureAgainst",
    "late",
    "lost",
    "advance",
    "entry",
    "breakaway",
    "jam",
    "mistake",
    "delivered",
    "secure",
    "continued",
    "stolen",
    "retaken",
    "touch",
)

WEIGHT = {
    "scored": 0.42,
    "gaveGoal": -0.42,
    "xGoal": 0.58,
    "xAgainst": -0.58,
    "shot": 0.016,
    "gaveShot": -0.016,
    "threat": 0.014,
    "exposure": -0.014,
    "futureGoal": 0.78,
    "futureRisk": -0.78,
    "futureShot": 0.031,
    "futureAgainst": -0.031,
    "late": 0.021,
    "lost": -0.025,
    "advance": 0.042,
    "entry": 0.014,
    "breakaway": -0.045,
    "jam": -0.018,
    "mistake": -0.012,
    "delivered": 0.0,
    "secure": 0.0,
    "continued": 0.0,
    "stolen": 0.0,
    "retaken": 0.0,
    "touch": 0.0,
}


def utility(outcome):
    w = np.asarray(list(WEIGHT.values()), "f")
    return outcome @ w - 0.5 * WEIGHT["advance"]
