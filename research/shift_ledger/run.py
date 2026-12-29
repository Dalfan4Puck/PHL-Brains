"""What decides a shift? Every number of the page, from spells.csv and shifts.csv.

    python -m research.shift_ledger.run               # prints the tables, writes results.json, about N minutes
    python -m research.shift_ledger.run --draws 0     # without the ranges, seconds

Needs NumPy. Build the two tables again with research.shift_ledger.ledger.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from research.shift_ledger import chain
from research.shift_ledger.ledger import BOARDS, NET, read

HERE = Path(__file__).resolve().parent
HANDS = "coach", "smooth", "active", "snap"                                   # the four series with the hands of Flow
SINCE = ("cradle-gather", "cradle-test", "film-test", "release-duel", "short-base", "inside-touch", "none-touch", "short-touch",
         "drive-duels", "setup-duels", "pocket-inside", "pocket-two-inside", "finish", "course")       # players that keep the puck
GROUPS = {"flow": "the four series with Flow's hands", "since": "14 series since Cradle", "early": "earlier players against Gather",
          "rush": "against Rush"}
ARMS = {"finish": "old route, old hands", "course": "new route, old hands", "coach": "old route, Smooth hands", "smooth": "new route, Smooth hands",
        "active": "new route, Active hands", "snap": "new route, Smooth hands, Snap"}
WORDS = {"series", "shift", "nr", "who", "kind", "began", "ended", "five", "result", "start", "colour", "candidate", "opponent", "same"}
RNG = 7


def load():
    """Shifts and spells with numbers in them. Every spell knows its shift, the spell before and the one after."""
    shifts, rows = read("shifts.csv"), read("spells.csv")
    for r in shifts + rows:
        for k, v in r.items():
            if k not in WORDS:
                r[k] = float(v) if v != "" else None
    book = {(h["series"], h["shift"]): h for h in shifts}
    for h in shifts:
        h["group"] = "flow" if h["series"] in HANDS else "since" if h["series"] in SINCE else "rush" if h["opponent"] == "Rush" else "early"
        h["rows"] = []
    for r in rows:
        r["home"] = h = book[r["series"], r["shift"]]
        r["d0"], r["d1"] = float(np.hypot(r["x0"], r["out0"])), float(np.hypot(r["x1"], r["out1"]))
        r["gone"] = max(r["to"], r["shot"] or 0)
        r["d"] = float(np.hypot(r["x"], r["out"])) if r["shot"] is not None and r["result"] != "film" else None
        h["rows"].append(r)
    for h in shifts:                                    # a shift that is a copy of an earlier one shows the spells of that one
        if h["same"]:
            name, j = h["same"].split()
            twin = book[name, j]
            flip = twin["colour"] != h["colour"]
            h["rows"] = [r | dict(who={"us": "them", "them": "us"}[r["who"]] if flip else r["who"], home=h) for r in twin["rows"]]
        for i, r in enumerate(h["rows"]):
            r["last"], r["next"] = h["rows"][i - 1] if i else None, h["rows"][i + 1] if i + 1 < len(h["rows"]) else None
    return shifts


def fit(shots):
    """Chance of a goal by distance: a logistic curve on the logarithm of the metres."""
    x = np.array([[1, np.log(max(r["d"], 0.5))] for r in shots])
    y = np.array([r["goal"] == 1 for r in shots], float)
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(2), x.T @ (y - p))
    return b


def chance(b, d):
    return 1 / (1 + np.exp(-(b[0] + b[1] * np.log(np.maximum(d, 0.5)))))


def plays(h):
    """A play is a row of spells of one side. Yields its spells, the spell before and the spell after."""
    rows, i = h["rows"], 0
    while i < len(rows):
        k = i
        while k < len(rows) and rows[k]["who"] == rows[i]["who"]:
            k += 1
        yield rows[i:k]
        i = k


def boards(x, out):
    """Metres from a place on the ice to the boards."""
    half, long, corner = BOARDS
    x, y = abs(x), abs(NET - out)
    if x > half - corner and y > long - corner:
        return corner - float(np.hypot(x - half + corner, y - long + corner))
    return min(half - x, long - y)
