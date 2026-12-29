"""Before and after comparisons with a fixed opposing forward and identical starts."""

import json
from pathlib import Path

from . import hockey
from .report import summarize, table
from .series import FORMAT


def read(folder):
    path = Path(folder)
    doc = json.loads((path / "result.json" if path.is_dir() else path).read_bytes())
    spec = doc["spec"]
    if spec["format"] != FORMAT or not 1 <= len(spec["starts"]) <= 24:
        raise ValueError("Expected a CTU series.")
    if summarize(spec, doc["legs"]) != doc["summary"]:
        raise ValueError("The measurements and scorecard do not agree.")
    return doc


def compare(original, candidate):
    base, test = read(original), read(candidate)
    a, b = (v["spec"] for v in (base, test))
    for key in (
        "game",
        "ctu",
        "tuner",
        "engine",
        "weights",
        "layout",
        "runner",
        "environment",
        "sdk",
        "openings",
        "starts",
        "frames",
        "roles",
        "mode",
        "solo",
        "human",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Cannot pair runs with different {key}.")
    if a["brains"][1] != b["brains"][1]:
        raise ValueError("Different opposing brains. Keep --against fixed.")
    if any(x["initial"] != y["initial"] for x, y in zip(base["legs"], test["legs"], strict=True)):
        raise ValueError("The measured starting positions differ.")
    one, two = (v["summary"] for v in (base, test))
    lines = [
        "| Measure | Original | Candidate |",
        "|:--|--:|--:|",
        f"| Goal difference | {one['goalDifference']:+} | {two['goalDifference']:+} |",
    ]
    for (title, (x, _)), (_, (y, _)) in zip(table(one), table(two), strict=True):
        lines.append(f"| {title} | {x} | {y} |")
    for key, label in hockey.NAMES.items():
        if a["solo"] and key == "passesPerMinute":
            continue
        x, y = [hockey.show(key, v["common"][0]["rates"][key]) for v in (one, two)]
        lines.append(f"| {label} (30 Hz) | {x} | {y} |")
    lines += ["", "| Start | Goal difference change | Forward control change |", "|:--|--:|--:|"]
    for p, q in zip(one["pairs"], two["pairs"], strict=True):
        delta = q["goals"][0] - q["goals"][1] - p["goals"][0] + p["goals"][1]
        time = (q["controlTicks"][0] - p["controlTicks"][0]) / 100
        lines.append(f"| {p['start']} {p['kind']} | {delta:+} | {time:+.2f} s |")
    if a["brains"][0] == b["brains"][0]:
        lines += ["", "Identical entry hashes. Any difference measures run-to-run variation."]
    if len(one["pairs"]) < 6 or a["frames"] < 900:
        lines += ["", "Short diagnostic comparison. Use a full set before judging performance."]
    return "\n".join(lines)
