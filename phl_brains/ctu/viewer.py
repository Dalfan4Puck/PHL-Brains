"""Render a self-contained tactical replay from measured positions."""

import json
from pathlib import Path


def render(doc, movies):
    if len(movies) != len(doc["legs"]) or any(
        len(f) != leg["frames"] + 1 for f, leg in zip(movies, doc["legs"])
    ):
        raise ValueError("Replay length does not match the shift.")
    template = Path(__file__).with_name("match.html").read_text(encoding="utf8")
    # Keep HTML and user-supplied names out of the script context.
    payload = json.dumps(
        dict(doc, movies=movies), separators=(",", ":"), allow_nan=False, sort_keys=True, ensure_ascii=True
    ).replace("<", "\\u003c")
    return template.replace("__MATCH_DATA__", payload).encode("utf8")
