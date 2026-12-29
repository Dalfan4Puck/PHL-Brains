"""Which recorded decisions would the new forward actually change?

Read an original local match directory with saved observations. Uses the original
observations and new memory for each player. No simulation or network access.
"""

import gzip
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from phl_brains import review
from phl_brains.ctu import cli, compare, series


def changes(folder, previous, proposed):
    doc = compare.read(folder)
    s = doc["spec"]
    if not s["traces"] or s["brains"][0] != previous.digest:
        raise ValueError("Use the original first entry and saved observations.")
    for j, leg in enumerate(doc["legs"]):
        if s["solo"] and j % 2:
            continue
        color = "blue" if j % 2 else "red"
        proof = series.load_receipt(folder, s, j)
        if proof["result"] != leg:
            raise ValueError("Original recording differs from its receipt.")
        with gzip.open(folder / proof["directory"] / (color + ".jsonl.gz"), "rb") as stream:
            result = review.compare(previous, proposed, stream)
        if result["ticks"] != leg["frames"]:
            raise ValueError("Unexpected input count.")
        yield dict(
            start=leg["start"],
            side=color,
            frames=leg["frames"],
            altered=result["changed"],
            first=result["events"][0]["tick"] if result["events"] else None,
            controls={k: v for k, v in result["counts"].items() if v},
        )


def report(rows):
    total, changed, turns = 0, 0, 0
    starts = set()
    counts = Counter()
    lines = [
        "| Start | Color | Changed / observed | First | Control counts |",
        "|:--|:--|--:|--:|:--|",
    ]
    for r in rows:
        turns += 1
        total += r["frames"]
        changed += r["altered"]
        counts.update(r["controls"])
        tag = "—"
        if r["first"] is not None:
            tag = f"{r['first'] / 30:.2f} s"
            starts.add(r["start"])
        labels = ", ".join(f"{k} {v}" for k, v in sorted(r["controls"].items())) or "—"
        lines.append(f"| {r['start']} | {r['side']} | {r['altered']} / {r['frames']} | {tag} | {labels} |")
    header = f"{changed:,} of {total:,} decisions differ over {turns} shifts. Changed starts · {', '.join(sorted(starts)) or 'none'}."
    labels = ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())) or "None"
    return "\n".join(
        [
            header,
            "",
            *lines,
            "",
            f"Changed controls · {labels}",
            "",
            "A decision can change multiple controls. First refers to observation time at 30 Hz. "
            "All decisions use the recorded state. Run the new entry on the ice to measure the consequences.",
        ]
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("original_run", type=Path)
    p.add_argument("original_entry")
    p.add_argument("new_entry")
    args = p.parse_args()
    try:
        print(report(changes(args.original_run, cli.entry(args.original_entry), cli.entry(args.new_entry))))
    except (OSError, ValueError, EOFError, KeyError, TypeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
