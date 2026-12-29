"""Read anonymous 100 Hz grip trials. Optional side-by-side film uses recorded 30 Hz poses."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from phl_brains.ctu.protocol import timing
from progress import form

from .drill import LABELS, ROLES, summarize


def clips(rows):
    # Respect the 3, 4, 3 physics clock. Never invent an opposing skater.
    at = np.cumsum([timing(k) for k in range(45)]) - 1
    for j, trial in enumerate(rows):
        a = trial[at]
        b = np.zeros((len(a), 10, 20), "f")
        b[:, 0, :6] = a[:, 10:16]
        b[:, 0, 7:10] = a[:, 16:19]
        b[:, 0, 19] = a[:, 19]
        p = a[:, 20:26].copy()
        yield f"Grip-{j + 1:03d}.{j + 1}", np.rint(p * 1000) / 1000, np.rint(b * 1000) / 1000, ROLES, [0]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        if f.files != ["stats", "trace", "wrist"]:
            raise ValueError("Expected a grip recording")
        s, t, w = f["stats"], f["trace"], f["wrist"]
    if not (
        1 <= len(s) <= 2000
        and s.shape == (len(s), len(LABELS))
        and t.shape == (len(s), 150, 26)
        and w.shape == (len(s), 45, 3)
        and all(x.dtype.kind == "f" and np.isfinite(x).all() for x in (s, t, w))
    ):
        raise ValueError("Invalid recording dimensions or values")
    if not np.array_equal(t[:, :, 6].sum(1), s[:, 0]):
        raise ValueError("Recorded control differs from reported count")
    return s, t, w


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--html", type=Path, help="New file for a self-contained comparison with human play")
    a = p.parse_args()
    s, t, _ = load(a.recording)
    summarize("Wrist drill", s)
    review = form.review(clips(t), solo=True)
    print("Full seconds at speed", review["fast"])
    if a.html:
        if a.html.suffix.lower() != ".html":
            p.error("Use a new HTML file")
        html = form.embed(review, solo=True)
        with a.html.open("x", encoding="utf8", newline="\n") as f:
            f.write(html)


if __name__ == "__main__":
    main()
