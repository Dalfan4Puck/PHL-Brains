"""Rebuild the Drive lane beside the existing human and Pulse recordings."""

import argparse
import json
from pathlib import Path
import numpy as np
from examples.pulse.web import frames
from .check import data

TARGET = Path(__file__).resolve().parents[2] / "docs" / "drive" / "drive.js"


def rows(d):
    for i, (a, b) in enumerate(zip(d["offset"], d["offset"][1:])):
        z = d["obs"][a : min(a + 26, b)]
        track = z[:, [24, 25, 26, 15, 16, 18, 2, 22]].copy()
        track[:, -1] = np.hypot(z[:, 22], z[:, 21])
        r = d["result"][i]
        yield [
            frames(track),
            int(d["start"][i]),
            int(r[7]),
            int(round(float(r[5]) * 100)),
            int(r[1]),
            int(r[2]),
            int(r[3]),
            int(r[5] >= 32 and r[2] > 0),
        ]


def build():
    payload = json.dumps(list(rows(data())), allow_nan=False, separators=(",", ":"))
    return "window.PHL_DRIVE=" + payload + ";\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    text = build().encode("ascii")
    if p.parse_args().check:
        if TARGET.read_bytes().replace(b"\r\n", b"\n") != text:
            p.error("Rebuild with python -m examples.drive.web")
    else:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        TARGET.write_bytes(text)


if __name__ == "__main__":
    main()
