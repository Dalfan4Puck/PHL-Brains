"""Build the offline visual comparison. Publish only measured motion and drill results."""

from pathlib import Path
import argparse
import json
import numpy as np
from .approach import data

TARGET = Path(__file__).resolve().parents[2] / "docs" / "approach" / "plays.js"


def frames(track):
    return np.rint(track.astype(float) * 1000).astype(int).tolist()


def rows(d):
    for i, game in enumerate(d["game"]):
        lanes = [[frames(d["human"][i])]]
        for j in range(2):
            r = d["results"][i, j]
            count = int(d["length"][i, j])
            first = int(d["details"][i, j, 0])
            lanes.append(
                [
                    frames(d["bot"][i, j, :count]),
                    first,
                    int(r[7]),
                    int(round(float(r[5]) * 100)),
                    int(r[1]),
                    int(r[2]),
                    int(r[3]),
                    int(r[5] >= 32 and r[2] > 0),
                ]
            )
        dist = np.hypot(d["puck"][i, 0], 40.25924 - d["puck"][i, 2])
        yield [int(game), int(d["frontal"][i]), int(round(float(dist) * 10)), int(d["body"][i, 1]), lanes]


def build():
    payload = json.dumps(list(rows(data())), allow_nan=False, separators=(",", ":"))
    return "window.PHL_APPROACH=" + payload + ";\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if TARGET.read_bytes().replace(b"\r\n", b"\n") != build().encode("ascii"):
            p.error("Rebuild the motion file with python -m examples.pulse.web")
    else:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        TARGET.write_bytes(build().encode("ascii"))


if __name__ == "__main__":
    main()
