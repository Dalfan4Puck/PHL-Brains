"""Build display-only rounded numbers from the verified shot recordings."""
import json

from pathlib import Path
from .film import local, load, recordings, NAMES, clip


def clips():
    import numpy as np

    data = recordings()
    obs = load()["obs"][data["ids"]]
    for i, o in enumerate(obs):
        shots = []
        for k, key in enumerate(NAMES):
            raw = clip(data, key, i)
            v = local(raw)
            y = data["outcomes"][k, i]
            t = int(y[7])
            face = "None"
            if t > 0:
                if raw[t, 21] > 0:
                    face = "Backhand"
                elif raw[t, 22] > 0:
                    face = "Forehand"
                else:
                    face = "Edge"
            r = np.column_stack((v, np.linalg.norm(raw[:, 16:19], axis=1)))
            shots.append(dict(
                shot=bool(y[1]), on=bool(y[2]), placed=bool(y[3]), corner=bool(y[4]),
                speed=round(float(y[5]), 3), tick=t, face=face, fast=bool(y[2] and y[5] >= 32),
                x=round(float(y[8]), 3), y=round(float(y[9]), 3),
                frames=np.rint(r * 1000).astype(int).tolist()
            ))
        yield dict(index=i, distance=round(float(o[32]), 3), speed=round(float(o[4]), 2),
                   hand=int(o[10]), shots=shots)


def build():
    return "window.PHL_SHOTS=" + json.dumps(list(clips()),separators=(",", ":"), allow_nan=False) + ";\n"


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[2] / "docs" / "release" / "tapes.js"
    dest.write_text(build(), encoding="ascii", newline="\n")
