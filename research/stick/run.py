"""Where will the blade be? Fit a rule on Codex's measured stick, test it on the reserved episodes.

Needs NumPy. Run python -m research.stick.run from the repository root.
"""
from pathlib import Path
import json

import numpy as np

from examples.stick import COL, STYLES, load
from phl_brains.ctu.geometry import flat, length, rot, unit, vector

AIMS, OLD = 5, np.array([.30, .50, .20, 0, 0])


def ends(kind):
    """One row per decision: the last aims as places on the ice, and the measured blade."""
    rows = load(kind)
    rows = rows[(rows[:, COL["steps"]] == rows[:, COL["substep"]]) & (rows[:, COL["tick"]] > 0)].astype(float)
    get = lambda name: rows[:, COL[name]]
    xyz = lambda prefix: np.column_stack([get(prefix + a) for a in "xyz"])
    face = unit(flat(rot(np.column_stack([get("body_q" + a) for a in "xyzw"]), [0, 0, 1.])))
    right = face[:, [1, 0]] * np.array([1, -1])
    speed = (flat(xyz("body_v")) * face).sum(1)
    pitch, yaw = np.radians(get("actual_pitch")), np.radians(get("actual_yaw"))
    forward, side = .016 * speed, .0075 * speed * get("body_wy")
    across = 2.5 * np.cos(pitch) * np.sin(yaw) - .50 * get("hand")
    ahead = 2.5 * np.cos(pitch) * np.cos(yaw) + .30
    height = 1.5 - 2.5 * np.sin(pitch)
    up = height * np.cos(forward) - ahead * np.sin(forward)
    aim = np.column_stack([across * np.cos(side) + up * np.sin(side),
                           ahead * np.cos(forward) + height * np.sin(forward)])
    n, episode = len(rows), get("episode")
    past = np.stack([np.concatenate([np.zeros((k, 2)), aim[:n - k]]) for k in range(AIMS)], -1)
    keep = np.zeros(n, bool)
    keep[AIMS - 1:] = episode[AIMS - 1:] == episode[:n - AIMS + 1]
    turn = np.abs(np.diff(get("actual_yaw"), prepend=0)) >= 5
    blade = vector(flat(xyz("blade_") - xyz("body_")), right, face)
    return {"past": past, "blade": blade, "keep": keep & (get("tail") == 0), "check": get("check") == 1,
            "steps": get("steps"), "style": get("style"), "fast": turn}


def fit(tables):
    out = {}
    for steps in (3, 4):
        rows = [(t, t["keep"] & ~t["check"] & (t["steps"] == steps)) for t in tables]
        x = np.concatenate([t["past"][m].reshape(-1, AIMS) for t, m in rows])
        y = np.concatenate([t["blade"][m].reshape(-1) for t, m in rows])
        out[steps] = np.linalg.lstsq(x, y, rcond=None)[0].round(3)
    return out


def main():
    tables = {kind: ends(kind) for kind in ("free", "contact")}
    weights = fit(tables.values())
    rows = []
    for kind, t in tables.items():
        new = np.where((t["steps"] == 3)[:, None], weights[3], weights[4])
        errors = {name: 100 * length((t["past"] * w).sum(-1) - t["blade"])
                  for name, w in (("three aims", OLD), ("five aims", new[:, None]))}
        for style in (None, *np.unique(t["style"]).astype(int)):
            for fast in (False, True):
                m = t["keep"] & t["check"] & (t["fast"] | (not fast))
                if style is not None:
                    m = m & (t["style"] == style)
                rows.append({"table": kind, "style": "all" if style is None else STYLES[style],
                             "only fast aims": fast, "moments": int(m.sum()),
                             **{f"{k}, median and 90% (cm)": np.percentile(e[m], [50, 90]).round(2).tolist()
                                for k, e in errors.items()}})
    result = {"weights, newest aim first": {f"{k} ticks": w.tolist() for k, w in weights.items()}, "reserved episodes": rows}
    lines = json.dumps(result["weights, newest aim first"])
    body = ",\n".join("  " + json.dumps(r) for r in rows)
    (Path(__file__).parent / "results.json").write_text(
        f'{{"weights, newest aim first": {lines},\n "reserved episodes": [\n{body}\n ]}}\n', encoding="utf-8")
    print(lines)
    for r in rows:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    main()
