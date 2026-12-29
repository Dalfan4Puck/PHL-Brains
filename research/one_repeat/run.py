"""Find starts that were played twice with the same setup and compare the films.

Standard library only. Run python -m research.one_repeat.run from the repository root.
"""
from itertools import combinations
from math import hypot
from pathlib import Path
import gzip
import json

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "progress" / "runs"
FIXED = ("game", "ctu", "tuner", "engine", "weights", "layout", "runner", "environment",
         "openings", "mode", "human", "brains")
COLORS = ("first listed brain is red", "first listed brain is blue")


def shifts():
    """Every published shift with the setup that produced it."""
    for path in sorted(RUNS.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        films = json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))
        setup = {k: doc["spec"][k] for k in FIXED}
        for i, (leg, film) in enumerate(zip(doc["legs"], films, strict=True)):
            yield dict(run=path.stem, leg=i, start=leg["start"], pose=leg["pose"], initial=leg["initial"],
                       side=i % 2, setup=setup, goal=leg["goal"], film=film)


def compare(a, b):
    """Film rows are whole centimetres. Values 0 and 2 are the puck across and along the rink."""
    n = min(len(a["film"]), len(b["film"]))
    split = next((t for t in range(n) if a["film"][t] != b["film"][t]), None)
    apart = [hypot(x[0] - y[0], x[2] - y[2]) / 100 for x, y in zip(a["film"][:n], b["film"][:n])]
    return dict(start=a["start"], sides=COLORS[a["side"]], runs=[a["run"], b["run"]],
                frames_compared=n - 1,
                first_different_frame=split, first_different_second=split and round(split / 30, 2),
                puck_apart_at_end_m=round(apart[-1], 2),
                seconds_until_pucks_are_1_m_apart=next(
                    (round(t / 30, 2) for t, d in enumerate(apart) if d >= 1), None))


def main():
    rows = [compare(a, b) for a, b in combinations(shifts(), 2)
            if a["pose"] == b["pose"] and a["side"] == b["side"] and a["setup"] == b["setup"]
            and a["initial"] == b["initial"]]
    lines = ",\n".join(" " + json.dumps(row) for row in rows)
    (HERE / "results.json").write_text("[\n" + lines + "\n]\n", encoding="utf-8")
    split = [r for r in rows if r["first_different_frame"] is not None]
    print(f"{len(rows)} repeated shifts, {len(split)} split")
    for r in split:
        print(f"{r['start']}, {r['sides']}: after {r['first_different_second']} s, "
              f"pucks {r['puck_apart_at_end_m']} m apart at the end ({' and '.join(r['runs'])})")


if __name__ == "__main__":
    main()
