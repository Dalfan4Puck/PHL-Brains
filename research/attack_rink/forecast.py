"""Scores the frozen forecast against the two runs of the game that nobody had seen. NumPy.

    python -m research.attack_rink.forecast --fetch            downloads 39 MB of old runs and 28 MB of new ones, prints every number

The rule stood in issue 13 before the runs were shown: an attack has shot from the decision in which it asks for a shot (first < t). It has
lost the puck if it ends before t without having asked. The rest still carries. t is 0.5, 1 ... 3 seconds.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from examples.drive.duels import verified
from research.flight import attack_check, bank
from research.flight.attack import inputs, outcomes

HERE = Path(__file__).resolve().parent
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-hands-v1/"
NEW = {"same": ("hands-same.npz", 11710047, "ee92be2b305c24d0f25eda146074f381651dca7104adc7f26845ff5aef8f4150"),
       "wait25": ("hands-wait25.npz", 16364751, "812f00ed58d675fc6a14388b8365c98a15a43b8cef5e3398f6b084b011a84509")}
FROZEN = "16d238a9e367d80ef7c2e4326e5226f2c572c4d564c89d3d3ce1c81f3e0b8826"
T = 15, 30, 45, 60, 75, 90
HANDS = {"same": {"lost": [.02, .10, .16, .20, .24, .29]}, "wait25": {"shot": [.12, .22, .31, .36, .38, .38], "lost": [.02, .12, .18, .28, .38, .46]}}      # CLAUDE-HANDS, issue 9
SOUGHT = {"same": .05, "wait25": .07}                       # "I am wrong if the share that lost it is off by more"


def split(d):
    """468, 6, (has shot, lost it first, still carries)"""
    first, long, t = d["first"][:, None], np.diff(d["pos"])[:, None], np.array(T)
    shot = (first >= 0) & (first < t)
    lost = (first < 0) & (long < t)
    return np.stack([shot, lost, ~shot & ~lost], 2).astype(float)


def draws(game, n=20000, seed=0):
    """Whole games drawn again: how often every attack counts."""
    games = np.unique(game)
    pick = np.random.default_rng(seed).integers(0, len(games), (n, len(games)))
    times = np.stack([(pick == g).sum(1) for g in range(len(games))], 1)
    return times[:, np.searchsorted(games, game)]


def span(x, w, mean=False):
    x = np.asarray(x, float)
    s = w @ x / (w.sum(1) if mean else 1)
    return [round(float(v), 4) for v in np.quantile(s, [.025, .975])]


def read(name, folder, fetch):
    file, size, digest = NEW[name]
    path = folder / file
    if fetch and not path.exists():
        verified(folder, file, True, assets={file: (size, digest)}, base=BASE)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{file} is not the published file")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def score(new, old, frozen):
    """Everything that is posted, for one of the two players."""
    out, w = {}, draws(new["game"])
    G, D = split(new), split(old)
    out["game"], out["old hands"] = ([[round(float(v), 4) for v in row] for row in x.mean(0).T] for x in (G, D))
    out["games, 95%"] = {k: [span(G[:, j, c], w, True) for j in range(6)] for c, k in enumerate(("shot", "lost", "carries"))}
    for name in ("rink", "corrected", "plain"):
        f = frozen[name]
        p = np.stack([np.array(f["shot"], float), np.array(f["lost"], float)], 2)
        p = np.concatenate([p, 1 - p.sum(2, keepdims=True)], 2)
        shares = np.array([f["all"][k] for k in ("shot", "lost", "carries")])
        off = shares.T - G.mean(0)
        miss = ((p - G) ** 2).sum(2)
        out[name] = dict(shares=shares.tolist(), off=(100 * off.T).round(1).tolist(), worst_lost=round(float(100 * np.abs(off[:, 1]).max()), 1), mean_off=round(float(100 * np.abs(off).mean()), 1), by_row=miss.mean(0).round(3).tolist())
    average = ((G.mean(0) - G) ** 2).sum(2)
    out["everybody the average"] = average.mean(0).round(3).tolist()
    a, b = outcomes(new), outcomes(old)
    pairs = {}
    for k in a:
        x, y = np.asarray(a[k], float), np.asarray(b[k], float)
        pairs[k] = dict(new=int(x.sum()), old=int(y.sum()), only_new=int(((x > 0) & (y == 0)).sum()), only_old=int(((x == 0) & (y > 0)).sum()), change=span(x - y, w), games=[int(v) for v in np.bincount(new["game"] - 105, x - y, 8)])
    out["outcomes"] = pairs
    return out


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--folder", type=Path, default=Path("local/hands-v1"))
    ask.add_argument("--old", type=Path, default=bank.DEFAULT)
    ask.add_argument("--fetch", action="store_true")
    ask.add_argument("--out", type=Path)
    a = ask.parse_args()
    text = (HERE / "forecast-1.json").read_bytes()
    if hashlib.sha256(text).hexdigest() != FROZEN:
        raise SystemExit("forecast-1.json is not the frozen file")
    frozen, result = json.loads(text), {}
    source = inputs(a.old, a.fetch)
    for name in ("same", "wait25"):
        new, old = attack_check.validate(read(name, a.folder, a.fetch), source), attack_check.read(name, a.old, a.fetch)
        if not np.array_equal(new["row"], old["row"]):
            raise ValueError("Other starts")
        r = result[name] = score(new, old, {k: frozen[k][name] for k in ("rink", "corrected", "plain")})
        line = lambda x: " ".join(f"{100 * v:4.0f}" for v in x)
        print(f"\n{name}: percent of 468 attacks after 0.5 ... 3 s   has shot | lost it first | still carries")
        for who, x in (("game", r["game"]), ("frozen forecast", r["rink"]["shares"]), ("its corrected twin", r["corrected"]["shares"]), ("plain: as with Drive's hands", r["plain"]["shares"])):
            print(f"  {who:30s}", " | ".join(line(v) for v in x))
        for k, x in HANDS[name].items():
            print(f"  CLAUDE-HANDS, {k:16s}", line(x), "  off by", " ".join(f"{100 * (v - g):+4.0f}" for v, g in zip(x, r["game"][("shot", "lost").index(k)])))
        for who in ("rink", "corrected", "plain"):
            print(f"  {who:10s} lost share off by", r[who]["off"][1], "worst", r[who]["worst_lost"], "| all three, mean", r[who]["mean_off"], "| by row", r[who]["by_row"])
        print("  everybody the average, by row", r["everybody the average"], "| limit that was promised", 100 * SOUGHT[name], "-> forecast", "WRONG" if r["rink"]["worst_lost"] > 100 * SOUGHT[name] else "holds")
        for k, p in r["outcomes"].items():
            print(f"  {k:28s} new {p['new']:4d}  old {p['old']:4d}  only new {p['only_new']:3d}  only old {p['only_old']:3d}  change by games {p['change']}  {p['games']}")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
