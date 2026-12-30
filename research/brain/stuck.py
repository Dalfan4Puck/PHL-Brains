"""Starts with a man stuck at the net or at the boards, from our own matches.

People hardly ever get stuck with the puck. Our forwards do it all the time, and a brain has to learn the way out. So these starts
come from the recordings of 22 series of 1v1 (research/last_ten_metres/bots.py). The two skaters, the goalies and the puck are as
in the match, a third of a second after the puck stopped. The other six men come from a moment of people's play with the puck at
nearly the same place. For a 1v1 or a 1v0 they are left out again. Shifts from the openings D01 and D02 are never used: they are
kept for exams.

    python -m research.brain.stuck --folder RECORDINGS       once: writes stuck.npz next to this file. starts.py adds it by itself

    starts("2v2", 1000, kind="stuck")                         at a net
    starts("4v1", 1000, kind="jammed")                        at the boards
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research.brain import starts as lib

FILE = Path(__file__).resolve().parent / "stuck.npz"
FIRST, SINCE, AGAIN, OTHERS = 1001, 8, 30, 3        # number of the first series, ticks since he is stuck, ticks to the next moment, casts
KEPT = "D01", "D02"


def moments(name, folder):
    """Every moment of a series in which a man has been stuck for a quarter of a second, and one more for every further second."""
    from research.last_ten_metres import bots
    for j, _, start, clip in bots.shifts(name, folder):
        if start in KEPT:
            continue
        puck, body, flag, on = clip["puck"].astype("f4"), clip["body"].astype("f4"), clip["flag"], clip["on"]
        body[:, ~on, 0] = body[:, ~on, 7] = 60                      # nobody there
        fits, side, play, who = lib.situations(puck, body)
        for kind in ("stuck", "jammed"):
            held = fits[:, lib.KINDS.index(kind)].astype(int)
            edge = np.flatnonzero(np.diff(np.r_[0, held, 0]))
            for a, b in zip(edge[::2], edge[1::2]):
                for t in range(max(a + SINCE, lib.HZ + 4), min(b, len(puck) - lib.HZ // 2), AGAIN):
                    now = [t, t - lib.AGO]
                    yield dict(kind=kind, puck=puck[now], body=body[now], flag=flag[now], hand=clip["hand"], fits=fits[t], side=side[t],
                               play=play[t], who=who[t], tick=1000 * j + t)


def cast(m, d, rng, tries=300):
    """The other six men: a moment of people with the puck at the same place, without the man of each side who was nearest to it."""
    x, z = m["puck"][0, [0, 2]]
    at = d["puck"][:, 0] / lib.SCALE["puck"]
    away = np.hypot(np.abs(at[:, 0]) - abs(x), np.abs(at[:, 2]) - abs(z)) + 99 * ~np.isin(d["game"], lib.LEARN)
    close = np.argpartition(away, tries)[:tries]
    for row in rng.permutation(close):
        s = lib.states(d, np.array([row]))
        play = d["play"][row]
        if s["puck"][0, 2] * z < 0:
            s, play = lib.turned(s), np.r_[play[4:], play[:4]]
        if s["puck"][0, 0] * x < 0:
            s = lib.mirrored(s)
        gap = np.hypot(s["body"][0, :, 0] - s["puck"][0, 0], s["body"][0, :, 1] - s["puck"][0, 2])
        ours = gap[:4].argmin(), 5 + gap[5:9].argmin()              # their places go to the two men of the match
        body, flag = np.stack((s["body"][0], s["body3"][0])), np.stack((s["flag"][0], s["flag3"][0]))
        hand, who, playing = s["hand"][0].copy(), -1, np.insert(play, [4, 8], False)
        for i, k in zip((*ours, 4, 9), (0, 5, 4, 9)):
            body[:, i], flag[:, i], hand[i] = m["body"][:, k], m["flag"][:, k], m["hand"][k]
            who = i if m["who"] == k else who
        playing[list(ours)] = m["play"][[0, 4]]
        place = body[0, :, :2]
        apart = np.linalg.norm(place[:, None] - place[None], axis=2) + 99 * np.eye(10)
        rest = np.isin(np.arange(10), ours, invert=True)
        if apart.min() > .9 and np.hypot(place[rest, 0] - x, place[rest, 1] - z).min() > 2:
            yield dict(puck=lib.pack("puck", m["puck"]), body=lib.pack("body", body), flag=flag.astype("i1"), hand=hand.astype("i1"), fits=m["fits"],
                       kind=np.int8(lib.KINDS.index(m["kind"])), jobs=s["roles"][0].astype("i1"), side=np.int8(m["side"]), play=playing[lib.SKATERS],
                       who=np.int8(who), even=False, tick=np.int32(m["tick"]))


def write(recordings, folder=lib.DEFAULT, series=None, out=FILE, seed=0):
    from itertools import islice
    from research.last_ten_metres import bots
    d, rng, rows = lib.library(folder), np.random.default_rng(seed), []
    for i, name in enumerate(bots.DUELS):
        if series and name not in series:
            continue
        found = list(moments(name, recordings))
        rows += [dict(q, game=np.int16(FIRST + i)) for m in found for q in islice(cast(m, d, rng), OTHERS)]
        print(f"{name}: {sum(m['kind'] == 'stuck' for m in found)} at a net, {sum(m['kind'] == 'jammed' for m in found)} at the boards", flush=True)
    np.savez_compressed(out, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(f"{len(rows)} starts, {Path(out).stat().st_size} bytes")


if __name__ == "__main__":
    p = ArgumentParser(description="Starts with a man stuck at the net or at the boards")
    p.add_argument("--folder", type=Path, required=True, help="the recordings, see research/last_ten_metres/bots.py")
    p.add_argument("--library", type=Path, default=lib.DEFAULT, help="the library of starts.py")
    args = p.parse_args()
    write(args.folder, args.library)
