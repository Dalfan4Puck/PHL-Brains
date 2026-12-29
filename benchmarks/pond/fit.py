"""Score or refit the stick and the contact on what was measured in the game.

    python -m benchmarks.pond.fit score [contact.json] [--check 1] [--tapes FOLDER] [--packs tempo-gather ...]
    python -m benchmarks.pond.fit fit local/contact.json [--start contact.json] [--gens 70] [--tapes FOLDER]

The stick table (examples/stick) is in the checkout. --tapes also uses the 100 Hz matches of examples/rink.py from FOLDER.
Rows with check=1, and starts D05-D06 of the tapes, are for one last look at something finished.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples import stick
from phl_brains.ctu.geometry import blade

from . import ice
from .bodies import AHEAD, FLOOR, LENGTH, OFF, TOP, bow

STEP = dict(P=.004, T=.001, ROUND=.002, CU=.004, MU=.08, GIVE=.07, GIVEZ=.06, GIVEL=.15, TWIST=.05, INERT=.4, BIAS=.1)
PACKS = "cradle-gather",                                                    # used next to the nine packs of rink.PACKS
DATA = {}


# ---------------------------------------------------------------- the measurements, one row per 10 ms

def rot(q, v):
    """Turn v by the quaternion x, y, z, w."""
    q, v = np.asarray(q, float), np.broadcast_to(np.asarray(v, float), (*np.shape(q)[:-1], 3))
    t = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def table(kind, check):
    """Trials of examples/stick: contact or holds."""
    a = stick.load(kind).astype(float)
    a = a[a[:, stick.COL["check"]] == check]
    get = lambda *k: a[:, [stick.COL[x] for x in k]]
    xyz = lambda k: get(*(k + c for c in "xyz"))
    d = {k: get(k)[:, 0] for k in ("episode", "tick", "hand", "touch", "body_hit", "fallen", "actual_roll", "actual_pitch", "actual_yaw")}
    d.update({k: xyz(name) for k, name in dict(body="body_", bodyv="body_v", bodyw="body_w", tip="blade_", puck="puck_", puckv="puck_v", puckw="puck_w").items()},
             bodyq=get(*("body_q" + c for c in "xyzw")), stickq=get(*("stick_q" + c for c in "xyzw")))
    return d


def tapes(folder, check, packs=None):
    """Both forwards of the recorded matches. A shift that repeats another one tick for tick counts once."""
    from examples import rink
    known = *rink.PACKS, *PACKS
    if packs and set(packs) - set(known):
        raise ValueError(f"Known packs: {', '.join(known)}")
    parts, seen = [], set()
    for pack in packs or known:
        for _, r, t in rink.readings(pack, Path(folder)):
            ticks = t["ticks"].astype(float)
            if r["check"] != check or hash(ticks.tobytes()) in seen:
                continue
            seen.add(hash(ticks.tobytes()))
            men = np.concatenate([np.concatenate([t["b"][0], t["extra"][0]], 1)[None], ticks[:, 19:619].reshape(-1, 10, 60)])
            puck, spin = np.concatenate([t["f"][:1, 4:10], ticks[:, 4:10]]), np.concatenate([t["spin"][:1], ticks[:, 12:19]])
            first = np.isin(np.arange(len(men)) - 1, (10 * np.arange(len(men)) + 1) // 3)       # the counters start again with every decision
            hits = men[:, :, 50:58] - np.where(first[:, None, None], 0, np.concatenate([men[:1], men[:-1]])[:, :, 50:58])
            hits[0] = 0
            for i in (0, 5):
                b, m = men[:, i], len(men)
                others = hits[:, :, 6:8].sum((1, 2)) + hits[:, [k for k in (0, 5, 4, 9) if k != i], 0].sum(1)
                parts.append(dict(episode=np.full(m, len(parts)), tick=np.arange(m), hand=b[:, 1], touch=hits[:, i, 0], body_hit=others, fallen=b[:, 3],
                                  actual_roll=b[:, 35], actual_pitch=b[:, 48], actual_yaw=b[:, 49], body=b[:, 4:7], bodyv=b[:, 11:14], bodyw=b[:, 14:17],
                                  tip=blade(b)[0], puck=puck[:, :3], puckv=puck[:, 3:], puckw=spin[:, 4:7], bodyq=b[:, 7:11], stickq=b[:, 25:29]))
    return join(parts)


def join(parts):
    out, first = [], 0
    for d in parts:
        out.append({**d, "episode": d["episode"] - d["episode"].min() + first})
        first = out[-1]["episode"].max() + 1
    return {k: np.concatenate([d[k] for d in out]) for k in out[0]}


def prepare(d, p):
    """Everything ice.Puck.step needs for every row, and what the spring remembers there: three places and the last blow."""
    q, w, back = d["bodyq"], np.array(p["SPRING"]), lambda a, i: np.concatenate([a[:1].repeat(i, 0), a[:-i]])
    pitch, yaw, roll = np.radians(d["actual_pitch"]), np.radians(d["actual_yaw"]), np.radians(12.5 * d["actual_roll"])
    aim = np.stack([LENGTH * np.cos(pitch) * np.sin(yaw) - OFF * d["hand"], TOP - LENGTH * np.sin(pitch), LENGTH * np.cos(pitch) * np.cos(yaw) + AHEAD], 1)
    M = np.stack([rot(q, e) for e in np.eye(3)], 1)                                                       # rows: right, up, front
    low = np.maximum(0, FLOOR - (aim * M[:, :, 1]).sum(1) - d["body"][:, 1])                               # an aim into the ice is lifted onto it
    aim += low[:, None] * M[:, :, 1]
    point = np.stack([np.cos(pitch) * np.sin(yaw), -np.sin(pitch), np.cos(pitch) * np.cos(yaw)], 1)
    point = np.einsum("nij,nj->ni", M, bow(np.einsum("nij,ni->nj", M, point)))
    pull = lambda a: a * w[3] + back(a, 1) * w[4] + back(a, 2) * w[5]
    before, turned = back(q, 1) * [-1, -1, -1, 1], back(d["bodyw"], 1)
    D = np.zeros((len(q), ice.DIM))
    D[:, :9], D[:, 9:12], D[:, 12:15], D[:, 24:27], D[:, 27] = M.reshape(-1, 9), d["body"], pull(aim), pull(point), roll
    D[:, 15:18] = rot(before, (d["bodyv"] - back(d["bodyv"], 1)) * 100)
    D[:, 18:21], D[:, 21:24] = rot(before, turned), rot(before, (d["bodyw"] - turned) * 100)
    face = rot(d["stickq"], np.stack([np.cos(roll), np.sin(roll), 0 * roll], -1))
    inside, shaft = q * [-1, -1, -1, 1], rot(d["stickq"], [0, 0, 1])
    y, z = rot(inside, d["tip"] - d["body"]), rot(inside, shaft)
    blow = d["puckv"] - back(d["puckv"], 1) * .997 + (d["puck"] - back(d["puck"], 1)) * 100 - d["puckv"]  # what the last blow gave the puck,
    blow *= (d["touch"] > 0)[:, None]                                                                     # in speed and in place,
    lay = ice.dot(blow, shaft)[:, None] * shaft                                                          # and took from the blade
    bend = p["TWIST"] * np.cross(np.cross(d["puck"] - d["tip"] + p["HANDLE"] * shaft, blow), shaft)
    took = p["GIVEZ"] * lay + p["GIVE"] * (blow - lay)
    past = np.stack([y, back(y, 1), back(y, 2), rot(inside, took), z, back(z, 1), back(z, 2), rot(inside, bend)], 1)
    return dict(d, D=D, past=past, pose=np.concatenate([d["tip"], face, shaft], 1))


# ---------------------------------------------------------------- the model on the same moments

def moments(d, ticks, near=.55):
    """Rows whose next step has a blow, or a puck close to the blade, with enough of the episode left and nobody else in it."""
    t = np.arange(len(d["tick"]) - ticks)
    t = t[(d["episode"][t + ticks] == d["episode"][t]) & (d["tick"][t] >= 4)]
    bad = np.cumsum(d["body_hit"] + d["fallen"])
    return t[(bad[t + ticks] == bad[t]) & ((ice.size(d["puck"][t] - d["tip"][t]) < near) | (d["touch"][t + 1] > 0))]


def roll(d, t, ticks, p):
    """From the true state at rows t the model runs alone, while the body and the aims follow the record."""
    puck = ice.Puck(d["puck"][t], d["puckv"][t], d["puckw"][t, 1], p)
    pose, past = d["pose"][t][:, None].copy(), d["past"][t][:, None].copy()
    out = puck.step(d["D"][t[:, None] + np.arange(1, ticks + 1)][:, None], pose, past, np.ones((len(t), 1)), rink=False)
    return out["path"], out["blades"][:, 0], out["impulse"][..., 0]


def score(d, p, name="", echo=True):
    """How the model does on the measured moments. Returns the shares and misses that the README quotes."""
    d = prepare(d, p)
    t = moments(d, 1)
    path, _, blow = roll(d, t, 1, p)
    touch, says = d["touch"][t + 1] > 0, blow[:, 0] > ice.FEEL
    miss, big = ice.size(path[:, 0, 3:6] - d["puckv"][t + 1]), ice.size(d["puckv"][t + 1] - d["puckv"][t] * .997)
    out = dict(right=np.mean(touch == says), missed=np.mean(~says[touch]), invented=np.mean(says[~touch]))
    lines = [f"{name}: one step, {len(t)} rows near the blade, {touch.sum()} with a blow. Yes or no right {out['right']:.1%}, "
             f"missed {out['missed']:.1%}, invented {out['invented']:.1%}"]
    for lo, hi in ((0, 1), (1, 3), (3, 8)):
        k = touch & (big >= lo) & (big < hi)
        lines.append(f"  blow {lo}-{hi} m/s, n={k.sum()}: puck speed off by {np.median(miss[k]):.2f} (size {np.median(big[k]):.2f})")
    for ticks in (10, 33, 60, 100):
        t = moments(d, ticks, .3)[::7]
        t = t[ice.size(d["puck"][t] - d["tip"][t]) < .3]
        path, tip, _ = roll(d, t, ticks, p)
        off = ice.size(path[:, -1, :3] - d["puck"][t + ticks])
        real, says = ice.size(d["puck"][t + ticks] - d["tip"][t + ticks]) < .88, ice.size(path[:, -1, :3] - tip[:, -1, :3]) < .88
        out[ticks] = dict(off=np.median(off), real=real.mean(), pond=says.mean(), same=np.mean(real == says), n=len(t))
        lines.append("  {} ms on, n={}: puck off by {:.3f} m, 9 in 10 {:.2f}. Still within 0.88 m of the blade: game {:.1%}, pond {:.1%}, same answer {:.1%}".format(
            10 * ticks, len(t), np.median(off), np.quantile(off, .9), real.mean(), says.mean(), np.mean(real == says)))
    if echo:
        print("\n".join(lines), flush=True)
    return out


# ---------------------------------------------------------------- the search, CMA-ES

def legal(x, base):
    p = dict(base, **{k: float(v) for k, v in zip(STEP, x)})
    p["ROUND"] = min(p["P"] - .005, max(.002, p["ROUND"]))
    return dict(p, INERT=max(.2, p["INERT"]), BIAS=min(1, max(0, p["BIAS"])), **{k: max(.001, p[k]) for k in ("T", "MU", "GIVE", "GIVEZ", "TWIST")})


def setup(folder, base):
    d = [table("contact", 0)] + ([table("holds", 0), tapes(folder, 0)] if folder else [])
    d, rng = prepare(join(d), base), np.random.default_rng(0)
    one = moments(d, 1)
    touch = d["touch"][one + 1] > 0
    hit = rng.permutation(one[touch])[:8000]
    DATA.update(d=d, base=base, one=np.r_[hit, rng.permutation(one[~touch])[:len(hit)]], many=[(n, rng.permutation(moments(d, n))[:m]) for n, m in ((8, 2500), (25, 2500), (50, 1500))])


def loss(x):
    """Mean miss of the puck's speed and the blade's speed after one step, and of the puck's place after 80, 250 and 500 ms."""
    d, p, t = DATA["d"], legal(x, DATA["base"]), DATA["one"]
    path, tip, _ = roll(d, t, 1, p)
    a = np.minimum(ice.size(path[:, 0, 3:6] - d["puckv"][t + 1]), 4).mean()
    b = np.minimum(ice.size(tip[:, 0, 9:12] - (d["tip"][t + 1] - d["tip"][t]) * 100), 4).mean()
    c = [np.minimum(ice.size(roll(d, t, n, p)[0][:, -1, :3] - d["puck"][t + n]), 1).mean() for n, t in DATA["many"]]
    return a + .3 * b + 4 * c[0] + 2 * c[1] + c[2]


def fit(out, base, folder=None, gens=70, processes=1, tries=12):
    m, s = np.array([base[k] for k in STEP], float), np.array(list(STEP.values()))
    n, mu = len(m), tries // 2
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    me = 1 / (w ** 2).sum()
    cs, cc, c1 = (me + 2) / (n + me + 5), 4 / (n + 4), 2 / ((n + 1.3) ** 2 + me)
    cm, chi = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me)), np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    C, ps, pc, sig, best, began = np.eye(n), np.zeros(n), np.zeros(n), 1., np.inf, time.time()
    rng = np.random.default_rng(1)
    with ProcessPoolExecutor(processes, initializer=setup, initargs=(folder, base)) as pool:
        for g in range(gens):
            L = np.linalg.cholesky(C + 1e-10 * np.eye(n))
            y = rng.normal(size=(tries, n)) @ L.T
            r = list(pool.map(loss, m + sig * y * s))
            o = np.argsort(r)
            if r[o[0]] < best:
                best = r[o[0]]
                Path(out).write_text(json.dumps(legal(m + sig * y[o[0]] * s, base), indent=1), encoding="utf-8")
            y = y[o[:mu]]
            step = w @ y
            m = m + sig * step * s
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * np.linalg.solve(L, step)
            sig *= np.exp(cs / (1 + cs) * (np.linalg.norm(ps) / chi - 1))
            pc = (1 - cc) * pc + np.sqrt(cc * (2 - cc) * me) * step
            C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (y.T * w) @ y
            if g % 10 == 0 or g == gens - 1:
                print(f"{g} {time.time() - began:.0f} s, best {best:.4f}, step {sig:.3f}", flush=True)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=["score", "fit"])
    ask.add_argument("file", nargs="?")
    ask.add_argument("--start")
    ask.add_argument("--tapes", help="Folder with the packs of examples/rink.py")
    ask.add_argument("--packs", nargs="*", help="Score only these packs, by name")
    ask.add_argument("--check", type=int, default=0)
    ask.add_argument("--gens", type=int, default=70)
    ask.add_argument("--processes", type=int, default=1)
    a = ask.parse_args()
    if a.what == "fit":
        return fit(a.file, ice.load(a.start), a.tapes, a.gens, a.processes)
    p = ice.load(a.file)
    for name in ("contact", "holds"):
        score(table(name, a.check), p, name)
    if a.tapes:
        score(tapes(a.tapes, a.check, a.packs), p, "matches")


if __name__ == "__main__":
    main()
