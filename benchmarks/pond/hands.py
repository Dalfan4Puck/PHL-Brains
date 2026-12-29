"""Busy hands: the pond against 128 recorded solo attempts at pulling the puck across (examples/hands).

    python -m benchmarks.pond.hands            replay the recorded wrists, hold the wrists still, let the brain play live

The recording starts one step after the launch. The launch itself comes from the seed of the drill, and the first
recorded step checks it. No number of the pond was fitted to these attempts, but they showed us two faults that we then
measured on other tapes and mended, so they are no longer a blind check.
"""
import argparse
from pathlib import Path

import numpy as np

from phl_brains import CONTROLS, compile_brain
from phl_brains.ctu import skater
from phl_brains.ctu.protocol import timing
from research.more_starts.rebuild import quaternion

from . import bodies, ice

ROOT = Path(__file__).resolve().parents[2]
ROLES = np.array([1] + [0] * 9)
SEED, KEYS = 9507, np.array([0, 1, 0, 0, 0] + [0] * 7, float)                    # straight ahead, no sprint


def recording():
    with np.load(ROOT / "examples/hands/tempo.npz", allow_pickle=False) as f:
        t, wrist = f["trace"].astype(float), f["wrist"].astype(float)
    return dict(held=t[:, :, 6] > 0, body=t[:, :, 10:12], bodyv=t[:, :, 12:14], front=t[:, :, 14:16], tip=t[:, :, 16:19], puck=t[:, :, 20:23],
                puckv=t[:, :, 23:26], tap=(t[:, :, 8] + t[:, :, 9]) > 0), wrist


def launch(j, seen):
    """Attempt j before its first step: the skater, and place and speed of the puck. The random draws are those of the drill."""
    rng, side, hand = np.random.default_rng([SEED, j]), -1 if j % 4 < 2 else 1, 1 - 2 * (j % 2)
    v, pitch = rng.uniform(5.7, 7.8), rng.uniform(37, 50)
    yaw = -rng.uniform(5, 21) if side < 0 else rng.uniform(31, 52)
    notch = int(rng.choice([-2, -1, 0, 1, 2]))
    stamina, gap, closing, ahead = rng.uniform(.4, 1), rng.uniform(.17, .25), rng.uniform(0, .9), rng.uniform(-.65, .85)
    b, yaw_body = np.zeros(48), np.arctan2(*seen["front"][j, 0])
    place = seen["body"][j, 0] - .01 * seen["bodyv"][j, 0]
    b[0], b[1], b[4:7], b[8], b[10] = 1, hand, (place[0], .034, place[1]), np.sin(yaw_body / 2), np.cos(yaw_body / 2)
    b[13], b[31], b[17], b[35] = v, v, stamina, hand * notch
    # the stick at rest at its aim
    aim, centre = np.array([pitch, yaw * hand]), b[4:7]
    man = bodies.Body.__new__(bodies.Body)
    man.hand, man.keeper, man.slide, man.roll = hand, False, 0, hand * notch
    M = man.axes(yaw_body, 0, 0)
    tip, shaft = man.target(*aim, M, centre)
    tip, man.wood = tip @ M + centre, bodies.carve(shaft @ M)
    face = man.face()
    b[22:25], b[25:29] = tip - .118 * man.wood[:, 1] - 1.328 * man.wood[:, 2], quaternion(man.wood[None])[0]
    toward = face * hand * -side * [1, 0, 1]
    toward /= np.linalg.norm(toward)
    x = seen["puck"][j, 0] - .01 * seen["puckv"][j, 0]
    return bodies.Body(b, aim), x, np.array([0, 0, v]) - toward * closing + [0, 0, ahead], (tip + toward * gap) * [1, 0, 1] + [0, .076, 0]


def play(seen, hands, noise=0):
    """All attempts side by side. hands(k, i, man, puck) gives roll, pitch and yaw of attempt i for decision k."""
    men, x, v, _ = zip(*(launch(j, seen) for j in range(len(seen["puck"]))))
    params, n = ice.load(), len(men)
    params["NOISE"] = params["NOISE"] if noise else [0, 0]
    puck = ice.Puck(x, v, params=params, noise=ice.Noise(range(n)))
    pose, past = (np.array([getattr(m, k) for m in men])[:, None] for k in ("pose", "past"))
    parts = []
    for k in range(45):
        steps, old = timing(k), np.array([[m.vx, m.vz] for m in men])
        for i, m in enumerate(men):
            m.move(KEYS, np.tile(hands(k, i, m, puck), (steps, 1)), steps)
        D = np.array([m.plan(np.array(params["SPRING"])) for m in men])
        out = puck.step(D[:, None], pose, past, np.ones((n, 1)), rink=False)
        for i, m in enumerate(men):
            m.settle(out["blades"][i, 0], past[i, 0].copy())
        s, new = np.arange(1, steps + 1)[:, None] / steps, np.array([[m.vx, m.vz] for m in men])
        parts.append(dict(body=D[:, :, [9, 11]], bodyv=old[:, None] * (1 - s) + new[:, None] * s, front=ice.unit(D[:, :, [6, 8]]),
                          tip=out["blades"][:, 0, :, :3], puck=out["path"][:, :, :3], puckv=out["path"][:, :, 3:6], tap=out["impulse"][:, :, 0] > .003))
    got = {k: np.concatenate([p[k] for p in parts], 1) for k in parts[0]}
    return dict(got, held=held(got))


def held(t):
    """The rule of phl_brains.ctu.score: a touch in the last 0.3 s, the puck near the blade, low and at the skater's pace."""
    ticks = np.arange(t["tap"].shape[1])
    last = np.maximum.accumulate(np.where(t["tap"], ticks, -100), 1)
    return (last >= 0) & (ticks - last <= 30) & (ice.size(t["tip"] - t["puck"]) < .88) & (ice.size(t["bodyv"] - t["puckv"][..., [0, 2]]) < 8) & (t["puck"][..., 1] < .5)


def sides(t):
    """How often the puck and the blade are held together first on one side of the body and then on the other."""
    right = np.stack([t["front"][..., 1], -t["front"][..., 0]], -1)
    stick, puck = (((t[k][..., [0, 2]] - t["body"]) * right).sum(-1) for k in ("tip", "puck"))
    ok = t["held"] & (abs(stick) > .25) & (abs(puck) > .25) & (stick * puck > 0)
    return np.array([(np.diff(np.sign(p[k])) != 0).sum() for p, k in zip(puck, ok)])


def report(name, t, real=None):
    n = sides(t)
    print(f"{name}: held {t['held'].sum(1).mean() / 100:.2f} s of 1.5, across {(n >= 1).sum()}, across and back {(n >= 2).sum()} of {len(n)}")
    for at in (10, 30, 50, 100, 150) if real else ():
        near = [ice.size(k["tip"][:, at - 1] - k["puck"][:, at - 1]) < .88 for k in (real, t)]
        off = [np.linalg.norm(real[k][:, at - 1] - t[k][:, at - 1], axis=1) for k in ("puck", "tip", "body")]
        print(f"  {at / 100:.1f} s: puck off {np.median(off[0]):.3f} m (9 in 10 {np.quantile(off[0], .9):.2f}), blade {np.median(off[1]):.3f} ({np.quantile(off[1], .9):.2f}), "
              f"body {np.median(off[2]):.3f}. Within 0.88 m: game {near[0].mean():.0%}, pond {near[1].mean():.0%}, same answer {np.mean(near[0] == near[1]):.0%}. "
              f"Held: game {real['held'][:, at - 1].mean():.0%}, pond {t['held'][:, at - 1].mean():.0%}")


def alive(brain, seen):
    """The brain plays the drill itself, as in examples/hands/drill.py."""
    memory = {}

    def hands(k, i, man, puck):
        b = np.zeros((10, 48), "f4")
        b[0], u = man.row, np.concatenate([KEYS[:5], [man.roll], man.aim, [0] * 4])
        d = brain.step(skater.view(b, b, np.r_[puck.x[i], puck.v[i]], ROLES, 0, u, k + 100, 900), memory.get(i, (0., 1., 9., *map(float, man.aim), 0., 0., 0.)))
        memory[i] = d.memory
        return [d.controls[c] if c in d.assigned else u[5 + q] for q, c in enumerate(CONTROLS[5:8])]
    return hands


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--launch", action="store_true", help="Only compare the launch with the first recorded step")
    a = ask.parse_args()
    seen, wrist = recording()
    if a.launch:
        men, x, v, drawn = zip(*(launch(j, seen) for j in range(len(wrist))))
        free, v = ~seen["tap"][:, 0], np.array(v)
        print("puck place, seed against recording, mm:", np.quantile(1000 * ice.size(np.array(drawn) - x), [.5, 1]).round(1))
        print("puck speed, attempts without a touch in the first step, m/s:", np.quantile(ice.size(v * .997 - seen["puckv"][:, 0])[free], [.5, 1]).round(3), free.sum())
        print("body speed, m/s:", np.quantile(np.abs([m.vz for m in men] - seen["bodyv"][:, 0, 1]), [.5, 1]).round(3))
        print("our rule against the recorded one:", np.mean(held(seen) == seen["held"]).round(4), "crossings", (sides(seen) >= 1).sum(), (sides(seen) >= 2).sum())
        return
    report("Game, recorded", seen)
    for noise in (0, 1):
        report(f"Pond, recorded wrists, random part {'on' if noise else 'off'}", play(seen, lambda k, i, m, p: wrist[i, k], noise), seen)
    still = [np.r_[m.roll, m.aim] for m in (launch(j, seen)[0] for j in range(len(wrist)))]
    for noise in (0, 1):
        report(f"Pond, wrists held still, random part {'on' if noise else 'off'} (game 0.89 s, 0, 0)", play(seen, lambda k, i, m, p: still[i], noise))
    for noise in (0, 1):
        report(f"Pond, Tempo plays live, random part {'on' if noise else 'off'}", play(seen, alive(compile_brain((ROOT / 'examples/tempo.brain.json').read_bytes()), seen), noise))


if __name__ == "__main__":
    main()
