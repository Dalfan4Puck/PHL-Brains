"""He swings. Where does the puck go? Needs numpy and the recorded shifts of a player.

    python -m research.looks.swings local/drive-games/drive-duels.zip local/setup-games/setup-duels.zip

The two other files of a release, NAME-duels.json and NAME-reads.npz, have to lie beside the zip. A few seconds. For every swing:
what the shooter expected (examples/drive, the chosen swing is recomputed from the sensors and has to be the recorded one), when
the blade met the puck and let it go, and where the puck crossed the goal line. Times are hundredths of a second after the
decision to swing. Degrees: + is the side from which the blade comes, - the side to which it sweeps. The drill has the same
shooter on 487 starts without a rival (examples/drive/trial.py). The numbers go to swings.json.
"""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
import io
import json

import numpy as np

from phl_brains import FIELDS
from phl_brains.ctu.geometry import NET, blade, body_axes
from phl_brains.ctu.tracking import HALF

PUSH, WAIT, EARLY = 3, 40, 3        # metres per second in one hundredth: a push. How long he may take. The early look at the flight


def turn(a, b):
    """Degrees from direction a to direction b on the ice, + is to the right."""
    angle = np.degrees(np.arctan2(b[0], b[1]) - np.arctan2(a[0], a[1]))
    return float((angle + 180) % 360 - 180)


def choice(player, obs, last, before):
    """The swing that Drive's shooter picks here, and the chance on target that it gives it."""
    from examples.drive import choose
    from examples.drive.features import features
    from examples.pulse import release
    seen, get = obs.copy(), FIELDS.index
    seen[157:] = last
    heading = before[get("attack_right")], before[get("attack_ahead")]
    spin = np.array([30 * (heading[0] * obs[get("attack_ahead")] - heading[1] * obs[get("attack_right")])], "f")
    paths, row = choose.offer(seen)[None], seen[None].astype("f")
    power = choose.moving.predict(release.inputs(row, paths, spin), player.base.nets)
    order, _ = choose.top(power, seen[None], paths)
    arms = paths[:, order[0]]
    told = choose.predict(player.strike, features(row, arms, spin))
    k = int(np.argmax((choose.value(told) + .81 * choose.refine(power[:, :, order[0]], row, arms))[0]))
    return arms[0, k], float(told.mean(0)[0, k, 2])


def swing(tape, leg, slot, q, obs, before, player):
    ticks, at = tape["ticks"], round(q * 10 / 3)
    puck, people = ticks[:, 4:10].astype(float), ticks[:, 19:619].reshape(-1, 10, 60)[:, :, :48].astype(float)
    tip, nose = blade(people)[0], body_axes(people)[1]
    after = [e for e in leg["events"] if e["actor"] == slot and 0 <= e["tick"] - at < WAIT]
    left, = [e["tick"] for e in after if e["event"] == "release"][:1] or [None]
    asked = tape["commands"][:, slot, 5:8]
    plan, chance = choice(player, obs, asked[max(q - 1, 0)], before)
    if np.abs(plan[0] - asked[q]).max() > .01:
        raise ValueError(f"another swing than the recorded one at decision {q}")
    span = slice(at, at + WAIT)
    pushed = np.linalg.norm(np.diff(puck[at:at + WAIT + 1, 3:6], axis=0), axis=1) > PUSH
    mine = np.linalg.norm(tip[span, slot] - puck[span, :3], axis=1) < .6
    meets = np.flatnonzero(pushed[:len(mine)] & mine)
    direct = int((tape["wrists"][span, slot, 0][:20] == 1).sum())
    out = dict(time=round(q / 30, 2), metres=round(float(obs[32]), 1), expected=round(chance, 2),
               meets=int(meets[0]) + 1 if len(meets) else None, leaves=None if left is None else left - at, direct=direct,
               result=next((e["result"] for e in after if e["event"] == "shot"), None))
    if left is not None:
        side, net = 1 if obs[30] < obs[15] else -1, np.array([0, NET if slot == 0 else -NET])
        p, v = puck[left, :3], puck[left, 3:6]
        across = puck[:, 0] + puck[:, 3] * (net[1] - puck[:, 2]) / puck[:, 5]           # where the line of flight meets the goal line
        push = np.linalg.norm(np.diff(puck[at:left + 1, 3:6], axis=0), axis=1)
        early = at + 1 + int(push.argmax()) + EARLY
        out |= dict(speed=round(float(np.linalg.norm(v[[0, 2]])), 1), degrees=round(turn(net - p[[0, 2]], v[[0, 2]]) * side, 1),
                    body_turned=round(turn(nose[at, slot], nose[left, slot]) * side, 1), strongest=early - EARLY - at,
                    metres_from_the_middle=dict(early=round(float(across[early]) * side * np.sign(net[1]), 1),
                                                left=round(float(across[left]) * side * np.sign(net[1]), 1)))
    return out


def drill():
    """Codex's measured swings: does the shooter hit as often as it expects, and to which side does it miss?"""
    from examples.drive import choose, trial
    from examples.drive.check import practice
    from examples.drive.features import features, signs
    from examples.release import moving
    d, player = moving.data(), practice()
    keep = (d["game"] >= 85) & (d["game"] <= 89)
    obs, arms, spin, got = (d[k][keep] for k in ("obs", "arms", "spin", "outcomes"))
    row, pick = np.arange(len(obs)), trial.indices(player, obs, arms, spin)
    told = np.concatenate([choose.predict(player.strike, features(obs[i:i + 48], arms[i:i + 48], spin[i:i + 48])).mean(0)
                           for i in range(0, len(obs), 48)])[row, pick, 2]
    got = got[row, pick]
    shot, on, side = got[:, 1] > .5, got[:, 2] > .5, got[:, 8] * signs(obs)
    sure, wide = told >= .7, shot & ~on
    return dict(starts=len(row), sure=int(sure.sum()), sure_expected=round(float(told[sure].mean()), 2), sure_on_target=int(on[sure].sum()),
                wide_to_the_sweep=int((wide & (side < -HALF)).sum()), wide_to_the_other=int((wide & (side > HALF)).sum()))


def swings(path, player):
    stem = path.name.removesuffix("-duels.zip")
    legs = json.loads(path.with_name(f"{stem}-duels.json").read_text(encoding="utf-8"))["legs"]
    with np.load(path.with_name(f"{stem}-reads.npz"), allow_pickle=False) as f:
        reads = dict(f)
    rows = []
    with ZipFile(path) as packet:
        for j, leg in enumerate(legs):
            a, b = reads["offset"][j:j + 2]
            begins = np.flatnonzero(reads["begins"][a:b])
            if len(begins):
                with np.load(io.BytesIO(packet.read(f"leg-{j + 1:02d}.npz")), allow_pickle=False) as f:
                    tape = {k: f[k] for k in ("ticks", "commands", "wrists")}
                for q in begins:
                    obs, before = reads["obs"][a + q], reads["obs"][a + max(q - 1, 0)]
                    rows.append(dict(shift=j + 1, **swing(tape, leg, 5 * (j % 2), int(q), obs, before, player)))
    return stem, rows


def main():
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("shifts", type=Path, nargs="+")
    args = ask.parse_args()
    from examples.drive import ROOT
    from examples.drive.player import Drive
    from phl_brains.ctu import cli
    player = Drive(cli.entry(ROOT / "inside.brain.json"))
    out = dict([swings(path, player) for path in args.shifts], drill=drill())
    Path(__file__).with_name("swings.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, rows in out.items():
        print(name, *(rows if isinstance(rows, list) else [rows]), sep="\n")


if __name__ == "__main__":
    main()
