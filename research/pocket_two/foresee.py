"""Foresee Codex's turn drill without the game. NumPy and SciPy. About two minutes.

    python -m research.entries.run --fetch
    python -m research.pocket_ctu.run --fetch
    python -m research.pocket_two.foresee            the eight arms that were played in the game and Pocket 2

One skater, 1.5 seconds, 243 recorded starts. His body, feet and stick are those of the pond (benchmarks/pond). The puck is not:
every decision the contact model (examples/craft/contact.py, learned from the game) says how likely a touch is and where the puck goes.
A die decides about the touch. On top comes half of the error that the model made in a recorded decision with nearly the same
forecast and the same outcome. In the first two decisions of a drill these errors are larger, so they are kept apart.
Control is the game's own rule (phl_brains/ctu/score.py): a touch in the last 0.3 s, the blade near, the puck low and at his pace.
The aim is held for the whole decision, as in Codex's drill. In a match it slides.
"""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from examples.craft import contact, pairs, weights
from research.approach import make_feet
from research.pocket_two import make_pocket_two
from research.pocket_wrist import make_pocket, rink
from research.pocket_wrist.touch import Touch, limited

AT = {k: i for i, k in enumerate(rink.SEEN)}
TICKS = np.tile([3, 4, 3], 60)
MOVED = [13, 14, 15, 16, 17, 19]                # the model's outputs for the way of the puck, its change of speed and its rise
ALIKE = [0, 1, 2, 16, 17, 20, 21, 22, 13, 14, 9]        # two forecasts are alike if these are
WEIGHT = np.array([1.5, 1, 1, 3, 3, .7, .7, .5, 1, 1, .5])
HARD = 25                                       # degrees off his nose at the start
PARTS = (0, 30), (30, 60), (60, 90), (90, 120), (120, 150), (135, 150)
OLD, POCKET = Path("local/entries/inside-turns.npz"), Path("local/pocket-ctu/pocket-turns.npz")
ARMS = {"none": dict(old=(0, 0), reach=(0, 5), touch=(0, 4), pocket=(1, 0)),            # which recording, which column
        "inside": dict(old=(0, 1), reach=(0, 2), touch=(0, 3), pocket=(1, 1))}


def custody(tap, near):
    """The game's rule for one skater alone, per tick of 10 ms."""
    t = np.arange(tap.shape[1])
    last = np.maximum.accumulate(np.where(tap, t, -100), 1)
    return near & (last >= 0) & (t - last <= 30)


def course(own):
    """Control in percent: five parts of the turn, then the last 0.15 s."""
    return [round(100 * float(own[..., a:b].mean()), 1) for a, b in PARTS]


class Rinks(rink.Rinks):
    """Those of pocket_wrist, but the drill puts the stick down at rest, and touches are written down."""

    def __init__(self, starts, seeds):
        super().__init__(starts, seeds)
        self.taps, past = [], self.past
        for now in (0, 4):
            past[:, :, now + 1] = past[:, :, now + 2] = past[:, :, now]

    def _held(self, out, n):
        super()._held(out, n)
        self.taps.append(out["impulse"][:, :, 0] > .003)

    def table(self):
        return np.stack([self.view()[k] for k in rink.SEEN], 1).astype("f4")


# ---------------------------------------------------------------- recorded decisions, for the errors of the model

def happened(z, after):
    """What the puck did, in the units of the model's outputs MOVED."""
    g, h = (lambda q, name: q[:, AT[name]].astype(float)), z[:, AT["hand"]]
    c = g(z, "attack_right") * g(after, "attack_right") + g(z, "attack_ahead") * g(after, "attack_ahead")
    s = g(after, "attack_right") * g(z, "attack_ahead") - g(after, "attack_ahead") * g(z, "attack_right")
    vr, vf = g(after, "puck.vr"), g(after, "puck.vf")
    d = lambda name: g(after, name) - g(z, name)
    return np.column_stack([5 * d("puck.right") * h, 5 * d("puck.ahead"), 14 * d("puck.height"), .44 * (vr * c - vf * s - g(z, "puck.vr")) * h,
                            .44 * (vr * s + vf * c - g(z, "puck.vf")), .5 * g(after, "puck.rise")])


def ask(nets, *what):
    x = contact.inputs(*what)
    return np.concatenate([contact.model(nets, x[i:i + 8192]).mean(0) for i in range(0, len(x), 8192)])


class Errors:
    """Decisions of pairs.npz without a rival, and the later ones of the six old entry arms. Never Pocket's."""

    def __init__(self, turns, nets=None, games=(85, 86, 87, 88, 89)):
        from scipy.spatial import cKDTree
        self.nets, d, flat = nets or weights("contact"), pairs.data(), lambda a: a.reshape(-1, a.shape[-1])
        w, solo = np.flatnonzero(np.isin(d["game"], games)), np.flatnonzero(d["test"][:, 1] == 0)
        seen, move, arm = (d[k][np.ix_(w, solo)] for k in ("obs", "move", "arm"))
        before = np.concatenate([np.repeat(d["pre"][w][:, None, None], len(solo), 1), seen[:, :, :-2, 13:15]], 2)
        last = np.concatenate([arm[:, :, None], move[:, :, :-2, 5:]], 2)
        z, after = flat(seen[:, :, :-1]), flat(seen[:, :, 1:])
        said, error = ask(self.nets, z, flat(before), flat(last), flat(move[:, :, :-1])), happened(z, after)
        tap, end = d["tap"][np.ix_(w, solo)] > 0, np.cumsum(pairs.TICKS)
        bits = np.zeros((*tap.shape[:2], 23, 4), bool)
        for k in range(23):
            bits[:, :, k, :pairs.TICKS[k]] = tap[:, :, end[k] - pairs.TICKS[k]:end[k]]
        bits, when, ticks = bits.reshape(-1, 4), np.tile(np.arange(23), len(z) // 23), np.tile(pairs.TICKS[:23], len(z) // 23)
        hit = bits.any(1)
        # 23 to 44. Their touches were not recorded, but the model is nearly always sure. The ticks come from other touches
        k = np.isin(turns["game"], games)
        seen, move = turns["obs"][k], turns["move"][k]
        z, after = flat(seen[:, :, 23:45]), flat(seen[:, :, 24:46])
        late = ask(self.nets, z, flat(seen[:, :, 22:44, 13:15]), flat(move[:, :, 22:44, 5:]), flat(move[:, :, 23:45]))
        sure, count, some = late[:, 0] > .5, np.tile(TICKS[23:45], len(z) // 22), np.zeros((len(z), 4), bool)
        rng = np.random.default_rng(5)
        for q in (3, 4):
            k = np.flatnonzero(sure & (count == q))
            some[k] = bits[rng.choice(np.flatnonzero((ticks == q) & hit & (when > 1)), len(k))]
        self.error = np.concatenate([error - said[:, MOVED], happened(z, after) - late[:, MOVED]])
        self.bits, hit, ticks = np.concatenate([bits, some]), np.concatenate([hit, sure]), np.concatenate([ticks, count])
        when, near = np.concatenate([when, np.full(len(z), 23)]), np.concatenate([said, late])[:, ALIKE] * WEIGHT
        self.trees = {}
        for kind, on in (("first", when == 0), ("second", when == 1), (3, (ticks == 3) & (when > 1)), (4, (ticks == 4) & (when > 1))):
            for touch in (0, 1):
                k = np.flatnonzero(on & (hit == touch))
                self.trees[kind, touch] = k, cKDTree(near[k])

    def draw(self, said, hit, t, rng, k=6):
        """A recorded decision with nearly the same forecast and the same outcome."""
        kind, out, f = ("first", "second")[t] if t < 2 else TICKS[t], np.zeros(len(said), int), said[:, ALIKE] * WEIGHT
        for touch in (0, 1):
            i = np.flatnonzero(hit == touch)
            if len(i):
                rows, tree = self.trees[kind, touch]
                out[i] = rows[tree.query(f[i], k=k)[1][np.arange(len(i)), rng.integers(0, k, len(i))]]
        return out


# ---------------------------------------------------------------- the drill

def play(brain, hands, starts, before, errors, repeats=4, seed=0, pond=False, slides=False):
    """hands: None for the file's own, "reach" or "touch". pond: the pond's puck instead, a second opinion that knows nothing of the
    contact model. Returns control (repeats x starts x 150 ticks), what he saw and the arm (… x 45 decisions)."""
    r = Rinks(list(starts) * repeats, range(len(starts) * repeats))
    n, rng, mine, last = r.n, np.random.default_rng(seed), rink.Brains(brain, r.n), r.arm()
    before = np.tile(before, (repeats, 1)).astype(float)
    mine.memory[0] = np.arctan2(*before.T)
    touch = Touch() if hands else None
    memory, was, near, taps, arms, saw = np.zeros((n, 3), int), np.zeros(n, bool), [], [], [], []
    for t in range(45):
        s = r.view()
        s["time"] = s["time"] + 1
        base, h, side = np.zeros((n, 8)), s["hand"].astype(float), r.side
        base[:, 5:] = last
        out = mine.step(s, base)
        z, want = np.stack([s[k] for k in rink.SEEN], 1).astype("f4"), out[:, 5:].copy()
        if touch:
            on = (s["stick.gap"] < make_pocket.CLOSE) & (s["puck.height"] < make_pocket.LOW) & (s["fallen"] < .5)
            memory[on & ~was], was, i = 0, on, np.flatnonzero(on)
            if hands == "reach":
                memory[:, 2] = 9
            if len(i):
                want[i], memory[i] = touch.step(z[i], before[i], last[i], out[i, :5], memory[i])
        arm, keys = limited(last, want), out[:, :5]
        saw.append(z)
        arms.append(arm)
        if not pond:
            said = contact.model(errors.nets, contact.inputs(z, before.astype("f4"), last.astype("f4"),
                                                             np.concatenate([keys, arm], 1).astype("f4"))).mean(0)
            hit = rng.random(n) < said[:, 0]
            like = errors.draw(said, hit, t, rng)
            y = said[:, MOVED] + .5 * errors.error[like]
        before, last = np.column_stack([s["attack_right"], s["attack_ahead"]]), arm
        r.step(keys, arm, at_once=not slides)
        if pond:
            continue
        # the puck: its place in the new axes of the body, its speed in the old ones
        right, ahead = s["puck.right"] * h + y[:, 0] / 5, s["puck.ahead"] + y[:, 1] / 5
        vr, vf = s["puck.vr"] + y[:, 3] * h / .44, s["puck.vf"] + y[:, 4] / .44
        fz, fx, u = before[:, 1].astype(float) * side, -before[:, 0].astype(float) * side, r.view()
        nz, nx = u["attack_ahead"] * side, -u["attack_right"] * side
        r.puck.x[:] = np.column_stack([r.x + right * h * nz + ahead * nx, np.maximum(.0762, s["puck.height"] + y[:, 2] / 14),
                                       r.z - right * h * nx + ahead * nz])
        r.puck.v[:] = np.column_stack([vr * fz + vf * fx, y[:, 5] * 2, -vr * fx + vf * fz])
        u, m = r.view(), TICKS[t]
        way = np.arange(1, m + 1)[None] / m
        mix = lambda f: f(s)[:, None] * (1 - way) + f(u)[:, None] * way
        near.append((mix(lambda q: q["stick.gap"]) < .88) & (mix(lambda q: q["puck.height"]) < .5)
                    & (mix(lambda q: np.hypot(q["puck.vr"] - q["vr"], q["puck.vf"] - q["vf"])) < 8))
        taps.append(errors.bits[like][:, :m])
    own = custody(np.concatenate(r.taps if pond else taps, 1), np.concatenate(r.near if pond else near, 1))
    shape = lambda a: a.reshape(repeats, len(starts), *a.shape[1:])
    return shape(own), shape(np.stack(saw, 1)), shape(np.stack(arms, 1))


def codex():
    """The 243 starts of the drill: objects for the rinks, the direction before, the six old arms of the recording."""
    with np.load(OLD, allow_pickle=False) as f:
        turns = dict(f)
    d, starts = pairs.data(), []
    for i in range(len(d["game"])):
        b, f = np.zeros((1, 10, 48), "f4"), np.zeros((1, 12), "f4")
        b[0, 0], f[0, 4:10] = d["players"][i, -1, 0], d["puck"][i]
        starts.append(SimpleNamespace(id=str(i), game=f"G{d['game'][i]:03d}", b=b, f=f, focus=0))
    return starts, d["pre"], turns


def net(first):
    """Degrees from his nose to the net, + on the stick side."""
    hand = first[:, AT["hand"]]
    return np.degrees(np.arctan2(first[:, AT["goal.right"]] * hand, first[:, AT["goal.ahead"]]))


def files(feet):
    """Every arm: the file and the big hands on top of it, if any."""
    old = make_feet.named(feet, "alone")
    return {"old": (old, None), "reach": (old, "reach"), "touch": (old, "touch"), "pocket": (make_pocket.build("alone", feet), None),
            "pocket 2": (make_pocket_two.build("alone", feet), None)}


def main():
    starts, before, turns = codex()
    with np.load(POCKET, allow_pickle=False) as f:
        tapes = [turns, dict(f)]
    first = turns["obs"][:, 0, 0]
    ok, errors, out = np.ptp(turns["obs"][:, :, 0], axis=1).max(-1) < 1e-4, Errors(turns), {}
    print("control in %: 0-0.3, 0.3-0.6, 0.6-0.9, 0.9-1.2, 1.2-1.5 s, and the last 0.15 s")
    for feet, keep in (("none", ok & (np.abs(net(first)) >= HARD)), ("inside", ok & (net(first) >= HARD))):
        out[feet] = {"starts": int(keep.sum())}
        for name, (brain, hands) in files(feet).items():
            own = play(brain, hands, starts, before, errors, seed=11)[0][:, keep]
            row = {"forecast": course(own)}
            if name in ARMS[feet]:
                tape, column = ARMS[feet][name]
                row["game"] = course(tapes[tape]["custody"][keep, column])
            out[feet][name] = row
            print(f"{feet:7}{name:9}", "forecast", row["forecast"], " game", row.get("game", "not played yet"), flush=True)
    folder = Path("local/pocket-two")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "foresee.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
