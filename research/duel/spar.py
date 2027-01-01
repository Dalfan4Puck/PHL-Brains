"""An interruptible neural adjustment trained from two-player practice shifts."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from research.mentor import student
from . import mind

SPAN = 6
# Any of the three can leave the ordinary action unchanged.
SIZES = (4, 5, 5)
PRIOR = (0.46, 0.64, 0.58)
TURN = np.array([0, -1, 0, 1], "f")
DRIVE = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], "f")
WRIST = np.array([[0, 0], [0, -3.8], [0, 3.8], [2.55, 0], [-2.55, 0]], "f")
SHAPE = np.array([0.56, 1, 0.91, 0.50, 0.18, 0], "f")
SLOT = 93
MODES = ("both", "feet", "wrist", "drive")


def handed(o, one, three, reading, prior, base):
    """Only normal player observations. Distances, speeds and angular changes in stick space."""
    h = o[0, 10]
    mirror = np.array([h, 1], "f")
    p = o[0, 15:17] * mirror
    v = o[0, 3:5] * mirror
    u = o[0, 19:21] * mirror
    b = o[0, 24:26] * mirror
    blade = o[0, 27:29] * mirror
    r, tip, rival = (m[0] * mirror for m in mind.relative(o))
    aim = o[0, 13:15] * mirror
    wall = o[0, 37:39] * mirror
    attack = o[0, 30:32] * mirror
    own = o[0, 33:35] * mirror
    turn = (o[0, 13] * three[0, 14] - o[0, 14] * three[0, 13]) * 10 * h
    last = (three[0, 86:88] + 0.1 * three[0, 84:86] - three[0, 15:17]) * mirror
    gap = tip - p
    near = b - p
    past = (three[0, 24:26] - three[0, 15:17]) * mirror
    vector = r + 0.25 * (rival - v)
    meet = p + 0.25 * (u - v)

    def norm(a):
        return np.sqrt(a @ a)

    def unit(a):
        return a / max(0.15, norm(a))

    def hand(q):
        return [h * q[0, 0], *q[0, 1:5]]

    ahead = unit(own - r)
    movement = (one[0, 24:26] - one[0, 15:17]) * mirror
    closing = (np.linalg.norm(last) - norm(gap)) - (norm(past) - norm(near))
    clock = reading[0, 11:].reshape(-1, 2) * mind.SCALES[:, None]
    estimate = (o[0, 15:17] + clock[2] - o[0, 3:5] * 0.4) * mirror
    # Geometric inputs for right versus left. A delayed blade gets no future labels.
    x = np.concatenate(
        [
            reading[0, :11],
            np.array(hand(prior) + hand(base), "f"),
            prior[0, 5:8] * np.array([0.25 * h, 1 / 50, h / 80], "f"),
            o[0, 5:10],
            [
                o[0, 18] * 3,
                o[0, 21] / 6,
                o[0, 26] * 2,
                (o[0, 26] - one[0, 26]) * 10,
                o[0, 90],
                o[0, 36] / 5,
                o[0, 39] / 9,
                o[0, 41] / 4,
                o[0, 42] / 4,
                turn / 3,
            ],
            aim,
            wall,
            unit(attack),
            unit(own),
            [norm(attack) / 30, norm(own) / 30],
            v / 8,
            u / 10,
            rival / 8,
            blade / 10,
            (u - v) / 5,
            (rival - v) / 8,
            (blade - u) / 8,
            p / 3,
            b / 2,
            r / 6,
            tip / 5,
            (tip - r) / 2,
            (p - r) / 3,
            vector / 4,
            meet / 3,
            estimate / 3,
            unit(p),
            unit(r),
            unit(vector),
            unit(estimate),
            gap / 1.8,
            near,
            (gap - last),
            (near - past),
            (near - movement) * 3,
            [
                norm(gap) / 2,
                norm(near),
                closing,
                norm(r) / 5,
                norm(p) / 4,
                norm(last) - norm(gap),
                norm(past) - norm(near),
                norm(gap) - norm(near),
                (r @ ahead) / 4,
                (rival @ ahead) / 8,
                (v @ ahead) / 8,
                (v @ aim) / 8,
                unit(r) @ (v - rival) / 10,
                unit(p) @ (v - u) / 8,
                unit(near) @ (u - blade) / 7,
                unit(gap) @ unit(near),
                norm(meet) / 3,
                norm(vector) / 5,
            ],
        ]
    )
    return x.astype("f").clip(-3, 3)


def empty():
    o = np.zeros((1, 152), "f")
    q = np.zeros((1, 8), "f")
    return handed(o, o, o, np.zeros((1, 11 + len(mind.HORIZONS) * 2), "f"), q, q)


INPUT = len(empty())


def prior():
    x = []
    for n, v in zip(SIZES, PRIOR):
        x.extend(np.log([v] + [(1 - v) / (n - 1)] * (n - 1)))
    return np.asarray(x, "f")


class Policy(nn.Module):
    """A policy shared between checker and carrier. No team labels."""

    def __init__(self, width=80):
        super().__init__()
        self.width = width
        self.body = nn.Sequential(nn.Linear(INPUT, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.choice = nn.Linear(width, sum(SIZES))
        nn.init.zeros_(self.choice.weight)
        nn.init.zeros_(self.choice.bias)
        self.register_buffer("baseline", torch.from_numpy(prior()), persistent=False)

    def forward(self, x):
        return self.choice(self.body(x)) + self.baseline


def take(scores, rng=None):
    """Greedy during matches. Independent sampling only in practice."""
    out = []
    off = 0
    if rng is not None:
        scores = scores + rng.gumbel(size=len(scores))
    for n in SIZES:
        out.append(int(scores[off : off + n].argmax()))
        off += n
    return out


def wrist_zone(o):
    return o[0, 17] < 4.2 and o[0, 18] < 0.54 and o[0, 29] < 2.3


def label(estimate):
    own, theirs = estimate[0, 1:3]
    return 1 if own > 0.64 else -1 if theirs > 0.64 else 0


class Player:
    """A sampled option never commits us past an observed turnover."""

    def __init__(self, model, rng=None, mode="both"):
        if mode not in MODES or (mode == "drive" and (rng is not None or not hasattr(model, "decide"))):
            raise ValueError("Unknown controls")
        self.model = model
        self.rng = rng
        self.mode = mode
        self.reset()

    def reset(self):
        self.time = 0
        self.last = -SPAN
        self.owner = 0
        self.choice = [0] * 3
        self.log = []
        self.output = [0.0] * 4

    @torch.inference_mode()
    def skate(self, o, one, three, reading, prior, base):
        t = self.time
        self.time += 1
        self.output = [0.0] * 4
        if o[0, 9] > 0.5 or (o[0, 17] > 12 and o[0, 82] > 11):
            self.last = -SPAN
            self.choice = [0] * 3
            self.owner = 0
            return
        who = label(reading)
        # Take a new look on picking it up or when the other skater wins it.
        if t - self.last >= SPAN or (who and who != self.owner):
            self.last = t
            self.owner = who
            x = handed(o, one, three, reading, prior, base)
            leg = self.mode != "wrist"
            arm = self.mode != "feet" and wrist_zone(o)
            state = torch.from_numpy(x)[None]
            if hasattr(self.model, "decide"):
                if self.rng is not None:
                    raise ValueError("A contrast player is greedy only")
                scores = self.model.decide(state, [leg, leg, bool(arm)])[0].numpy()
            else:
                scores = self.model(state)[0].numpy()
            turn, move, wrist = take(scores, self.rng)
            # Keep a speed change only if it won the original competition.
            if self.mode == "drive":
                turn = wrist = 0
            self.choice = [turn * leg, move * leg, wrist * arm]
            if self.rng is not None:
                self.log.append((t, x, scores, self.choice, [leg, leg, arm]))
        # The nominal skating action still responds to every observation.
        turn, move, wrist = self.choice
        step = t - self.last
        changed = False
        if turn:
            direction = TURN[turn] * o[0, 10]
            changed = direction != base[0, 0]
            base[0, 0] = direction
        if move:
            changed = changed or not np.array_equal(base[0, 1:5], DRIVE[move])
            base[0, 1:5] = DRIVE[move]
        self.output = [float(turn), float(move), float(wrist), float(changed)]
        if step >= SPAN:
            raise ValueError("Choice outlasted the challenge")

    def reach(self, o, prior, action):
        """No roll changes, fresh neural request each frame and normal movement limits."""
        step = self.time - 1 - self.last
        wrist = self.choice[2]
        if not wrist or step >= SPAN or not wrist_zone(o):
            return action, False
        prev = prior[0, 6:8]
        delta = WRIST[wrist] * np.array([1, o[0, 10]], "f") * SHAPE[step]
        new = np.clip(
            prev + np.clip(action[0, 6:8] - prev + delta, -student.LIMIT[1:], student.LIMIT[1:]),
            student.LO[1:],
            student.HI[1:],
        )
        if np.max(abs(new - action[0, 6:8])) < 1e-5:
            return action, False
        a = action.copy()
        a[0, 6:8] = new
        self.output[-1] = 1.0
        return a, True


def weights(net):
    return {"spar." + k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def read(f, cfg):
    if (
        cfg["stride"] != SPAN
        or cfg["inputs"] != INPUT
        or cfg["sizes"] != list(SIZES)
        or cfg["mode"] not in MODES
        or (cfg["mode"] == "drive" and cfg.get("algorithm") != "contrast-1")
    ):
        raise ValueError("Wrong sparring model")
    if cfg.get("algorithm") == "contrast-1":
        from . import contrast

        net = contrast.restore(cfg)
    elif cfg.get("algorithm") == "breakup-1":
        from . import breakup

        net = breakup.restore(cfg)
    elif cfg.get("algorithm") == "rejoin-1":
        from . import rejoin

        net = rejoin.restore(cfg)
    elif cfg.get("algorithm") == "stay-1":
        from . import stay

        net = stay.restore(cfg)
    elif cfg.get("algorithm") == "catch-up-1":
        from . import catchup

        net = catchup.restore(cfg)
    elif cfg.get("algorithm") == "approach-line-1":
        from . import arrivalpath

        net = arrivalpath.restore(cfg)
    elif cfg.get("algorithm") == "stride-response-1":
        from . import stridevalue

        net = stridevalue.restore(cfg)
    elif "algorithm" in cfg:
        raise ValueError("Unrecognized sparring method")
    else:
        net = Policy(cfg["width"])
    net.load_state_dict({k: torch.from_numpy(f["spar." + k]) for k in net.state_dict()})
    return net.eval(), None, cfg["mode"]


def equip(parent, source, out, mode="both"):
    from . import run

    with np.load(parent, allow_pickle=False) as f:
        data = dict(f)
    settings = json.loads(data.pop("settings").tobytes())
    with np.load(source, allow_pickle=False) as f:
        cfg = json.loads(f["meta"].tobytes())
        arrays = {k: f[k] for k in f if k.startswith("spar.")}
    if run.digest(parent) != cfg["parent"] or "spar" in settings or set(data) & set(arrays):
        raise ValueError("Expected original control player")
    cfg["mode"] = mode
    cfg["file"] = run.digest(source)
    read(arrays, cfg)
    settings["spar"] = cfg
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            settings=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1"),
            **data,
            **arrays,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "source", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--mode", choices=MODES, default="both")
    equip(**vars(parser.parse_args()))
